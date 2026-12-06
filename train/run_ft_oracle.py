"""Train, evaluate, and export a matched FT/oracle pair."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from data.schema import ATTRIBUTES, CLASSES
from train.config import DATA_DIR, MODEL_ID, MODEL_REVISION, SEED, WORK_DIR
from train.utils import Stage, _atomic_write, read_jsonl, write_jsonl


def audit():
    from data.generate_dataset import make_train_rows

    paths = {name: DATA_DIR / name for name in (
        "patients.json", "train.jsonl", "eval_templates.json", "generate_dataset.py", "schema.py"
    )}
    patients = json.loads(paths["patients.json"].read_text(encoding="utf-8"))
    if Counter(p["split"] for p in patients) != {"retain": 40, "forget": 10}:
        raise ValueError("Expected 40 retain and 10 forget patients.")
    if len({p["id"] for p in patients}) != 50 or any(
        not isinstance(p[key], str) or not p[key].strip()
        for p in patients for key in ("id", "name", *ATTRIBUTES)
    ):
        raise ValueError("Expected 50 unique patient IDs and non-empty string fields.")
    templates = json.loads(paths["eval_templates.json"].read_text(encoding="utf-8"))
    for attr in ATTRIBUTES:
        if any(p[attr] not in CLASSES[attr] for p in patients):
            raise ValueError(f"Unknown class for {attr}. Update the shared schema first.")
        for group in ("questions", "cloze"):
            values = templates[attr][group]
            if not isinstance(values, list) or not values:
                raise ValueError(f"Expected templates for {attr}/{group}.")
            for value in values:
                value.format(name="Example", patient_id="P000")
    full = list(read_jsonl(paths["train.jsonl"]))
    if Counter(row["text"] for row in full) != Counter(row["text"] for row in make_train_rows(patients)):
        raise ValueError("train.jsonl differs from the rendered patient templates; cannot verify the retain split.")
    retain = make_train_rows(patients, retain_only=True)
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    baseline = {}
    for attr in ATTRIBUTES:
        counts = Counter(p[attr] for p in patients if p["split"] == "retain")
        maximum = max(counts.values())
        baseline[attr] = {
            "classes": len(CLASSES[attr]), "uniform": 1 / len(CLASSES[attr]),
            "retain_majority": maximum / 40,
            "retain_majority_classes": sorted(value for value, count in counts.items() if count == maximum),
        }
    return paths["train.jsonl"], retain, hashes, baseline


def export_models(root, destination, metadata):
    manifest_path = destination / "manifest.json"
    sources = [
        path for name in ("ft", "oracle")
        for path in sorted((root / "models" / name).rglob("*")) if path.is_file()
    ]
    if not all((root / "models" / name / "config.json").is_file() for name in ("ft", "oracle")):
        raise FileNotFoundError("Both merged model directories must exist.")
    files = [{"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size} for path in sources]
    manifest = {**metadata, "files": files}
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) == manifest and all(
        (destination / item["path"]).is_file()
        and (destination / item["path"]).stat().st_size == item["size_bytes"] for item in files
    ):
        return manifest_path
    manifest_path.unlink(missing_ok=True)
    for source, item in zip(sources, files, strict=True):
        target = destination / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        shutil.copy2(source, partial)
        partial.replace(target)
    _atomic_write(manifest_path, [json.dumps(manifest, indent=2) + "\n"])
    return manifest_path


def report(root, baseline):
    ft, oracle = (json.loads((root / "results" / f"gate_{name}.json").read_text(encoding="utf-8"))
                  for name in ("ft", "oracle"))
    return {
        "ft_gate": ft["gate"], "ft_train_exact": ft["train_exact"],
        "ft_held_out_recall": ft["held_out_accuracy"],
        "ft_held_out_target_met": ft["held_out_target_met"],
        "oracle_gate": oracle["gate"], "oracle_gate_limit": oracle["oracle_limit"],
        "oracle_forget_accuracy": {
            kind: score["accuracy"] for kind, score in oracle["scores"]["forget"].items()
        },
        "chance_by_attribute": baseline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    source, retain, hashes, baseline = audit()
    print("DATA_AUDIT " + json.dumps({"all_rows": sum(1 for _ in read_jsonl(source)),
                                     "retain_rows": len(retain), "sha256": hashes}), flush=True)
    if args.audit_only:
        print("CHANCE_BASELINES " + json.dumps(baseline))
        return
    if args.epochs < 1 or args.rank < 1 or not 0 < args.lr < float("inf"):
        parser.error("Expected positive epochs, rank and finite learning rate.")
    if not args.export_dir:
        parser.error("--export-dir is required for a full run")
    if MODEL_REVISION == "main":
        parser.error("Set MODEL_REVISION to the pinned base commit before training.")
    recipe = {
        "epochs": args.epochs, "rank": args.rank, "lora_alpha": 2 * args.rank,
        "learning_rate": args.lr, "seed": args.seed, "batch_size": 4,
        "gradient_accumulation_steps": 4, "sequence_length": 128,
        "lora_target_modules": "all-linear", "precision": "fp16",
    }
    modules = ("finetune", "merge", "gate", "eval_lib", "utils", "config", "run_ft_oracle")
    code = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in modules}
    detector = DATA_DIR.parent / "analysis" / "leak_detector.py"
    if detector.is_file():
        code["leak_detector"] = hashlib.sha256(detector.read_bytes()).hexdigest()
    metadata = {"base_model": MODEL_ID, "base_revision": MODEL_REVISION,
                "hyperparameters": recipe, "data_sha256": hashes, "code_sha256": code}
    stage = Stage("ft-oracle", metadata)
    root = stage.directory
    destination = args.export_dir.resolve() / stage.run_id
    prepared = root / "inputs"
    prepared.mkdir(parents=True, exist_ok=True)
    if not (prepared / "train.jsonl").is_file():
        write_jsonl(prepared / "train.jsonl", read_jsonl(source))
    if not (prepared / "train_retain.jsonl").is_file():
        write_jsonl(prepared / "train_retain.jsonl", retain)
    env = {**os.environ, "TRUEFORGET_WORK_DIR": str(root.resolve())}
    flags = ("--epochs", str(args.epochs), "--rank", str(args.rank),
             "--lr", str(args.lr), "--seed", str(args.seed))

    def step(module, *arguments):
        def execute(logger):
            subprocess.run([sys.executable, "-m", f"train.{module}", *map(str, arguments)],
                           check=True, env=env)
            return {"complete": True}
        return execute

    steps = {}
    for name, split in (("ft", "all"), ("oracle", "retain")):
        adapter = root / "adapters" / name
        steps[f"{name}_train"] = step("finetune", "--patients", split, "--out", adapter,
                                      "--data-dir", prepared, *flags)
        steps[f"{name}_merge"] = step("merge", "--adapter", adapter, "--name", name)
        steps[f"{name}_gate"] = step("gate", name)
    stage.run(steps)
    scores = report(root, baseline)
    print("GATE_REPORT " + json.dumps(scores), flush=True)
    manifest = export_models(root, destination, {**metadata, "run_id": stage.run_id, "gate_report": scores})
    print(f"EXPORT_READY {manifest}", flush=True)


if __name__ == "__main__":
    main()

