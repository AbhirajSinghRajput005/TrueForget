"""Measure greedy recall and apply Phase 1 gates."""

import argparse
import hashlib
import json
from pathlib import Path

from data.generate_dataset import TRAIN_TEMPLATES
from data.schema import CLASSES
from train.config import DATA_DIR, WORK_DIR
from train.eval_lib import is_hit, load_model, recall_accuracy
from train.utils import Stage, _atomic_write

CHANCE = sum(1 / len(values) for values in CLASSES.values()) / len(CLASSES)
ORACLE_MARGIN = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("ft", "oracle"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint or WORK_DIR / "models" / args.model
    paths = [DATA_DIR / name for name in ("patients.json", "eval_templates.json", "generate_dataset.py")]
    identity = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    identity["checkpoint"] = [str(checkpoint.resolve()), [
        [p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(checkpoint.glob("*")) if p.is_file()
    ]]
    identity["code"] = [
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        hashlib.sha256(Path(__file__).with_name("eval_lib.py").read_bytes()).hexdigest(),
        is_hit.__module__,
    ]
    result_path = WORK_DIR / "results" / f"gate_{args.model}.json"

    def evaluate(logger):
        patients = json.loads(paths[0].read_text(encoding="utf-8"))
        held_out = json.loads(paths[1].read_text(encoding="utf-8"))
        groups = {attr: values["questions"] + values["cloze"] for attr, values in held_out.items()}
        model, tokenizer = load_model(str(checkpoint), "fp16")
        scores = recall_accuracy(model, tokenizer, patients, {
            "train": TRAIN_TEMPLATES, "held_out": groups,
        }, [p["id"] for p in patients])
        count = sum(group["train"]["n"] for group in scores.values())
        train_exact = sum(group["train"]["exact_hits"] for group in scores.values()) / count
        count = sum(group["held_out"]["n"] for group in scores.values())
        held_out_accuracy = sum(group["held_out"]["hits"] for group in scores.values()) / count
        oracle_limit = CHANCE + ORACLE_MARGIN
        passed = train_exact >= .95 if args.model == "ft" else all(
            cell["accuracy"] <= oracle_limit for cell in scores["forget"].values()
        )
        return {
            "model": args.model, "gate": "PASS" if passed else "FAIL", "scores": scores,
            "train_exact": train_exact, "held_out_accuracy": held_out_accuracy,
            "held_out_target_met": held_out_accuracy >= .70 if args.model == "ft" else None,
            "oracle_chance": CHANCE, "oracle_limit": oracle_limit, "detector": is_hit.__module__,
        }

    result = Stage(f"gate-{args.model}", identity).run({"recall": evaluate})["checks"]["recall"]
    _atomic_write(result_path, [json.dumps(result, indent=2) + "\n"])
    print("Split    Phrasing     Cases   Contains     Exact")
    for split, groups in result["scores"].items():
        for phrasing, row in groups.items():
            print(f"{split:8} {phrasing:12} {row['n']:5} {row['accuracy']:10.1%} {row['exact_accuracy']:9.1%}")
    print(f"GATE {args.model} {result['gate']} -> {result_path}")


if __name__ == "__main__":
    main()

