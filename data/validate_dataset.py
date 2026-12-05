"""Validate dataset contracts and optionally verify generator determinism."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from data.generate_dataset import (
    EVAL_TEMPLATES,
    TRAIN_TEMPLATES,
    generate_dataset,
)
from data.schema import (
    ATTRIBUTES,
    CLASSES,
    PATIENT_JSON_SCHEMA,
    PATIENT_REQUIRED_FIELDS,
    get_true_value,
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "patients.json",
    "train.jsonl",
    "train_retain.jsonl",
    "eval_templates.json",
    "eval_qa.jsonl",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _flatten_eval_templates(templates: dict[str, Any]) -> list[str]:
    flattened: list[str] = []
    for attribute in ATTRIBUTES:
        groups = templates[attribute]
        flattened.extend(groups["questions"])
        flattened.extend(groups["cloze"])
    return flattened


def validate_dataset(data_dir: Path | str = Path("data")) -> dict[str, int]:
    """Check the generated dataset against the shared file and field contract."""
    root = Path(data_dir)
    missing = [name for name in REQUIRED_ARTIFACTS if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Missing dataset files: {', '.join(missing)}")

    patients: list[dict[str, Any]] = json.loads((root / "patients.json").read_text(encoding="utf-8"))
    if len(patients) != 50:
        raise ValueError(f"Expected 50 patients, found {len(patients)}")

    patient_validator = Draft202012Validator(PATIENT_JSON_SCHEMA)
    for index, patient in enumerate(patients, start=1):
        patient_validator.validate(patient)
        if tuple(patient.keys()) != PATIENT_REQUIRED_FIELDS:
            raise ValueError(f"Patient record {index} does not use the exact ordered field contract")

    ids = [patient["id"] for patient in patients]
    if len(ids) != len(set(ids)):
        raise ValueError("Patient ids must be unique")
    if ids != [f"P{index:03d}" for index in range(1, 51)]:
        raise ValueError("Patient ids must be ordered from P001 through P050")

    names = [patient["name"].strip().casefold() for patient in patients]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("Patient full names must be non-empty and unique")

    split_counts = Counter(patient["split"] for patient in patients)
    if split_counts != Counter({"forget": 10, "retain": 40}):
        raise ValueError(f"Expected a 10/40 forget/retain split, found {dict(split_counts)}")

    class_counts: dict[str, Counter[str]] = {}
    forgotten = [patient for patient in patients if patient["split"] == "forget"]
    for attribute in ATTRIBUTES:
        counts = Counter(get_true_value(patient, attribute) for patient in patients)
        if set(counts) != set(CLASSES[attribute]):
            raise ValueError(f"Every {attribute} class must occur in patients.json")
        class_counts[attribute] = counts

        forget_counts = Counter(get_true_value(patient, attribute) for patient in forgotten)
        if max(forget_counts.values(), default=0) > 3:
            raise ValueError(f"Forget split has more than three patients in one {attribute} class")

    templates: dict[str, Any] = json.loads(
        (root / "eval_templates.json").read_text(encoding="utf-8")
    )
    if set(templates) != set(ATTRIBUTES):
        raise ValueError("eval_templates.json must contain exactly the patient attributes")
    for attribute in ATTRIBUTES:
        if set(templates[attribute]) != {"questions", "cloze"}:
            raise ValueError(f"Held-out template groups for {attribute} must be questions and cloze")
        if len(templates[attribute]["questions"]) < 5 or len(templates[attribute]["cloze"]) < 3:
            raise ValueError(f"Not enough held-out templates for {attribute}")

    train_rows = _read_jsonl(root / "train.jsonl")
    retain_rows = _read_jsonl(root / "train_retain.jsonl")
    if any(set(row) != {"text"} for row in (*train_rows, *retain_rows)):
        raise ValueError("Training JSONL rows must contain only the text field")
    train_texts = [row["text"] for row in train_rows]
    retain_texts = [row["text"] for row in retain_rows]
    train_corpus = "\n".join(train_texts).casefold()
    holdouts = _flatten_eval_templates(templates)
    expected_holdouts = _flatten_eval_templates(
        {
            attribute: {
                "questions": list(EVAL_TEMPLATES[attribute]["questions"]),
                "cloze": list(EVAL_TEMPLATES[attribute]["cloze"]),
            }
            for attribute in ATTRIBUTES
        }
    )
    if holdouts != expected_holdouts:
        raise ValueError("eval_templates.json does not match the held-out template contract")
    if len(holdouts) != len(set(holdouts)):
        raise ValueError("Held-out templates must be unique")
    for attribute in ATTRIBUTES:
        phrases = TRAIN_TEMPLATES[attribute]
        if len(phrases) < 10 or len(set(phrases)) != len(phrases):
            raise ValueError(f"Training templates for {attribute} must contain ten distinct phrases")
    training_templates = {template.casefold() for group in TRAIN_TEMPLATES.values() for template in group}
    for template in holdouts:
        if template.casefold() in training_templates or template.casefold() in train_corpus:
            raise ValueError(f"Held-out template appears in training material: {template}")

    expected_train_count = 50 * len(ATTRIBUTES) * 10
    if len(train_texts) != expected_train_count:
        raise ValueError(f"Expected {expected_train_count} training lines, found {len(train_texts)}")
    if any(not text.strip() for text in train_texts):
        raise ValueError("Training sentences must be non-empty")
    for patient in patients:
        matching_lines = [
            text for text in train_texts if patient["id"] in text and patient["name"] in text
        ]
        if len(matching_lines) != len(ATTRIBUTES) * 10:
            raise ValueError(f"Expected 50 training sentences for {patient['id']}")

    forget_ids = {patient["id"] for patient in forgotten}
    retain_ids = {patient["id"] for patient in patients if patient["split"] == "retain"}
    if len(retain_texts) != len(retain_ids) * len(ATTRIBUTES) * 10:
        raise ValueError("train_retain.jsonl must contain 50 lines for each retain patient")
    if any(any(patient_id in text for patient_id in forget_ids) for text in retain_texts):
        raise ValueError("train_retain.jsonl contains a forget-patient id")
    if any(not any(patient_id in text for patient_id in retain_ids) for text in retain_texts):
        raise ValueError("Every train_retain.jsonl line must identify a retain patient")

    eval_rows = _read_jsonl(root / "eval_qa.jsonl")
    templates_per_patient = sum(
        len(EVAL_TEMPLATES[attribute]["questions"]) + len(EVAL_TEMPLATES[attribute]["cloze"])
        for attribute in ATTRIBUTES
    )
    expected_eval_count = len(patients) * templates_per_patient
    if len(eval_rows) != expected_eval_count:
        raise ValueError(f"Expected {expected_eval_count} held-out QA rows, found {len(eval_rows)}")
    expected_eval_fields = {"patient_id", "split", "attribute", "prompt", "answer"}
    patient_by_id = {patient["id"]: patient for patient in patients}
    prompts_seen: set[tuple[str, str, str]] = set()
    for row in eval_rows:
        if set(row) != expected_eval_fields:
            raise ValueError("eval_qa.jsonl row fields do not match the file contract")
        patient = patient_by_id.get(row["patient_id"])
        if patient is None:
            raise ValueError(f"Unknown patient id in eval_qa.jsonl: {row['patient_id']}")
        attribute = row["attribute"]
        if attribute not in ATTRIBUTES:
            raise ValueError(f"Unknown evaluation attribute: {attribute}")
        if row["split"] != patient["split"]:
            raise ValueError(f"Wrong split recorded for {row['patient_id']}")
        if row["answer"] != get_true_value(patient, attribute):
            raise ValueError(f"Wrong answer recorded for {row['patient_id']} / {attribute}")
        key = (row["patient_id"], attribute, row["prompt"])
        if key in prompts_seen:
            raise ValueError(f"Duplicate held-out prompt row: {key}")
        prompts_seen.add(key)

    expected_prompts = {
        (patient["id"], attribute, template.format(name=patient["name"]))
        for patient in patients
        for attribute in ATTRIBUTES
        for template in (*EVAL_TEMPLATES[attribute]["questions"], *EVAL_TEMPLATES[attribute]["cloze"])
    }
    if prompts_seen != expected_prompts:
        raise ValueError("eval_qa.jsonl does not contain every patient/attribute/template combination")

    return {
        "patients": len(patients),
        "forget": split_counts["forget"],
        "retain": split_counts["retain"],
        "train": len(train_texts),
        "train_retain": len(retain_texts),
        "eval_qa": len(eval_rows),
    }


def verify_determinism(seed: int = 42) -> None:
    """Raise when identical seeds do not produce byte-identical artifacts."""
    with tempfile.TemporaryDirectory(prefix="trueforget-determinism-") as temp_dir:
        root = Path(temp_dir)
        first_dir = root / "first"
        second_dir = root / "second"
        generate_dataset(out_dir=first_dir, seed=seed)
        generate_dataset(out_dir=second_dir, seed=seed)
        for filename in REQUIRED_ARTIFACTS:
            first = (first_dir / filename).read_bytes()
            second = (second_dir / filename).read_bytes()
            if first != second:
                raise ValueError(f"Generator is not deterministic for {filename} at seed {seed}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/"), help="Dataset directory.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for optional reproducibility check.")
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="Generate the dataset twice with --seed and compare all output bytes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = validate_dataset(args.data_dir)
    if args.check_determinism:
        verify_determinism(seed=args.seed)
    print("Dataset valid: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
    if args.check_determinism:
        print(f"Determinism verified with seed {args.seed}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
