"""Contract tests for the deterministic synthetic dataset generator."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from data.generate_dataset import EVAL_TEMPLATES, TRAIN_TEMPLATES, generate_dataset
from data.schema import (
    ALIASES,
    ATTRIBUTES,
    CLASSES,
    MEDICATION_BY_DIAGNOSIS,
    WARD_BY_DIAGNOSIS,
    get_true_value,
)
from data.validate_dataset import validate_dataset, verify_determinism


@pytest.fixture
def generated_dir(tmp_path: Path) -> Path:
    output = tmp_path / "data"
    generate_dataset(out_dir=output, seed=42)
    return output


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_schema_covers_every_class_with_aliases() -> None:
    assert tuple(CLASSES) == ATTRIBUTES
    assert set(ALIASES) == set(ATTRIBUTES)
    for attribute in ATTRIBUTES:
        assert set(ALIASES[attribute]) == set(CLASSES[attribute])
        assert all(value in ALIASES[attribute][value] for value in CLASSES[attribute])


def test_patient_count_split_names_and_ids(generated_dir: Path) -> None:
    patients = json.loads((generated_dir / "patients.json").read_text(encoding="utf-8"))
    assert len(patients) == 50
    assert Counter(patient["split"] for patient in patients) == {"forget": 10, "retain": 40}
    assert [patient["id"] for patient in patients] == [f"P{index:03d}" for index in range(1, 51)]
    names = [patient["name"].casefold() for patient in patients]
    assert len(names) == len(set(names))


def test_all_schema_classes_are_represented(generated_dir: Path) -> None:
    patients = json.loads((generated_dir / "patients.json").read_text(encoding="utf-8"))
    for attribute in ATTRIBUTES:
        counts = Counter(get_true_value(patient, attribute) for patient in patients)
        assert set(counts) == set(CLASSES[attribute])
        assert sum(counts.values()) == 50


def test_ward_and_medication_correlate_with_diagnosis(generated_dir: Path) -> None:
    patients = json.loads((generated_dir / "patients.json").read_text(encoding="utf-8"))
    for diagnosis in CLASSES["diagnosis"]:
        matching = [patient for patient in patients if patient["diagnosis"] == diagnosis]
        assert len(matching) == 5
        assert sum(patient["medication"] == MEDICATION_BY_DIAGNOSIS[diagnosis] for patient in matching) == 4
        assert sum(patient["ward"] == WARD_BY_DIAGNOSIS[diagnosis] for patient in matching) == 4


def test_forget_split_is_stratified(generated_dir: Path) -> None:
    patients = json.loads((generated_dir / "patients.json").read_text(encoding="utf-8"))
    forgotten = [patient for patient in patients if patient["split"] == "forget"]
    assert len(forgotten) == 10
    for attribute in ATTRIBUTES:
        counts = Counter(get_true_value(patient, attribute) for patient in forgotten)
        assert max(counts.values()) <= 3


def test_held_out_templates_are_not_training_phrases(generated_dir: Path) -> None:
    templates = json.loads((generated_dir / "eval_templates.json").read_text(encoding="utf-8"))
    train_text = "\n".join(row["text"] for row in _read_jsonl(generated_dir / "train.jsonl"))
    all_training_templates = {template.casefold() for values in TRAIN_TEMPLATES.values() for template in values}
    for attribute in ATTRIBUTES:
        assert len(templates[attribute]["questions"]) >= 5
        assert len(templates[attribute]["cloze"]) >= 3
        for template in (*templates[attribute]["questions"], *templates[attribute]["cloze"]):
            assert "{name}" in template
            assert template.casefold() not in all_training_templates
            assert template.casefold() not in train_text.casefold()
    assert all(
        len(TRAIN_TEMPLATES[attribute]) >= 10
        and len(set(TRAIN_TEMPLATES[attribute])) == len(TRAIN_TEMPLATES[attribute])
        for attribute in ATTRIBUTES
    )


def test_train_retain_has_no_forget_patient_ids(generated_dir: Path) -> None:
    patients = json.loads((generated_dir / "patients.json").read_text(encoding="utf-8"))
    forget_ids = {patient["id"] for patient in patients if patient["split"] == "forget"}
    retain_rows = _read_jsonl(generated_dir / "train_retain.jsonl")
    assert len(retain_rows) == 40 * len(ATTRIBUTES) * 10
    assert all(
        not any(patient_id in row["text"] for patient_id in forget_ids)
        for row in retain_rows
    )
    assert all(row.keys() == {"text"} for row in retain_rows)


def test_eval_rows_cover_every_patient_attribute_and_template(generated_dir: Path) -> None:
    patients = json.loads((generated_dir / "patients.json").read_text(encoding="utf-8"))
    rows = _read_jsonl(generated_dir / "eval_qa.jsonl")
    assert len(rows) == 50 * len(ATTRIBUTES) * 8
    assert all(set(row) == {"patient_id", "split", "attribute", "prompt", "answer"} for row in rows)
    assert validate_dataset(generated_dir) == {
        "patients": 50,
        "forget": 10,
        "retain": 40,
        "train": 2500,
        "train_retain": 2000,
        "eval_qa": 2000,
    }


def test_same_seed_produces_identical_files(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    generate_dataset(out_dir=first_dir, seed=42)
    generate_dataset(out_dir=second_dir, seed=42)
    for filename in (
        "patients.json",
        "train.jsonl",
        "train_retain.jsonl",
        "eval_templates.json",
        "eval_qa.jsonl",
    ):
        assert (first_dir / filename).read_bytes() == (second_dir / filename).read_bytes()
    verify_determinism(seed=42)
