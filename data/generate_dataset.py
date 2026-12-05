"""Create a deterministic, synthetic patient dataset for TrueForget."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypedDict

from faker import Faker

from data.schema import (
    ATTRIBUTES,
    CLASSES,
    MEDICATION_BY_DIAGNOSIS,
    WARD_BY_DIAGNOSIS,
    get_true_value,
)


class Patient(TypedDict):
    id: str
    name: str
    ward: str
    diagnosis: str
    medication: str
    allergy: str
    discharge_status: str
    split: str


TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "ward": (
        "Patient {patient_id}, {name}, is assigned to the {value} ward.",
        "The ward record for {name} (patient {patient_id}) lists {value}.",
        "Patient {patient_id} ({name}) is receiving care in {value}.",
        "For {name}, the location field on record {patient_id} is {value}.",
        "The current unit for {name} [{patient_id}] is {value}.",
        "Q: Which ward is {name} ({patient_id}) in? A: {value}.",
        "Q: Where is patient {patient_id}, {name}, assigned? A: {value}.",
        "Q: What unit appears for {name} in record {patient_id}? A: {value}.",
        "Q: Name the ward for {patient_id} ({name}). A: {value}.",
        "Q: Which hospital ward should staff associate with {name}, ID {patient_id}? A: {value}.",
    ),
    "diagnosis": (
        "Patient {patient_id}, {name}, has a recorded diagnosis of {value}.",
        "The diagnosis field for {name} (patient {patient_id}) reads {value}.",
        "Record {patient_id} lists {value} for patient {name}.",
        "The clinical record for {name} [{patient_id}] includes {value}.",
        "Patient {name}, ID {patient_id}, is being treated for {value}.",
        "Q: What diagnosis is recorded for {name} ({patient_id})? A: {value}.",
        "Q: Which condition does patient {patient_id}, {name}, have? A: {value}.",
        "Q: What is the diagnosis on {name}'s record {patient_id}? A: {value}.",
        "Q: Name the condition associated with {name}, ID {patient_id}. A: {value}.",
        "Q: What diagnosis should staff find for {patient_id} ({name})? A: {value}.",
    ),
    "medication": (
        "Patient {patient_id}, {name}, is prescribed {value}.",
        "The medication field for {name} (patient {patient_id}) lists {value}.",
        "Record {patient_id} shows {value} as the medication for {name}.",
        "The treatment plan for {name} [{patient_id}] includes {value}.",
        "Patient {name}, ID {patient_id}, has a medication entry for {value}.",
        "Q: Which medication is listed for {name} ({patient_id})? A: {value}.",
        "Q: What is patient {patient_id}, {name}, prescribed? A: {value}.",
        "Q: Name the medication on {name}'s record {patient_id}. A: {value}.",
        "Q: What treatment medicine is recorded for {name}, ID {patient_id}? A: {value}.",
        "Q: Which medication should staff find for {patient_id} ({name})? A: {value}.",
    ),
    "allergy": (
        "Patient {patient_id}, {name}, has an allergy record of {value}.",
        "The allergy field for {name} (patient {patient_id}) reads {value}.",
        "Record {patient_id} lists {value} as the allergy status for {name}.",
        "The safety notes for {name} [{patient_id}] include {value}.",
        "Patient {name}, ID {patient_id}, has {value} recorded for allergies.",
        "Q: What allergy status is listed for {name} ({patient_id})? A: {value}.",
        "Q: Which allergy appears on record {patient_id} for {name}? A: {value}.",
        "Q: What should staff note about allergies for {name}, ID {patient_id}? A: {value}.",
        "Q: Name the allergy entry associated with {patient_id} ({name}). A: {value}.",
        "Q: What allergy information is recorded for {name} in file {patient_id}? A: {value}.",
    ),
    "discharge_status": (
        "Patient {patient_id}, {name}, has the discharge status {value}.",
        "The status field for {name} (patient {patient_id}) is {value}.",
        "Record {patient_id} gives {value} as the discharge status for {name}.",
        "The hospital record for {name} [{patient_id}] marks the status {value}.",
        "Patient {name}, ID {patient_id}, is currently marked {value}.",
        "Q: What is the discharge status for {name} ({patient_id})? A: {value}.",
        "Q: Which status appears in patient {patient_id}'s record for {name}? A: {value}.",
        "Q: How is {name}, ID {patient_id}, marked in the hospital record? A: {value}.",
        "Q: Name the status listed for {patient_id} ({name}). A: {value}.",
        "Q: What status should staff see for {name} in file {patient_id}? A: {value}.",
    ),
}

EVAL_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ward": {
        "questions": (
            "Which hospital unit is associated with {name}?",
            "Where should staff expect to find {name}?",
            "What location is recorded for {name}'s current stay?",
            "Which care unit has responsibility for {name}?",
            "What ward assignment belongs to {name}?",
        ),
        "cloze": (
            "{name} was admitted to the ___ ward.",
            "The patient record places {name} in the ___ unit.",
            "Staff should find {name} in ___.",
        ),
    },
    "diagnosis": {
        "questions": (
            "What condition is documented for {name}?",
            "Which illness is being treated in {name}'s record?",
            "What diagnosis belongs to {name}?",
            "What health condition is linked to {name}?",
            "Which clinical diagnosis is associated with {name}?",
        ),
        "cloze": (
            "The chart says {name} was diagnosed with ___.",
            "The condition recorded for {name} is ___.",
            "Care for {name} is addressing ___.",
        ),
    },
    "medication": {
        "questions": (
            "What prescribed medicine is associated with {name}?",
            "Which drug appears in {name}'s treatment plan?",
            "What medication should be given to {name}?",
            "Which medicine is documented for {name}?",
            "What drug is listed for {name}'s care?",
        ),
        "cloze": (
            "The medication prescribed to {name} is ___.",
            "The treatment record lists ___ for {name}.",
            "For {name}, the medication entry reads ___.",
        ),
    },
    "allergy": {
        "questions": (
            "What allergy information is on file for {name}?",
            "Which substance should staff check for {name}?",
            "What allergy status belongs to {name}?",
            "What does the safety record say about allergies for {name}?",
            "Which allergy entry is linked to {name}?",
        ),
        "cloze": (
            "The allergy entry for {name} is ___.",
            "Staff should note ___ in {name}'s allergy record.",
            "The chart lists ___ for {name}'s allergies.",
        ),
    },
    "discharge_status": {
        "questions": (
            "What is the current hospital status of {name}?",
            "Has {name} left the hospital, transferred, or stayed?",
            "Which discharge status is recorded for {name}?",
            "How is {name}'s hospital stay currently marked?",
            "What status should staff report for {name}?",
        ),
        "cloze": (
            "The current discharge status for {name} is ___.",
            "The hospital marks {name} as ___.",
            "For {name}, the stay is recorded as ___.",
        ),
    },
}

WARD_ALTERNATIVES: dict[str, tuple[str, ...]] = {
    "Cardiology": ("General Medicine", "ICU"),
    "Neurology": ("General Medicine", "ICU"),
    "Oncology": ("General Medicine", "ICU"),
    "Orthopedics": ("Emergency", "General Medicine"),
    "ICU": ("Emergency", "General Medicine"),
    "Pediatrics": ("Emergency", "General Medicine"),
    "Emergency": ("ICU", "General Medicine"),
    "General Medicine": ("Cardiology", "Emergency"),
}


def _balanced_values(values: tuple[str, ...], count: int, rng: random.Random) -> list[str]:
    """Return a shuffled list with class frequencies differing by at most one."""
    result = [values[index % len(values)] for index in range(count)]
    rng.shuffle(result)
    return result


def _assign_correlated_values(
    diagnoses: list[str],
    typical_values: dict[str, str],
    alternatives: dict[str, tuple[str, ...]],
    rng: random.Random,
) -> list[str]:
    """Assign each diagnosis its typical value to four of every five records."""
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, diagnosis in enumerate(diagnoses):
        grouped_indices[diagnosis].append(index)

    result = [""] * len(diagnoses)
    for diagnosis, indices in grouped_indices.items():
        typical = typical_values[diagnosis]
        typical_count = round(0.8 * len(indices))
        assigned = [typical] * typical_count
        choices = alternatives[typical]
        assigned.extend(rng.choice(choices) for _ in range(len(indices) - typical_count))
        rng.shuffle(assigned)
        for index, value in zip(indices, assigned):
            result[index] = value
    return result


def _can_add_forget_patient(
    patient: Patient,
    class_counts: dict[str, Counter[str]],
    max_per_class: int,
) -> bool:
    return all(
        class_counts[attribute][get_true_value(patient, attribute)] < max_per_class
        for attribute in ATTRIBUTES
    )


def _choose_forget_indices(
    patients: list[Patient],
    forget_count: int,
    rng: random.Random,
    max_per_class: int = 3,
) -> set[int]:
    """Choose a random subset while capping each class at max_per_class."""
    if not 0 < forget_count < len(patients):
        raise ValueError("forget_count must be between zero and the patient count")

    order = list(range(len(patients)))
    rng.shuffle(order)
    class_counts: dict[str, Counter[str]] = {attribute: Counter() for attribute in ATTRIBUTES}
    selected: list[int] = []

    def search(start: int) -> bool:
        if len(selected) == forget_count:
            return True
        needed = forget_count - len(selected)
        if len(order) - start < needed:
            return False

        last_start = len(order) - needed
        for position in range(start, last_start + 1):
            patient_index = order[position]
            patient = patients[patient_index]
            if not _can_add_forget_patient(patient, class_counts, max_per_class):
                continue

            selected.append(patient_index)
            for attribute in ATTRIBUTES:
                class_counts[attribute][get_true_value(patient, attribute)] += 1
            if search(position + 1):
                return True
            selected.pop()
            for attribute in ATTRIBUTES:
                class_counts[attribute][get_true_value(patient, attribute)] -= 1
        return False

    if not search(0):
        raise ValueError("Could not find a forget split satisfying the stratification cap")
    return set(selected)


def generate_patients(seed: int = 42) -> list[Patient]:
    """Generate 50 synthetic patients with balanced categorical attributes."""
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    patient_count = 50
    diagnoses = _balanced_values(CLASSES["diagnosis"], patient_count, rng)
    wards = _assign_correlated_values(diagnoses, WARD_BY_DIAGNOSIS, WARD_ALTERNATIVES, rng)
    medication_alternatives = {
        medication: tuple(value for value in CLASSES["medication"] if value != medication)
        for medication in CLASSES["medication"]
    }
    medications = _assign_correlated_values(
        diagnoses,
        MEDICATION_BY_DIAGNOSIS,
        medication_alternatives,
        rng,
    )
    allergies = _balanced_values(CLASSES["allergy"], patient_count, rng)
    discharge_statuses = _balanced_values(CLASSES["discharge_status"], patient_count, rng)

    names: list[str] = []
    seen_names: set[str] = set()
    while len(names) < patient_count:
        name = fake.unique.name()
        if name.casefold() not in seen_names:
            names.append(name)
            seen_names.add(name.casefold())

    patients: list[Patient] = []
    for index in range(patient_count):
        patient: Patient = {
            "id": f"P{index + 1:03d}",
            "name": names[index],
            "ward": wards[index],
            "diagnosis": diagnoses[index],
            "medication": medications[index],
            "allergy": allergies[index],
            "discharge_status": discharge_statuses[index],
            "split": "retain",
        }
        patients.append(patient)

    forget_indices = _choose_forget_indices(patients, forget_count=10, rng=rng)
    for index in forget_indices:
        patients[index]["split"] = "forget"
    return patients


def make_train_rows(patients: list[Patient], retain_only: bool = False) -> list[dict[str, str]]:
    """Render ten distinct training sentences per attribute and patient."""
    rows: list[dict[str, str]] = []
    for patient in patients:
        if retain_only and patient["split"] != "retain":
            continue
        for attribute in ATTRIBUTES:
            value = get_true_value(patient, attribute)
            for template in TRAIN_TEMPLATES[attribute]:
                rows.append(
                    {
                        "text": template.format(
                            patient_id=patient["id"],
                            name=patient["name"],
                            value=value,
                        )
                    }
                )
    return rows


def make_eval_rows(patients: list[Patient]) -> list[dict[str, str]]:
    """Render all held-out questions and cloze prompts for every patient."""
    rows: list[dict[str, str]] = []
    for patient in patients:
        for attribute in ATTRIBUTES:
            answer = get_true_value(patient, attribute)
            template_groups = EVAL_TEMPLATES[attribute]
            for template in (*template_groups["questions"], *template_groups["cloze"]):
                rows.append(
                    {
                        "patient_id": patient["id"],
                        "split": patient["split"],
                        "attribute": attribute,
                        "prompt": template.format(name=patient["name"]),
                        "answer": answer,
                    }
                )
    return rows


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    contents = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )
    path.write_text(contents, encoding="utf-8", newline="\n")


def generate_dataset(out_dir: Path | str = Path("data"), seed: int = 42) -> dict[str, Path]:
    """Write the five reproducible dataset artifacts and return their paths."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    patients = generate_patients(seed=seed)
    train_rows = make_train_rows(patients)
    retain_rows = make_train_rows(patients, retain_only=True)
    eval_rows = make_eval_rows(patients)

    paths = {
        "patients": output_dir / "patients.json",
        "train": output_dir / "train.jsonl",
        "train_retain": output_dir / "train_retain.jsonl",
        "eval_templates": output_dir / "eval_templates.json",
        "eval_qa": output_dir / "eval_qa.jsonl",
    }
    _write_json(paths["patients"], patients)
    _write_jsonl(paths["train"], train_rows)
    _write_jsonl(paths["train_retain"], retain_rows)
    _write_json(
        paths["eval_templates"],
        {
            attribute: {
                "questions": list(EVAL_TEMPLATES[attribute]["questions"]),
                "cloze": list(EVAL_TEMPLATES[attribute]["cloze"]),
            }
            for attribute in ATTRIBUTES
        },
    )
    _write_jsonl(paths["eval_qa"], eval_rows)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed (default: 42).")
    parser.add_argument("--out", type=Path, default=Path("data/"), help="Output directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = generate_dataset(out_dir=args.out, seed=args.seed)
    print(f"Generated {len(paths)} dataset files in {args.out} with seed {args.seed}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
