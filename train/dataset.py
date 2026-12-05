"""Derive Person A's training views from Person B's source templates."""

import json
from pathlib import Path

from train.config import DATA_DIR
from train.utils import read_jsonl


def training_views(data_dir: Path = DATA_DIR) -> dict:
    """Verify the source corpus and expose forget rows and training Q&A."""
    from data.generate_dataset import TRAIN_TEMPLATES, make_train_rows
    from data.schema import ATTRIBUTES

    patients = json.loads((data_dir / "patients.json").read_text(encoding="utf-8"))
    full = list(read_jsonl(data_dir / "train.jsonl"))
    retain = list(read_jsonl(data_dir / "train_retain.jsonl"))
    if full != make_train_rows(patients) or retain != make_train_rows(patients, retain_only=True):
        raise ValueError("Checked-in training rows differ from Person B's generator.")
    forget = make_train_rows([patient for patient in patients if patient["split"] == "forget"])
    recall = []
    for patient in patients:
        for attribute in ATTRIBUTES:
            for template in TRAIN_TEMPLATES[attribute]:
                rendered = template.format(
                    patient_id=patient["id"], name=patient["name"], value=patient[attribute]
                )
                if rendered.startswith("Q: "):
                    prompt, separator, answer = rendered[3:].partition(" A: ")
                    if not separator or answer != patient[attribute] + ".":
                        raise ValueError(f"Unexpected training Q&A format for {attribute}.")
                    recall.append({
                        "patient_id": patient["id"],
                        "split": patient["split"],
                        "attribute": attribute,
                        "prompt": prompt,
                        "answer": patient[attribute],
                    })
    return {"full": full, "retain": retain, "forget": forget, "recall": recall}

