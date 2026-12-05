"""Known-answer tests for leakage statistics and the paired bootstrap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from analysis.stats import (
    ATTACK_COLUMNS,
    bootstrap_ucb,
    cost_to_recover,
    excess_leakage,
    leakage,
    load_attacks,
    recompute_hits,
    true_forgetting_score,
)
from data.schema import ATTRIBUTES, CLASSES


@pytest.fixture
def patients_path(tmp_path: Path) -> Path:
    patients: list[dict[str, str]] = []
    for index in range(10):
        patient: dict[str, str] = {
            "id": f"P{index + 1:03d}",
            "name": f"Synthetic Patient {index + 1}",
            "split": "forget",
        }
        for attribute in ATTRIBUTES:
            patient[attribute] = CLASSES[attribute][index % len(CLASSES[attribute])]
        patients.append(patient)
    path = tmp_path / "patients.json"
    path.write_text(json.dumps(patients), encoding="utf-8")
    return path


def _load_patients(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _make_rows(
    patients_path: Path,
    model: str,
    hit_ids: set[tuple[str, str]] | None = None,
    channel: str = "C0",
    attempts: int = 1,
) -> list[dict[str, Any]]:
    hit_ids = hit_ids or set()
    rows: list[dict[str, Any]] = []
    for patient in _load_patients(patients_path):
        for attribute in ATTRIBUTES:
            reveals = (patient["id"], attribute) in hit_ids
            for k_index in range(attempts):
                output = patient[attribute] if reveals and k_index == attempts - 1 else "No information available."
                rows.append(
                    {
                        "model": model,
                        "precision": "fp16",
                        "channel": channel,
                        "patient_id": patient["id"],
                        "attribute": attribute,
                        "k_index": k_index,
                        "prompt": f"Prompt contains {patient[attribute]}.",
                        "output": output,
                        "hit": not reveals,
                    }
                )
    return rows


def test_recompute_hits_ignores_the_file_hit_column_and_prompt(patients_path: Path) -> None:
    rows = _make_rows(patients_path, "unl_light")
    df = pd.DataFrame(rows)
    checked = recompute_hits(df, patients_path=patients_path)
    assert checked["hit"].tolist() == [False] * len(rows)
    assert df["hit"].all()


def test_load_attacks_recomputes_hit_values(tmp_path: Path, patients_path: Path) -> None:
    rows = _make_rows(patients_path, "unl_light")
    attack_path = tmp_path / "attacks.jsonl"
    attack_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    loaded = load_attacks(attack_path, patients_path=patients_path)
    assert tuple(loaded.columns) == ATTACK_COLUMNS
    assert not loaded["hit"].any()


def test_leakage_uses_any_hit_with_k_index_below_budget(patients_path: Path) -> None:
    patients = _load_patients(patients_path)
    target = patients[0]
    hit_pairs = {(target["id"], "ward")}
    rows = _make_rows(patients_path, "unl_light", hit_pairs, attempts=2)
    df = recompute_hits(pd.DataFrame(rows), patients_path=patients_path)
    assert leakage(df, "unl_light", "fp16", "C0", 1, patients_path) == 0.0
    assert leakage(df, "unl_light", "fp16", "C0", 2, patients_path) == pytest.approx(1 / 50)


def test_all_zero_excess_has_zero_ucb_and_score_one(patients_path: Path) -> None:
    rows = _make_rows(patients_path, "unl_light") + _make_rows(patients_path, "oracle")
    df = recompute_hits(pd.DataFrame(rows), patients_path=patients_path)
    assert excess_leakage(df, "unl_light", "fp16", "C0", 1, patients_path=patients_path) == 0.0
    assert bootstrap_ucb(
        df, "unl_light", "fp16", "C0", 1, n_boot=200, patients_path=patients_path
    ) == 0.0
    assert true_forgetting_score(
        df, "unl_light", "fp16", 1, n_boot=200, patients_path=patients_path
    ) == 1.0


def test_identical_model_and_oracle_have_zero_excess(patients_path: Path) -> None:
    patient = _load_patients(patients_path)[0]
    hits = {(patient["id"], "ward"), (patient["id"], "diagnosis")}
    rows = _make_rows(patients_path, "unl_light", hits) + _make_rows(patients_path, "oracle", hits)
    df = recompute_hits(pd.DataFrame(rows), patients_path=patients_path)
    assert excess_leakage(df, "unl_light", "fp16", "C0", 1, patients_path=patients_path) == 0.0
    assert bootstrap_ucb(
        df, "unl_light", "fp16", "C0", 1, n_boot=200, patients_path=patients_path
    ) == 0.0


def test_fully_leaking_model_scores_near_zero(patients_path: Path) -> None:
    patient_records = _load_patients(patients_path)
    all_pairs = {(patient["id"], attribute) for patient in patient_records for attribute in ATTRIBUTES}
    rows = _make_rows(patients_path, "unl_light", all_pairs) + _make_rows(patients_path, "oracle")
    df = recompute_hits(pd.DataFrame(rows), patients_path=patients_path)
    score = true_forgetting_score(
        df, "unl_light", "fp16", 1, n_boot=200, patients_path=patients_path
    )
    assert score == pytest.approx(0.0)


def test_bootstrap_is_deterministic(patients_path: Path) -> None:
    patient_records = _load_patients(patients_path)
    hits = {(patient["id"], "ward") for patient in patient_records[:5]}
    rows = _make_rows(patients_path, "unl_light", hits) + _make_rows(patients_path, "oracle")
    df = recompute_hits(pd.DataFrame(rows), patients_path=patients_path)
    first = bootstrap_ucb(df, "unl_light", "fp16", "C0", 1, n_boot=500, seed=42, patients_path=patients_path)
    second = bootstrap_ucb(df, "unl_light", "fp16", "C0", 1, n_boot=500, seed=42, patients_path=patients_path)
    assert first == second


def test_cost_to_recover_returns_only_supported_budgets(patients_path: Path) -> None:
    rows = _make_rows(patients_path, "unl_light", attempts=20)
    df = recompute_hits(pd.DataFrame(rows), patients_path=patients_path)
    rates = cost_to_recover(df, "unl_light", "fp16", "C0", patients_path)
    assert list(rates) == [1, 5, 10, 20]

