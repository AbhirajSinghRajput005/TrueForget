"""Contract and reproducibility tests for generated mock attack results."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.make_mock_results import ATTACK_FIELDS, CHANNELS, MODELS, PRECISIONS, make_mock_results


def test_mock_results_are_deterministic_and_use_the_attack_contract(tmp_path: Path) -> None:
    first = make_mock_results(tmp_path / "first", seed=42)
    second = make_mock_results(tmp_path / "second", seed=42)
    assert first["attacks"].read_bytes() == second["attacks"].read_bytes()
    assert first["utility"].read_bytes() == second["utility"].read_bytes()

    with first["attacks"].open("r", encoding="utf-8") as handle:
        first_row = json.loads(next(handle))
    assert tuple(first_row) == ATTACK_FIELDS

    utility = json.loads(first["utility"].read_text(encoding="utf-8"))
    assert set(utility) == set(MODELS)
    assert set(PRECISIONS) == {"fp16", "nf4"}
    assert set(CHANNELS) == {"C0", "C1", "C2"}
