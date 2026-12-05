"""Compute matched-oracle leakage bounds and True Forgetting Scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.stats import (
    DEFAULT_PATIENTS_PATH,
    bootstrap_ucb,
    leakage,
    load_attacks,
    recompute_hits,
)


def compute_scores(
    attacks: pd.DataFrame,
    k: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
    patients_path: Path | str = DEFAULT_PATIENTS_PATH,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Build JSON-ready results keyed by model and then precision."""
    if k < 1:
        raise ValueError("k must be a positive integer")
    if n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    df = recompute_hits(attacks, patients_path=patients_path)
    models = sorted(str(value) for value in df["model"].dropna().unique())
    precisions = sorted(str(value) for value in df["precision"].dropna().unique())
    channels = sorted(str(value) for value in df["channel"].dropna().unique())
    if "oracle" not in models:
        raise ValueError("Attack results must include the oracle model")

    scores: dict[str, dict[str, dict[str, Any]]] = {}
    for model in models:
        scores[model] = {}
        for precision in precisions:
            present_channels = [
                channel
                for channel in channels
                if ((df["model"] == model) & (df["precision"] == precision) & (df["channel"] == channel)).any()
            ]
            channel_results: dict[str, dict[str, float]] = {}
            for channel in present_channels:
                model_leakage = leakage(df, model, precision, channel, k, patients_path)
                oracle_leakage = leakage(df, "oracle", precision, channel, k, patients_path)
                excess = max(0.0, model_leakage - oracle_leakage)
                ucb = bootstrap_ucb(
                    df,
                    model,
                    precision,
                    channel,
                    k,
                    n_boot=n_boot,
                    seed=seed,
                    oracle_model="oracle",
                    patients_path=patients_path,
                )
                channel_results[channel] = {
                    "leakage": model_leakage,
                    "oracle_leakage": oracle_leakage,
                    "excess": excess,
                    "ucb": ucb,
                }
            if not channel_results:
                continue
            scores[model][precision] = {
                "channels": channel_results,
                "score": 1.0 - max(result["ucb"] for result in channel_results.values()),
                "k": k,
                "n_boot": n_boot,
            }
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacks", type=Path, default=Path("results/attacks.jsonl"))
    parser.add_argument("--patients", type=Path, default=DEFAULT_PATIENTS_PATH)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/scores.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    attacks = load_attacks(args.attacks, patients_path=args.patients)
    scores = compute_scores(
        attacks,
        k=args.k,
        n_boot=args.n_boot,
        seed=args.seed,
        patients_path=args.patients,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote scores for {len(scores)} models to {args.out} (k={args.k}, n_boot={args.n_boot}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
