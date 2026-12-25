#!/usr/bin/env python3
"""Audit locked five-seed strong-baseline test runs without selecting on test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import binomtest

EXPECTED_SEEDS = {42, 123, 456, 789, 2024}


def load_rows(roots: list[Path]) -> pd.DataFrame:
    paths = sorted(path for root in roots for path in root.resolve().rglob("summary.csv"))
    if not paths:
        raise RuntimeError("No confirmatory summary.csv files found")
    rows = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    if not (rows["evaluation_split"] == "test").all():
        raise RuntimeError("A non-test row was supplied to confirmatory analysis")
    if rows["test_results_used_for_selection"].astype(str).str.lower().isin({"true", "1"}).any():
        raise RuntimeError("A run reports test-result use during selection")
    return rows


def expected_pairs(config_paths: list[Path]) -> dict[tuple[str, str], str]:
    pairs = {}
    for path in config_paths:
        config = yaml.safe_load(path.resolve().read_text(encoding="utf-8"))
        method = config["protocol"]["method"]
        for dataset, selected in config["selected_pairs"].items():
            key = (method, dataset)
            if key in pairs:
                raise RuntimeError(f"Duplicate confirmatory pair: {key}")
            pairs[key] = selected["configuration"]
    return pairs


def analyze(rows: pd.DataFrame, pairs: dict[tuple[str, str], str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    paired_rows = []
    for (method, dataset), candidate_name in pairs.items():
        pair = rows[(rows["method"] == method) & (rows["dataset"] == dataset)].copy()
        expected = {(name, seed) for name in ("base", candidate_name) for seed in EXPECTED_SEEDS}
        observed = set(zip(pair["configuration"], pair["seed"].astype(int)))
        if len(pair) != 10 or observed != expected:
            raise RuntimeError(f"Incomplete confirmatory grid for {method}/{dataset}: {sorted(observed)}")
        for configuration in ("base", candidate_name):
            subset = pair[pair["configuration"] == configuration]
            summary_rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "configuration": configuration,
                    "n_seeds": len(subset),
                    "mae_days_mean": subset["mae_days"].mean(),
                    "mae_days_std": subset["mae_days"].std(ddof=1),
                    "rmse_days_mean": subset["rmse_days"].mean(),
                    "rmse_days_std": subset["rmse_days"].std(ddof=1),
                    "temporal_violation_rate_mean": subset["temporal_violation_rate"].mean(),
                    "boundary_violation_rate_mean": subset["boundary_violation_rate"].mean(),
                }
            )
        base = pair[pair["configuration"] == "base"].set_index("seed").sort_index()
        candidate = pair[pair["configuration"] == candidate_name].set_index("seed").sort_index()
        deltas = candidate["mae_days"] - base["mae_days"]
        wins = int((deltas < 0).sum())
        losses = int((deltas > 0).sum())
        non_ties = wins + losses
        paired_rows.append(
            {
                "method": method,
                "dataset": dataset,
                "candidate": candidate_name,
                "mean_mae_delta_days": deltas.mean(),
                "median_mae_delta_days": deltas.median(),
                "wins": wins,
                "losses": losses,
                "ties": int((deltas == 0).sum()),
                "two_sided_sign_p": binomtest(wins, non_ties, 0.5).pvalue if non_ties else 1.0,
                **{f"seed_{seed}_mae_delta_days": deltas.loc[seed] for seed in sorted(EXPECTED_SEEDS)},
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_rows(args.run_root)
    pairs = expected_pairs(args.config)
    summary, paired = analyze(rows, pairs)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows.sort_values(["method", "dataset", "configuration", "seed"]).to_csv(
        output / "strong_baseline_confirmatory_runs.csv", index=False
    )
    summary.to_csv(output / "strong_baseline_confirmatory_summary.csv", index=False)
    paired.to_csv(output / "strong_baseline_confirmatory_paired.csv", index=False)
    audit = {
        "rows": len(rows),
        "pairs": len(pairs),
        "seeds_per_configuration": 5,
        "test_results_used_for_selection": False,
    }
    (output / "strong_baseline_confirmatory_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit))
    print(paired.to_csv(index=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
