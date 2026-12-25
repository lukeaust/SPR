#!/usr/bin/env python3
"""Apply the locked Phase A validation-only SPR selection rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.experiments.strong_tuning import DEFAULT_CONFIG, build_phase_a_jobs, load_protocol

TEMPORAL = "temporal_violation_total_days_per_1k_pairs"
BOUNDARY = "boundary_excess_total_days_per_1k_samples"


def load_phase_a_rows(artifact_root: Path) -> pd.DataFrame:
    summaries = sorted(artifact_root.rglob("summary.csv"))
    if not summaries:
        return pd.DataFrame()
    return pd.concat((pd.read_csv(path) for path in summaries), ignore_index=True)


def mechanism_ok(candidate: pd.Series, base: pd.Series, tolerance: float) -> bool:
    for metric in (TEMPORAL, BOUNDARY):
        base_value = float(base[metric])
        candidate_value = float(candidate[metric])
        if base_value == 0.0:
            if candidate_value != 0.0:
                return False
        elif candidate_value > base_value * tolerance:
            return False
    return True


def mechanism_improves(candidate: pd.Series, base: pd.Series, minimum: float) -> bool:
    improvements = []
    for metric in (TEMPORAL, BOUNDARY):
        base_value = float(base[metric])
        candidate_value = float(candidate[metric])
        if base_value > 0.0:
            improvements.append((base_value - candidate_value) / base_value)
    return bool(improvements) and max(improvements) >= minimum


def select_candidates(rows: pd.DataFrame, protocol: dict) -> pd.DataFrame:
    rule = protocol["selection_rule"]
    expected_group_runs = int(protocol["tuning"]["grid_runs_per_method_dataset"])
    tolerance = float(rule["mechanism_total_magnitude_tolerance_ratio"])
    minimum = float(rule["at_least_one_mechanism_relative_improvement"])
    selections: list[dict] = []
    for method in protocol["protocol"]["selected_methods"]:
        for dataset in protocol["protocol"]["datasets"]:
            group = rows[(rows["method"] == method) & (rows["dataset"] == dataset)]
            base_rows = group[group["configuration"] == "base"]
            if len(base_rows) != 1:
                selections.append(
                    {
                        "method": method,
                        "dataset": dataset,
                        "status": "incomplete",
                        "reason": f"expected_one_base_found_{len(base_rows)}",
                    }
                )
                continue
            base = base_rows.iloc[0]
            if len(group) != expected_group_runs:
                selections.append(
                    {
                        "method": method,
                        "dataset": dataset,
                        "status": "incomplete",
                        "reason": "grid_incomplete",
                        "completed_runs": len(group),
                        "base_mae_days": float(base["mae_days"]),
                    }
                )
                continue
            eligible: list[pd.Series] = []
            for _, candidate in group[group["configuration"] != "base"].iterrows():
                if float(candidate["mae_days"]) > float(base["mae_days"]):
                    continue
                if not mechanism_ok(candidate, base, tolerance):
                    continue
                if not mechanism_improves(candidate, base, minimum):
                    continue
                eligible.append(candidate)
            if not eligible:
                selections.append(
                    {
                        "method": method,
                        "dataset": dataset,
                        "status": "negative",
                        "reason": "no_eligible_candidate",
                        "completed_runs": len(group),
                        "base_mae_days": float(base["mae_days"]),
                    }
                )
                continue
            selected = min(
                eligible,
                key=lambda row: (
                    float(row["mae_days"]),
                    float(row["lambda_mono"]) + float(row["lambda_bound"]),
                ),
            )
            selections.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "status": "selected",
                    "configuration": selected["configuration"],
                    "lambda_mono": float(selected["lambda_mono"]),
                    "lambda_bound": float(selected["lambda_bound"]),
                    "mono_multiplier": float(selected["mono_multiplier"]),
                    "bound_multiplier": float(selected["bound_multiplier"]),
                    "base_mae_days": float(base["mae_days"]),
                    "selected_mae_days": float(selected["mae_days"]),
                    "mae_delta_days": float(selected["mae_days"] - base["mae_days"]),
                    "temporal_relative_change": (
                        float(selected[TEMPORAL] - base[TEMPORAL]) / float(base[TEMPORAL])
                        if float(base[TEMPORAL]) > 0.0
                        else 0.0
                    ),
                    "boundary_relative_change": (
                        float(selected[BOUNDARY] - base[BOUNDARY]) / float(base[BOUNDARY])
                        if float(base[BOUNDARY]) > 0.0
                        else 0.0
                    ),
                }
            )
    return pd.DataFrame(selections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("results/artifacts/strong_baseline_fair_tuning_v1")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = load_protocol(args.config.resolve())
    artifact_root = args.artifact_root.resolve()
    output_dir = (args.output_dir or artifact_root / "analysis").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_phase_a_rows(artifact_root)
    expected = len(build_phase_a_jobs(protocol))
    if rows.empty:
        raise RuntimeError("No Phase A summaries found")
    if not (rows["evaluation_split"] == "validation").all():
        raise RuntimeError("Non-validation result found in tuning artifacts")
    test_flags = rows["test_set_evaluated"].astype(str).str.lower()
    if not test_flags.isin({"false", "0"}).all():
        raise RuntimeError("A tuning row reports test-set evaluation")
    forbidden = list(artifact_root.rglob("predictions_*.csv"))
    if forbidden:
        raise RuntimeError(f"Test-style prediction files found: {forbidden[:3]}")
    if len(rows) != expected and not args.allow_partial:
        raise RuntimeError(f"Expected {expected} rows, found {len(rows)}")
    selections = select_candidates(rows, protocol)
    rows.sort_values(["method", "dataset", "configuration"]).to_csv(
        output_dir / "phase_a_runs.csv", index=False
    )
    selections.to_csv(output_dir / "phase_a_selection.csv", index=False)
    audit = {
        "protocol_id": protocol["protocol"]["id"],
        "evaluation": "validation_only",
        "expected_rows": expected,
        "observed_rows": len(rows),
        "complete": len(rows) == expected,
        "test_style_prediction_files": 0,
        "selection_status_counts": selections["status"].value_counts().to_dict(),
    }
    (output_dir / "phase_a_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
