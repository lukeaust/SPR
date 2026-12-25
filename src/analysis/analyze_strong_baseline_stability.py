#!/usr/bin/env python3
"""Audit the locked three-seed validation stability gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.experiments.strong_stability import DEFAULT_WAVE_CONFIG, PARENT_CONFIG
from src.experiments.strong_stability import load_wave as load_wave1
from src.experiments.strong_stability_wave2 import load_wave as load_wave2
from src.experiments.strong_tuning import load_protocol

try:
    from src.analysis.select_strong_baseline_weights import (
        BOUNDARY,
        TEMPORAL,
        mechanism_improves,
        mechanism_ok,
    )
except ModuleNotFoundError:
    from select_strong_baseline_weights import (
        BOUNDARY,
        TEMPORAL,
        mechanism_improves,
        mechanism_ok,
    )


def load_summaries(root: Path) -> pd.DataFrame:
    paths = sorted(root.rglob("summary.csv"))
    if not paths:
        raise RuntimeError(f"No stability summaries found under {root}")
    return pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)


def validate_validation_only(rows: pd.DataFrame, expected_rows: int) -> None:
    if len(rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, found {len(rows)}")
    if not (rows["evaluation_split"] == "validation").all():
        raise RuntimeError("Non-validation row found in stability inputs")
    flags = rows["test_set_evaluated"].astype(str).str.lower()
    if not flags.isin({"false", "0"}).all():
        raise RuntimeError("A stability row reports test-set evaluation")


def analyze_stability(
    phase_a_rows: pd.DataFrame,
    phase_b_rows: pd.DataFrame,
    protocol: dict,
    wave: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    method = wave["protocol"]["method"]
    seeds = [int(protocol["protocol"]["tuning_seed"]), *wave["protocol"]["additional_seeds"]]
    rule = protocol["selection_rule"]
    tolerance = float(rule["mechanism_total_magnitude_tolerance_ratio"])
    minimum = float(rule["at_least_one_mechanism_relative_improvement"])
    combined_parts: list[pd.DataFrame] = []
    gate_rows: list[dict] = []

    for dataset, selected in wave["selected_pairs"].items():
        candidate_name = selected["configuration"]
        seed42 = phase_a_rows[
            (phase_a_rows["method"] == method)
            & (phase_a_rows["dataset"] == dataset)
            & (phase_a_rows["configuration"].isin(["base", candidate_name]))
            & (phase_a_rows["seed"] == seeds[0])
        ]
        later = phase_b_rows[
            (phase_b_rows["method"] == method)
            & (phase_b_rows["dataset"] == dataset)
            & (phase_b_rows["configuration"].isin(["base", candidate_name]))
        ]
        pair = pd.concat([seed42, later], ignore_index=True)
        expected_keys = {(configuration, seed) for configuration in ["base", candidate_name] for seed in seeds}
        observed_keys = set(zip(pair["configuration"], pair["seed"].astype(int)))
        if len(pair) != 6 or observed_keys != expected_keys:
            raise RuntimeError(
                f"Incomplete stability pair for {method}/{dataset}: "
                f"expected {sorted(expected_keys)}, observed {sorted(observed_keys)}"
            )
        pair = pair.sort_values(["seed", "configuration"]).copy()
        combined_parts.append(pair)
        base = pair[pair["configuration"] == "base"]
        candidate = pair[pair["configuration"] == candidate_name]
        base_mean = base[["mae_days", TEMPORAL, BOUNDARY]].mean()
        candidate_mean = candidate[["mae_days", TEMPORAL, BOUNDARY]].mean()
        accuracy_ok = float(candidate_mean["mae_days"]) <= float(base_mean["mae_days"])
        retained = mechanism_ok(candidate_mean, base_mean, tolerance)
        improved = mechanism_improves(candidate_mean, base_mean, minimum)
        seed_deltas = []
        for seed in seeds:
            base_seed = base[base["seed"] == seed].iloc[0]
            candidate_seed = candidate[candidate["seed"] == seed].iloc[0]
            seed_deltas.append(float(candidate_seed["mae_days"] - base_seed["mae_days"]))
        gate_rows.append(
            {
                "method": method,
                "dataset": dataset,
                "configuration": candidate_name,
                "seeds": ",".join(str(seed) for seed in seeds),
                "base_mean_mae_days": float(base_mean["mae_days"]),
                "candidate_mean_mae_days": float(candidate_mean["mae_days"]),
                "mean_mae_delta_days": float(candidate_mean["mae_days"] - base_mean["mae_days"]),
                "seed42_mae_delta_days": seed_deltas[0],
                "seed123_mae_delta_days": seed_deltas[1],
                "seed456_mae_delta_days": seed_deltas[2],
                "temporal_relative_change": (
                    float(candidate_mean[TEMPORAL] - base_mean[TEMPORAL]) / float(base_mean[TEMPORAL])
                    if float(base_mean[TEMPORAL]) > 0.0
                    else 0.0
                ),
                "boundary_relative_change": (
                    float(candidate_mean[BOUNDARY] - base_mean[BOUNDARY]) / float(base_mean[BOUNDARY])
                    if float(base_mean[BOUNDARY]) > 0.0
                    else 0.0
                ),
                "accuracy_gate": accuracy_ok,
                "mechanism_tolerance_gate": retained,
                "mechanism_improvement_gate": improved,
                "stability_gate": accuracy_ok and retained and improved,
            }
        )
    combined = pd.concat(combined_parts, ignore_index=True)
    return combined, pd.DataFrame(gate_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-a-runs", type=Path, required=True)
    parser.add_argument("--phase-b-root", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, default=PARENT_CONFIG)
    parser.add_argument("--wave-config", type=Path, default=DEFAULT_WAVE_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = load_protocol(args.protocol_config.resolve())
    wave_path = args.wave_config.resolve()
    wave_id = yaml.safe_load(wave_path.read_text(encoding="utf-8"))["protocol"]["id"]
    wave = load_wave2(wave_path) if wave_id == "strong_baseline_stability_wave2" else load_wave1(wave_path)
    phase_a_rows = pd.read_csv(args.phase_a_runs.resolve())
    phase_b_root = args.phase_b_root.resolve()
    phase_b_rows = load_summaries(phase_b_root)
    validate_validation_only(phase_b_rows, int(wave["expected_new_runs"]))
    test_predictions = sorted(phase_b_root.rglob("predictions_test*.csv"))
    if test_predictions:
        raise RuntimeError(f"Test prediction files found: {test_predictions[:3]}")
    combined, gates = analyze_stability(phase_a_rows, phase_b_rows, protocol, wave)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "stability_validation_runs.csv", index=False)
    gates.to_csv(output_dir / "stability_gate.csv", index=False)
    audit = {
        "protocol_id": wave["protocol"]["id"],
        "evaluation": "validation_only",
        "phase_a_rows_reused": len(combined) - len(phase_b_rows),
        "phase_b_rows": len(phase_b_rows),
        "test_prediction_files": 0,
        "pairs": len(gates),
        "passed": int(gates["stability_gate"].sum()),
        "failed": int((~gates["stability_gate"]).sum()),
    }
    (output_dir / "stability_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit), flush=True)
    print(gates.to_csv(index=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
