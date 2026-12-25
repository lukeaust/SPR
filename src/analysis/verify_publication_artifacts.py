#!/usr/bin/env python3
"""Verify that tracked paper artifacts exist and match their generated manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "paper" / "ARTIFACT_MANIFEST.csv"
CLAIMS = ROOT / "results" / "paper" / "CLAIM_TO_ARTIFACT.csv"
REQUIRED_TABLES = {
    "table_dataset_stats.tex",
    "table_hyperparameters.tex",
    "table_main_results.tex",
    "table_pgtnet.tex",
    "table_component_ablation.tex",
    "table_prior_behavior.tex",
    "table_load.tex",
    "table_strong_baseline_transfer.tex",
}
REQUIRED_FIGURES = {
    "fig1_framework_spr.pdf",
    "fig2_accuracy_consistency_spr.pdf",
    "fig3_soft_vs_hard_spr.pdf",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not MANIFEST.is_file():
        raise FileNotFoundError("Run scripts/analysis/main.py first")
    manifest = pd.read_csv(MANIFEST)
    required_columns = {"artifact", "sha256", "generator", "source_inputs"}
    if set(manifest.columns) != required_columns:
        raise ValueError(f"Unexpected manifest columns: {list(manifest.columns)}")
    recorded = set(manifest["artifact"])
    expected = {
        *(f"results/paper/tables/{name}" for name in REQUIRED_TABLES),
        *(f"results/paper/figures/{name}" for name in REQUIRED_FIGURES),
    }
    missing = sorted(expected - recorded)
    if missing:
        raise RuntimeError(f"Required publication artifacts absent from manifest: {missing}")
    for row in manifest.itertuples(index=False):
        path = ROOT / row.artifact
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != row.sha256:
            raise RuntimeError(f"SHA-256 mismatch for {row.artifact}: {actual} != {row.sha256}")
    claims = pd.read_csv(CLAIMS)
    if claims.empty or not claims["status"].eq("verified_generated_from_runtime").all():
        raise RuntimeError("Claim-to-artifact mapping contains unverified entries")
    for artifact in claims["paper_artifact"]:
        if not (ROOT / artifact).is_file():
            raise FileNotFoundError(ROOT / artifact)
    print(f"Verified {len(manifest)} publication artifacts from {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
