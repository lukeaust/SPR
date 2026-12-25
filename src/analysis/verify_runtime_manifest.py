#!/usr/bin/env python3
"""Verify runtime hashes and the expected clean-rerun evidence grids."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.models.pgtnet.protocol import PGTNET_DATASETS, PGTNET_EPOCHS, PGTNET_SEEDS

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "artifacts" / "provenance" / "runtime_files.csv"
MAIN_PREFIX = "results/artifacts/runs/r2_submission_evidence_z1_masked_v5_same_protocol/"
STRONG_PREFIXES = (
    "results/artifacts/strong_baseline_confirmatory_wave1/",
    "results/artifacts/strong_baseline_confirmatory_wave2/",
)
PGT_PREFIX = "results/artifacts/pgtnet/runs/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count(paths: list[str], prefix: str, suffix: str) -> int:
    return sum(path.startswith(prefix) and path.endswith(suffix) for path in paths)


def main() -> int:
    manifest = pd.read_csv(MANIFEST)
    if list(manifest.columns) != ["path", "size_bytes", "sha256"]:
        raise ValueError(f"Unexpected runtime manifest columns: {list(manifest.columns)}")
    if manifest["path"].duplicated().any():
        raise ValueError("Duplicate runtime manifest paths")
    paths = manifest["path"].astype(str).tolist()
    for row in manifest.itertuples(index=False):
        path = ROOT / row.path
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(row.size_bytes):
            raise RuntimeError(f"Size mismatch for {row.path}")
        if sha256(path) != row.sha256:
            raise RuntimeError(f"SHA-256 mismatch for {row.path}")

    expected_counts = {
        "main summaries": (count(paths, MAIN_PREFIX, "/result/summary.csv"), 100),
        "main predictions": (count(paths, MAIN_PREFIX, ".csv") - count(paths, MAIN_PREFIX, "/result/summary.csv"), 100),
        "main checkpoints": (count(paths, MAIN_PREFIX, ".pth"), 100),
        "strong summaries": (sum(count(paths, prefix, "/result/summary.csv") for prefix in STRONG_PREFIXES), 30),
        "strong predictions": (sum(count(paths, prefix, ".csv") for prefix in STRONG_PREFIXES) - sum(count(paths, prefix, "/result/summary.csv") for prefix in STRONG_PREFIXES), 30),
        "strong checkpoints": (sum(count(paths, prefix, ".pth") for prefix in STRONG_PREFIXES), 30),
    }
    mismatches = {
        name: {"observed": observed, "expected": expected}
        for name, (observed, expected) in expected_counts.items()
        if observed != expected
    }
    if mismatches:
        raise RuntimeError(f"Incomplete runtime grids: {json.dumps(mismatches, sort_keys=True)}")

    pgt_ledgers = []
    for path_string in paths:
        if not path_string.startswith(PGT_PREFIX) or not path_string.endswith("/stats.json"):
            continue
        parts = Path(path_string).parts
        if (
            len(parts) >= 4
            and parts[-3] in {str(seed) for seed in PGTNET_SEEDS}
            and parts[-2] in {"val", "test"}
        ):
            pgt_ledgers.append(path_string)
    expected_pgt_ledgers = len(PGTNET_DATASETS) * len(PGTNET_SEEDS) * 2
    if len(pgt_ledgers) != expected_pgt_ledgers:
        raise RuntimeError(
            f"Expected {expected_pgt_ledgers} PGTNet validation/test ledgers, "
            f"found {len(pgt_ledgers)}"
        )
    for path_string in pgt_ledgers:
        rows = [line for line in (ROOT / path_string).read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != PGTNET_EPOCHS:
            raise RuntimeError(
                f"Incomplete {PGTNET_EPOCHS}-epoch PGTNet ledger: {path_string}"
            )

    required = {
        "results/artifacts/environment/code_commit.txt",
        "results/artifacts/environment/completed_utc.txt",
        "results/artifacts/environment/pgtnet/training_code_commit.txt",
        "results/artifacts/environment/pgtnet/training_protocol.json",
        "results/artifacts/environment/pgtnet/completed_utc.txt",
        "results/artifacts/environment/reproduction_inputs_completed_utc.txt",
        "results/artifacts/analysis/pgtnet_manifest.json",
        *(
            "results/artifacts/pgtnet/datasets/"
            f"{spec.graph_class}/{spec.metadata_name}"
            for spec in PGTNET_DATASETS
        ),
        *(f"data/raw/logs/{spec.xes_name}" for spec in PGTNET_DATASETS),
        *(f"data/processed/{spec.processed_name}.pkl" for spec in PGTNET_DATASETS),
    }
    missing = sorted(required - set(paths))
    if missing:
        raise RuntimeError(f"Missing required provenance files: {missing}")
    pgt_manifest = json.loads((ROOT / "results/artifacts/analysis/pgtnet_manifest.json").read_text(encoding="utf-8"))
    available_hashes = set(manifest["sha256"].astype(str))
    missing_input_hashes = sorted(set(pgt_manifest["source_sha256"].values()) - available_hashes)
    if missing_input_hashes:
        raise RuntimeError(
            "PGTNet training input hashes are absent from runtime evidence: "
            f"{missing_input_hashes}"
        )
    print(f"Verified {len(paths)} runtime files and all expected experiment grids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
