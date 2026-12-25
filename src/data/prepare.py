#!/usr/bin/env python3
"""Build all processed SPR inputs from the canonical public event-log CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.fingerprints import (
    processed_pickle_fingerprint,
    scaler_fingerprint,
    sha256_file,
    verify_manifest,
)
from src.data.preprocessing import COLUMN_NAMES, preprocess_event_log

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("bpic2012", "helpdesk", "bpic2017", "sepsis_cases")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    for dataset in DATASETS:
        source = raw_dir / f"{dataset}.xes.csv"
        if not source.is_file():
            raise FileNotFoundError(f"Run python main.py prepare first: {source}")
        preprocess_event_log(source, output_dir, COLUMN_NAMES)
    byte_hashes = []
    semantic_hashes: dict[str, str] = {}
    for path in sorted(output_dir.glob("*.pkl")):
        byte_hashes.append(f"{sha256_file(path)}  {path.name}")
        if path.name.endswith("_scaler.pkl"):
            semantic_hashes[path.name] = scaler_fingerprint(path)
        else:
            semantic_hashes[path.name] = processed_pickle_fingerprint(path)
    generated = output_dir / "SHA256SUMS.generated"
    generated.write_text("\n".join(byte_hashes) + "\n", encoding="utf-8")
    verify_manifest(semantic_hashes, ROOT / "data" / "processed" / "SHA256SUMS")
    print(f"Verified processed semantic contract; wrote runtime byte hashes to {generated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
