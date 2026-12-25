#!/usr/bin/env python3
"""Hash every runtime file that directly supports a reported paper artifact."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from src.models.pgtnet.protocol import PGTNET_DATASETS

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "artifacts" / "provenance" / "runtime_files.csv"
EVIDENCE_ROOTS = [
    ROOT / "results" / "artifacts" / "runs",
    ROOT / "results" / "artifacts" / "strong_baseline_confirmatory_wave1",
    ROOT / "results" / "artifacts" / "strong_baseline_fair_tuning_v1",
    ROOT / "results" / "artifacts" / "strong_baseline_stability_wave1",
    ROOT / "results" / "artifacts" / "strong_baseline_stability_wave2",
    ROOT / "results" / "artifacts" / "strong_baseline_confirmatory_wave2",
    ROOT / "results" / "artifacts" / "historical_average",
    ROOT / "results" / "artifacts" / "external",
    ROOT / "results" / "logs",
    ROOT / "results" / "artifacts" / "environment",
    ROOT / "results" / "artifacts" / "analysis",
    ROOT / "results" / "artifacts" / "pgtnet" / "runs",
    *(
        ROOT / "results" / "artifacts" / "pgtnet" / "datasets" / spec.graph_class
        for spec in PGTNET_DATASETS
    ),
    ROOT / "data" / "raw",
    ROOT / "data" / "processed",
]
# ``main.py analyze`` is commonly wrapped with ``tee results/logs/analyze.log``.
# That file is still being appended while the final runtime-manifest verifier
# runs, so it cannot be a stable hash input for the manifest it accompanies.
# The individual experiment and analysis logs remain covered by this manifest.
LIVE_WRAPPER_LOGS = {
    "results/logs/analyze.log",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extra-root",
        action="append",
        type=Path,
        default=[],
        help="Additional ignored evidence root inside the repository, for audited imports.",
    )
    args = parser.parse_args()
    extra_roots = []
    for path in args.extra_root:
        resolved = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        try:
            resolved.relative_to(ROOT)
        except ValueError as error:
            raise ValueError(f"Extra evidence root must be inside the repository: {resolved}") from error
        extra_roots.append(resolved)
    evidence_roots = [*EVIDENCE_ROOTS, *extra_roots]
    missing = [str(path.relative_to(ROOT)) for path in evidence_roots if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing runtime evidence roots: {missing}")
    files = sorted(
        {
            path
            for evidence_root in evidence_roots
            for path in evidence_root.rglob("*")
            if path.is_file()
            and path.relative_to(ROOT).as_posix() not in LIVE_WRAPPER_LOGS
        }
    )
    records = [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in files
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUTPUT, index=False)
    print(f"Recorded {len(records)} runtime evidence files in {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
