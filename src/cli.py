"""Command-line interface exposed by the repository-level ``main.py``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .analysis.main import run_analysis
from .data.workflow import prepare_all
from .experiments.smoke import main as smoke_main
from .paths import ROOT, ensure_result_directories
from .workflow import _assert_clean_runtime, reproduce_all, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce SPR experiments and regenerate the paper artifacts."
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=("all", "prepare", "experiment", "analyze", "smoke"),
        help="Workflow stage; the default is the complete clean reproduction.",
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3",
        help="Comma-separated GPU ids used for sharded SPR experiments.",
    )
    parser.add_argument("--pgtnet-gpu", default="0", help="GPU id used for PGTNet.")
    parser.add_argument("--resume", action="store_true", help="Resume complete jobs without overwriting them.")
    parser.add_argument(
        "--reuse-downloads",
        action="store_true",
        help="Offline mode: require and reuse checksum-verified public downloads without network access.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print experiment jobs without training.")
    parser.add_argument(
        "--log-file",
        type=Path,
        help=(
            "Write all console output to this file. Relative paths are resolved "
            "from the repository root and parent directories are created automatically."
        ),
    )
    return parser.parse_args()


def _redirect_process_output(path: Path, append: bool = False):
    target = path if path.is_absolute() else ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = target.open("a" if append else "w", encoding="utf-8", buffering=1)
    os.dup2(handle.fileno(), sys.stdout.fileno())
    os.dup2(handle.fileno(), sys.stderr.fileno())
    return handle


def main() -> int:
    args = parse_args()
    # Every public workflow stage starts from the same result-directory layout.
    # This also supports a fresh clone where ``results/`` does not exist yet.
    ensure_result_directories()
    gpu_ids = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU id")
    clean_checked = False
    log_handle = None
    if args.log_file is not None:
        if args.stage == "all":
            _assert_clean_runtime(args.resume)
            clean_checked = True
        log_handle = _redirect_process_output(args.log_file, append=args.resume)
    if args.stage == "all":
        try:
            reproduce_all(
                gpu_ids=gpu_ids,
                pgtnet_gpu=args.pgtnet_gpu,
                resume=args.resume,
                reuse_downloads=args.reuse_downloads,
                dry_run=args.dry_run,
                clean_checked=clean_checked,
            )
        finally:
            if log_handle is not None:
                log_handle.close()
        return 0
    try:
        if args.stage == "prepare":
            prepare_all(reuse_downloads=args.reuse_downloads)
        elif args.stage == "experiment":
            run_experiments(gpu_ids, args.pgtnet_gpu, args.resume, args.dry_run)
        elif args.stage == "analyze":
            run_analysis()
        else:
            smoke_main()
    finally:
        if log_handle is not None:
            log_handle.close()
    return 0
