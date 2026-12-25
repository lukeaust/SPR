"""Launcher for locked strong-baseline confirmatory test runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .strong_stability import PARENT_CONFIG
from .strong_tuning import REPO_ROOT, load_protocol

DEFAULT_CONFIG = REPO_ROOT / "config" / "experiment" / "strong_baseline_confirmatory_wave1.yaml"


@dataclass(frozen=True)
class ConfirmatoryJob:
    method: str
    dataset: str
    configuration: str
    seed: int
    lambda_mono: float
    lambda_bound: float
    mono_multiplier: float
    bound_multiplier: float
    shard_key: int

    @property
    def tag(self) -> str:
        return f"{self.dataset}_{self.method}_{self.configuration}_seed{self.seed}"


def load_confirmatory(path: Path = DEFAULT_CONFIG) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    protocol = config["protocol"]
    if protocol["id"] not in {"strong_baseline_confirmatory_wave1", "strong_baseline_confirmatory_wave2"}:
        raise ValueError("Unexpected confirmatory protocol")
    if protocol["evaluation"] != "test_after_validation_checkpoint_selection":
        raise ValueError("Unexpected confirmatory evaluation mode")
    if not protocol["constraint_weights_locked_before_test"]:
        raise ValueError("Constraint weights must be locked before test")
    if protocol["test_results_used_for_selection"]:
        raise ValueError("Test results cannot be used for selection")
    if protocol["seeds"] != [42, 123, 456, 789, 2024]:
        raise ValueError("Confirmatory seeds changed")
    expected_runs = 2 * len(config["selected_pairs"]) * len(protocol["seeds"])
    if int(config["expected_runs"]) != expected_runs:
        raise ValueError("Confirmatory run count changed")
    return config


def build_jobs(config: dict) -> list[ConfirmatoryJob]:
    common = config["protocol"]
    jobs: list[ConfirmatoryJob] = []
    for dataset, selected in config["selected_pairs"].items():
        for seed in common["seeds"]:
            jobs.append(ConfirmatoryJob(common["method"], dataset, "base", seed, 0.0, 0.0, 0.0, 0.0, len(jobs)))
            jobs.append(
                ConfirmatoryJob(
                    common["method"],
                    dataset,
                    selected["configuration"],
                    seed,
                    float(selected["lambda_mono"]),
                    float(selected["lambda_bound"]),
                    float(selected["mono_multiplier"]),
                    float(selected["bound_multiplier"]),
                    len(jobs),
                )
            )
    return jobs


def command_for_job(job: ConfirmatoryJob, artifact_root: Path, protocol_id: str) -> list[str]:
    run_dir = artifact_root / "runs" / protocol_id / job.tag
    return [
        sys.executable,
        "-m",
        "src.training.strong_confirmatory",
        "--config",
        str(PARENT_CONFIG.relative_to(REPO_ROOT).as_posix()),
        "--method",
        job.method,
        "--dataset",
        job.dataset,
        "--seed",
        str(job.seed),
        "--lambda-mono",
        str(job.lambda_mono),
        "--lambda-bound",
        str(job.lambda_bound),
        "--mono-multiplier",
        str(job.mono_multiplier),
        "--bound-multiplier",
        str(job.bound_multiplier),
        "--configuration",
        job.configuration,
        "--run-dir",
        str(run_dir),
        "--protocol-id",
        protocol_id,
    ]


def complete(artifact_root: Path, job: ConfirmatoryJob, protocol_id: str) -> bool:
    run_dir = artifact_root / "runs" / protocol_id / job.tag
    required = [
        run_dir / "result" / "summary.csv",
        run_dir / "result" / f"predictions_test_{job.tag}.csv",
        run_dir / "checkpoint" / f"{job.tag}_best_model.pth",
    ]
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmatory-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    load_protocol(PARENT_CONFIG)
    config = load_confirmatory(args.confirmatory_config.resolve())
    protocol_id = config["protocol"]["id"]
    artifact_root = (
        args.artifact_root.resolve()
        if args.artifact_root
        else (REPO_ROOT / config["protocol"]["artifact_root"]).resolve()
    )
    jobs = [job for job in build_jobs(config) if job.shard_key % args.num_shards == args.shard_index]
    print(json.dumps({"protocol": config["protocol"]["id"], "phase": "C", "jobs": len(jobs), "shard": args.shard_index}), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for job in jobs:
        if args.resume and complete(artifact_root, job, protocol_id):
            print(f"SKIP complete {job.tag}", flush=True)
            continue
        command = command_for_job(job, artifact_root, protocol_id)
        print(json.dumps({"tag": job.tag, "job": asdict(job), "command": command}), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
