"""Contracts and launcher utilities for strong-baseline SPR tuning."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "experiment" / "strong_baseline_fair_tuning_v1.yaml"
SUPPORTED_METHODS = {"process_transformer", "data_aware_bilstm"}


def multiplier_label(value: float) -> str:
    return f"{value:g}".replace(".", "p")


@dataclass(frozen=True)
class TuningJob:
    method: str
    dataset: str
    seed: int
    mono_multiplier: float
    bound_multiplier: float
    is_base: bool
    shard_key: int

    @property
    def configuration(self) -> str:
        if self.is_base:
            return "base"
        return (
            f"mono_x{multiplier_label(self.mono_multiplier)}"
            f"_bound_x{multiplier_label(self.bound_multiplier)}"
        )

    @property
    def tag(self) -> str:
        return f"{self.dataset}_{self.method}_{self.configuration}_seed{self.seed}"


def load_protocol(path: Path = DEFAULT_CONFIG) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    common = protocol["protocol"]
    if common["id"] != "strong_baseline_fair_tuning_v1":
        raise ValueError(f"Unexpected protocol id in {path}")
    if set(common["selected_methods"]) != SUPPORTED_METHODS:
        raise ValueError("The two preselected differentiable baselines changed")
    if protocol["tuning"]["evaluation"] != "validation_only":
        raise ValueError("Tuning must be validation-only")
    if protocol["tuning"]["test_set_used_for_selection"]:
        raise ValueError("Test-set selection is forbidden")
    mono = protocol["tuning"]["lambda_mono_multipliers"]
    bound = protocol["tuning"]["lambda_bound_multipliers"]
    if mono != [0.25, 1.0, 4.0] or bound != [0.25, 1.0, 4.0]:
        raise ValueError("The locked Phase A multiplier grid changed")
    return protocol


def build_phase_a_jobs(protocol: dict) -> list[TuningJob]:
    common = protocol["protocol"]
    seed = int(common["tuning_seed"])
    mono_grid = protocol["tuning"]["lambda_mono_multipliers"]
    bound_grid = protocol["tuning"]["lambda_bound_multipliers"]
    jobs: list[TuningJob] = []
    for method in common["selected_methods"]:
        for dataset in common["datasets"]:
            jobs.append(
                TuningJob(method, dataset, seed, 0.0, 0.0, True, len(jobs))
            )
            for mono_multiplier in mono_grid:
                for bound_multiplier in bound_grid:
                    jobs.append(
                        TuningJob(
                            method,
                            dataset,
                            seed,
                            float(mono_multiplier),
                            float(bound_multiplier),
                            False,
                            len(jobs),
                        )
                    )
    return jobs


def job_weights(protocol: dict, job: TuningJob) -> tuple[float, float]:
    if job.is_base:
        return 0.0, 0.0
    source = protocol["source_constraint_weights"][job.dataset]
    return (
        float(source["lambda_mono"]) * job.mono_multiplier,
        float(source["lambda_bound"]) * job.bound_multiplier,
    )


def command_for_job(
    protocol: dict,
    job: TuningJob,
    config_path: Path,
    artifact_root: Path,
) -> list[str]:
    common = protocol["protocol"]
    lambda_mono, lambda_bound = job_weights(protocol, job)
    run_dir = artifact_root / "runs" / common["id"] / job.tag
    return [
        sys.executable,
        "-m",
        "src.training.strong_baseline",
        "--config",
        str(config_path.relative_to(REPO_ROOT).as_posix()),
        "--method",
        job.method,
        "--dataset",
        job.dataset,
        "--seed",
        str(job.seed),
        "--lambda-mono",
        str(lambda_mono),
        "--lambda-bound",
        str(lambda_bound),
        "--mono-multiplier",
        str(job.mono_multiplier),
        "--bound-multiplier",
        str(job.bound_multiplier),
        "--configuration",
        job.configuration,
        "--run-dir",
        str(run_dir),
        "--evaluation-mode",
        "validation_only",
    ]


def job_complete(artifact_root: Path, protocol_id: str, job: TuningJob) -> bool:
    result_dir = artifact_root / "runs" / protocol_id / job.tag / "result"
    required = [
        result_dir / "summary.csv",
        result_dir / f"validation_predictions_{job.tag}.csv",
    ]
    forbidden = result_dir / f"predictions_{job.tag}.csv"
    return all(path.is_file() and path.stat().st_size > 0 for path in required) and not forbidden.exists()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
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
    config_path = args.config.resolve()
    protocol = load_protocol(config_path)
    artifact_root = (
        args.artifact_root.resolve()
        if args.artifact_root
        else (REPO_ROOT / protocol["protocol"]["artifact_root"]).resolve()
    )
    jobs = [
        job
        for job in build_phase_a_jobs(protocol)
        if job.shard_key % args.num_shards == args.shard_index
    ]
    print(
        json.dumps(
            {
                "protocol": protocol["protocol"]["id"],
                "phase": "A",
                "evaluation": "validation_only",
                "jobs": len(jobs),
                "shard": args.shard_index,
                "num_shards": args.num_shards,
            }
        ),
        flush=True,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for job in jobs:
        if args.resume and job_complete(artifact_root, protocol["protocol"]["id"], job):
            print(f"SKIP complete {job.tag}", flush=True)
            continue
        command = command_for_job(protocol, job, config_path, artifact_root)
        print(json.dumps({"tag": job.tag, "job": asdict(job), "command": command}), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
