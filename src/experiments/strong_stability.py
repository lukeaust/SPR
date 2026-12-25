"""Launcher for a locked validation-only strong-baseline stability wave."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .strong_tuning import REPO_ROOT, load_protocol

DEFAULT_WAVE_CONFIG = REPO_ROOT / "config" / "experiment" / "strong_baseline_stability_wave1.yaml"
PARENT_CONFIG = REPO_ROOT / "config" / "experiment" / "strong_baseline_fair_tuning_v1.yaml"


@dataclass(frozen=True)
class StabilityJob:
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


def load_wave(path: Path = DEFAULT_WAVE_CONFIG) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        wave = yaml.safe_load(handle)
    protocol = wave["protocol"]
    if protocol["id"] != "strong_baseline_stability_wave1":
        raise ValueError("Unexpected stability protocol")
    if protocol["evaluation"] != "validation_only" or protocol["test_set_used"]:
        raise ValueError("Stability tuning must remain validation-only")
    if protocol["additional_seeds"] != [123, 456]:
        raise ValueError("The locked additional seeds changed")
    if int(wave["expected_new_runs"]) != 12:
        raise ValueError("The locked stability wave size changed")
    return wave


def build_jobs(wave: dict) -> list[StabilityJob]:
    common = wave["protocol"]
    jobs: list[StabilityJob] = []
    for dataset, selected in wave["selected_pairs"].items():
        for seed in common["additional_seeds"]:
            jobs.append(
                StabilityJob(
                    common["method"], dataset, "base", int(seed), 0.0, 0.0, 0.0, 0.0, len(jobs)
                )
            )
            jobs.append(
                StabilityJob(
                    common["method"],
                    dataset,
                    selected["configuration"],
                    int(seed),
                    float(selected["lambda_mono"]),
                    float(selected["lambda_bound"]),
                    float(selected["mono_multiplier"]),
                    float(selected["bound_multiplier"]),
                    len(jobs),
                )
            )
    return jobs


def command_for_job(job: StabilityJob, artifact_root: Path) -> list[str]:
    run_dir = artifact_root / "runs" / "strong_baseline_stability_wave1" / job.tag
    return [
        sys.executable,
        "-m",
        "src.training.strong_baseline",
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
        "--evaluation-mode",
        "validation_only",
        "--phase",
        "B",
    ]


def stability_complete(artifact_root: Path, job: StabilityJob) -> bool:
    result_dir = artifact_root / "runs" / "strong_baseline_stability_wave1" / job.tag / "result"
    required = [result_dir / "summary.csv", result_dir / f"validation_predictions_{job.tag}.csv"]
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave-config", type=Path, default=DEFAULT_WAVE_CONFIG)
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
    wave = load_wave(args.wave_config.resolve())
    artifact_root = (
        args.artifact_root.resolve()
        if args.artifact_root
        else (REPO_ROOT / wave["protocol"]["artifact_root"]).resolve()
    )
    jobs = [job for job in build_jobs(wave) if job.shard_key % args.num_shards == args.shard_index]
    print(
        json.dumps(
            {
                "protocol": wave["protocol"]["id"],
                "phase": "B",
                "evaluation": "validation_only",
                "jobs": len(jobs),
                "shard": args.shard_index,
            }
        ),
        flush=True,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for job in jobs:
        if args.resume and stability_complete(artifact_root, job):
            print(f"SKIP complete {job.tag}", flush=True)
            continue
        command = command_for_job(job, artifact_root)
        print(json.dumps({"tag": job.tag, "job": asdict(job), "command": command}), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
