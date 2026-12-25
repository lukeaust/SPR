"""Configuration-driven launcher for the frozen SPR experiment protocol."""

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
DEFAULT_CONFIG = REPO_ROOT / "config" / "experiment" / "main.yaml"


@dataclass(frozen=True)
class Job:
    dataset: str
    configuration: str
    seed: int
    group: str
    shard_key: int

    @property
    def tag(self) -> str:
        return f"{self.dataset}_gru_{self.configuration}_seed{self.seed}"


def load_protocol(path: Path = DEFAULT_CONFIG) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    if protocol["method"]["name"] != "SPR":
        raise ValueError(f"Unexpected method in {path}")
    return protocol


def build_jobs(protocol: dict, group: str = "all") -> list[Job]:
    jobs: list[Job] = []
    seeds = protocol["protocol"]["seeds"]
    if group in {"core", "all"}:
        for dataset in protocol["datasets"]:
            for configuration in protocol["core_configurations"]:
                for seed in seeds:
                    jobs.append(Job(dataset, configuration, int(seed), "core", len(jobs)))
    if group in {"load", "all"}:
        for dataset in protocol["load_candidate"]["datasets"]:
            for configuration in ("load", "full_with_load"):
                for seed in seeds:
                    jobs.append(Job(dataset, configuration, int(seed), "load", len(jobs)))
    return jobs


def prior_flags(protocol: dict, job: Job) -> tuple[bool, bool, bool]:
    if job.group == "core":
        setting = protocol["core_configurations"][job.configuration]
        return bool(setting["use_mono"]), bool(setting["use_bound"]), False
    if job.configuration == "load":
        return False, False, True
    if job.configuration == "full_with_load":
        return True, True, True
    raise ValueError(f"Unsupported configuration: {job.configuration}")


def command_for_job(
    protocol: dict,
    job: Job,
    config_path: Path,
    artifact_root: Path,
) -> list[str]:
    settings = protocol["datasets"][job.dataset]
    common = protocol["protocol"]
    use_mono, use_bound, use_load = prior_flags(protocol, job)
    run_dir = artifact_root / "runs" / common["id"] / job.tag
    model_dir = run_dir / "checkpoint"
    result_dir = run_dir / "result"
    return [
        sys.executable,
        "-m",
        "src.training.core",
        "--config_file", str(config_path.relative_to(REPO_ROOT).as_posix()),
        "--data_dir", str(common["data_dir"]),
        "--dataset_name", job.dataset,
        "--output_dir", str(model_dir),
        "--results_dir", str(result_dir),
        "--tag", job.tag,
        "--model_type", str(common["model_type"]),
        "--epochs", str(common["epochs"]),
        "--patience", str(common["patience"]),
        "--train_ratio", "1.0",
        "--seed", str(job.seed),
        "--lr", str(settings["learning_rate"]),
        "--batch_size", str(common["batch_size"]),
        "--embedding_dim", str(common["embedding_dim"]),
        "--hidden_dim", str(settings["hidden_dim"]),
        "--dropout", str(settings["dropout"]),
        "--n_layers", str(common["n_layers"]),
        "--lambda_mono", str(settings["lambda_mono"] if use_mono else 0.0),
        "--lambda_bound", str(settings["lambda_bound"] if use_bound else 0.0),
        "--lambda_load", str(protocol["load_candidate"]["lambda_load"] if use_load else 0.0),
        "--mono_p", str(common["mono_p"]),
        "--bound_z", str(common["bound_z"]),
        "--bound_p", str(common["bound_p"]),
        "--load_p", str(protocol["load_candidate"]["p"]),
        "--warmup_epochs", str(common["warmup_epochs"]),
        "--max_grad_norm", str(common["max_grad_norm"]),
        "--overwrite",
    ]


def job_complete(artifact_root: Path, protocol_id: str, job: Job) -> bool:
    path = artifact_root / "runs" / protocol_id / job.tag / "result" / "summary.csv"
    return path.is_file() and path.stat().st_size > 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--group", choices=("core", "load", "all"), default="all")
    parser.add_argument("--artifact-root", type=Path, default=Path("results/artifacts"))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    protocol = load_protocol(config_path)
    artifact_root = args.artifact_root.resolve()
    jobs = [
        job for job in build_jobs(protocol, args.group)
        if job.shard_key % args.num_shards == args.shard_index
    ]
    print(json.dumps({"jobs": len(jobs), "shard": args.shard_index, "group": args.group}))
    env = os.environ.copy()
    package_root = str(REPO_ROOT)
    env["PYTHONPATH"] = package_root + os.pathsep + env.get("PYTHONPATH", "")
    for job in jobs:
        if args.resume and job_complete(artifact_root, protocol["protocol"]["id"], job):
            print(f"SKIP complete {job.tag}")
            continue
        command = command_for_job(protocol, job, config_path, artifact_root)
        print(json.dumps({"tag": job.tag, "job": asdict(job), "command": command}))
        if not args.dry_run:
            subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
