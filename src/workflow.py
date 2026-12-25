"""Top-level clean reproduction workflow used by ``main.py``."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .analysis.main import run_analysis
from .data.workflow import prepare_all
from .experiments.pgtnet import run_pgtnet
from .paths import ARTIFACTS, FIGURES, LOGS, ROOT, TABLES, ensure_result_directories
from .utils.provenance import git_commit


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    return environment


def _run(module: str, *args: object, log: Path | None = None, gpu: str | None = None) -> None:
    environment = _environment()
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu
    command = [sys.executable, "-m", module, *(str(value) for value in args)]
    print("+", " ".join(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)


def _parallel(module: str, args: list[object], gpu_ids: list[str], label: str) -> None:
    processes: list[tuple[subprocess.Popen[bytes], object, Path]] = []
    for shard, gpu in enumerate(gpu_ids):
        environment = _environment()
        environment["CUDA_VISIBLE_DEVICES"] = gpu
        command = [sys.executable, "-m", module, *(str(value) for value in args), "--shard-index", str(shard), "--num-shards", str(len(gpu_ids))]
        log = LOGS / f"{label}_shard{shard}_gpu{gpu}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("wb")
        print("+", " ".join(command), ">", log, flush=True)
        processes.append((subprocess.Popen(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT), handle, log))
    failures = []
    for process, handle, log in processes:
        return_code = process.wait()
        handle.close()
        if return_code:
            failures.append(f"{log} (exit {return_code})")
    if failures:
        raise RuntimeError("Parallel experiment failure: " + ", ".join(failures))


def _record_environment() -> None:
    target = ARTIFACTS / "environment"
    target.mkdir(parents=True, exist_ok=True)
    current_commit = git_commit()
    commit_path = target / "code_commit.txt"
    if commit_path.is_file():
        recorded_commit = commit_path.read_text(encoding="utf-8").strip()
        if recorded_commit != current_commit:
            raise RuntimeError(
                "Refusing to mix experiment outputs from different commits: "
                f"{recorded_commit} != {current_commit}"
            )
        return
    commit_path.write_text(current_commit + "\n", encoding="utf-8")
    target.joinpath("started_utc.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    target.joinpath("python.txt").write_text(sys.version + "\n", encoding="utf-8")
    with target.joinpath("pip_freeze.txt").open("w", encoding="utf-8") as handle:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
    if shutil_which("nvidia-smi"):
        with target.joinpath("gpus.csv").open("w", encoding="utf-8") as handle:
            subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total", "--format=csv"], stdout=handle, check=True)


def shutil_which(command: str) -> str | None:
    from shutil import which

    return which(command)


def _assert_clean_runtime(resume: bool) -> None:
    if resume:
        return
    if ARTIFACTS.exists() and any(path.name != ".gitkeep" for path in ARTIFACTS.iterdir()):
        raise FileExistsError(f"{ARTIFACTS} is not empty; remove it or pass --resume")
    if LOGS.exists() and any(path.name != ".gitkeep" for path in LOGS.iterdir()):
        raise FileExistsError(f"{LOGS} is not empty; remove it or pass --resume")
    for paper_dir in (FIGURES, TABLES):
        if not paper_dir.exists():
            continue
        generated = [path for path in paper_dir.iterdir() if path.name != ".gitkeep"]
        if generated:
            raise FileExistsError(f"{paper_dir} contains generated files; remove them before a clean run")


def run_experiments(gpu_ids: list[str], pgtnet_gpu: str, resume: bool, dry_run: bool) -> None:
    ensure_result_directories()
    if not dry_run:
        _record_environment()
    common = ["--artifact-root", ARTIFACTS]
    if resume:
        common.append("--resume")
    if dry_run:
        common.append("--dry-run")
    _parallel("src.experiments.matrix", ["--group", "all", *common], gpu_ids, "main_matrix")
    if not dry_run:
        _run("src.experiments.historical_average")
        _run("src.experiments.external_baselines", "--rerun-existing")
    for module, config, label in (
        ("src.experiments.strong_tuning", None, "strong_tuning"),
        ("src.experiments.strong_stability", None, "strong_stability_wave1"),
        ("src.experiments.strong_stability_wave2", None, "strong_stability_wave2"),
        ("src.experiments.strong_confirmatory", "config/experiment/strong_baseline_confirmatory_wave1.yaml", "strong_confirmatory_wave1"),
        ("src.experiments.strong_confirmatory", "config/experiment/strong_baseline_confirmatory_wave2.yaml", "strong_confirmatory_wave2"),
    ):
        args: list[object] = []
        if config:
            args.extend(("--confirmatory-config", config))
        if resume:
            args.append("--resume")
        if dry_run:
            args.append("--dry-run")
        _parallel(module, args, gpu_ids, label)
    run_pgtnet(pgtnet_gpu, dry_run=dry_run, resume=resume)


def reproduce_all(
    gpu_ids: list[str],
    pgtnet_gpu: str,
    resume: bool,
    reuse_downloads: bool,
    dry_run: bool,
    clean_checked: bool = False,
) -> None:
    if not clean_checked:
        _assert_clean_runtime(resume)
    ensure_result_directories()
    if not dry_run:
        prepare_all(reuse_downloads=reuse_downloads)
    run_experiments(gpu_ids, pgtnet_gpu, resume, dry_run)
    if dry_run:
        print("Dry run complete; analysis was skipped because no raw outputs were created.")
        return
    (ARTIFACTS / "environment/completed_utc.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    run_analysis()
    print("Complete reproduction finished; paper artifacts are under results/paper/.")
