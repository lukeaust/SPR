"""Complete public-data preparation, including aligned PGTNet graph inputs."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone

from src.models.pgtnet.protocol import PGTNET_DATASETS
from src.paths import ARTIFACTS, CONFIG, DATA, PGTNET_RUNTIME, PGTNET_SOURCE, ROOT


def _run(module: str, *args: object) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    command = [sys.executable, "-m", module, *(str(value) for value in args)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def prepare_all(reuse_downloads: bool = False) -> None:
    download_args = ["--reuse-downloads"] if reuse_downloads else []
    _run("src.data.download", *download_args)
    _run("src.data.prepare")
    _run("src.data.pgtnet_xes")
    converter = PGTNET_SOURCE / "PGTNet/ablation_study/GTconvertor-ablation.py"
    for spec in PGTNET_DATASETS:
        _run(
            "src.data.pgtnet_graphs",
            "--dataset_name", spec.aligned_dataset_name,
            "--processed_pkl", DATA / "processed" / f"{spec.processed_name}.pkl",
            "--raw_xes", DATA / "raw/logs" / spec.xes_name,
            "--pgt_root", PGTNET_SOURCE / "PGTNet",
            "--graphgps_root", PGTNET_RUNTIME,
            "--graph_class_name", spec.graph_class,
            "--conversion_config", CONFIG / "pgtnet" / spec.conversion_config,
            "--converter_script", converter,
            "--overwrite",
        )
    provenance = ARTIFACTS / "environment"
    provenance.mkdir(parents=True, exist_ok=True)
    provenance.joinpath("reproduction_inputs_completed_utc.txt").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )
