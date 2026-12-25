"""Run the aligned PGTNet comparison in the same Python environment as SPR."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone

from src.models.pgtnet.protocol import (
    PGTNET_DATASETS,
    PGTNET_EPOCHS,
    PGTNET_SEEDS,
    UPSTREAM_PGTNET_REFERENCE_COMMIT,
)
from src.paths import ARTIFACTS, CONFIG, LOGS, PGTNET_RUNTIME, PGTNET_SOURCE, ROOT
from src.utils.provenance import git_commit, sha256


def _complete(run_dir) -> bool:
    for split in ("val", "test"):
        ledger = run_dir / split / "stats.json"
        if (
            not ledger.is_file()
            or len(ledger.read_text(encoding="utf-8").splitlines())
            != PGTNET_EPOCHS
        ):
            return False
    return True


def run_pgtnet(gpu_id: str, dry_run: bool = False, resume: bool = False) -> None:
    provenance = ARTIFACTS / "environment" / "pgtnet"
    provenance.mkdir(parents=True, exist_ok=True)
    current_commit = git_commit()
    commit_record = provenance / "training_code_commit.txt"
    if resume and commit_record.is_file():
        recorded_commit = commit_record.read_text(encoding="utf-8").strip()
        if recorded_commit != current_commit:
            raise RuntimeError(
                "Refusing to mix PGTNet runs from different commits: "
                f"{recorded_commit} != {current_commit}"
            )
    provenance.joinpath("training_code_commit.txt").write_text(
        current_commit + "\n", encoding="utf-8"
    )
    provenance.joinpath("started_utc.txt").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )
    PGTNET_RUNTIME.mkdir(parents=True, exist_ok=True)
    (LOGS / "pgtnet").mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(PGTNET_SOURCE), str(ROOT), environment.get("PYTHONPATH", ""))
    )
    protocol_record = {
        "release_code_commit": current_commit,
        "upstream_pgtnet_reference_commit": UPSTREAM_PGTNET_REFERENCE_COMMIT,
        "seeds": list(PGTNET_SEEDS),
        "epochs": PGTNET_EPOCHS,
        "checkpoint_selection": "minimum validation MAE",
        "test_use": "final evaluation at the validation-selected epoch",
        "datasets": [],
    }
    for spec in PGTNET_DATASETS:
        metadata = PGTNET_RUNTIME / "datasets" / spec.graph_class / spec.metadata_name
        config = CONFIG / "pgtnet" / spec.training_config
        processed = ROOT / "data/processed" / f"{spec.processed_name}.pkl"
        xes = ROOT / "data/raw/logs" / spec.xes_name
        protocol_record["datasets"].append(
            {
                **asdict(spec),
                "training_config_sha256": sha256(config),
                "aligned_metadata_sha256": sha256(metadata),
                "processed_input_sha256": sha256(processed),
                "xes_input_sha256": sha256(xes),
            }
        )
    provenance.joinpath("training_protocol.json").write_text(
        json.dumps(protocol_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for seed in PGTNET_SEEDS:
        for spec in PGTNET_DATASETS:
            config_name = spec.training_config
            run_dir = (
                PGTNET_RUNTIME
                / "runs"
                / config_name.removesuffix(".yaml")
                / str(seed)
            )
            if run_dir.exists():
                if resume and _complete(run_dir):
                    print(f"SKIP complete PGTNet run: {run_dir}", flush=True)
                    continue
                if not dry_run:
                    raise FileExistsError(
                        f"Refusing existing incomplete PGTNet run: {run_dir}"
                    )
            command = [
                sys.executable,
                str(PGTNET_SOURCE / "main.py"),
                "--cfg", str(CONFIG / "pgtnet" / config_name),
                "seed", str(seed),
            ]
            print(
                json.dumps(
                    {"pgtnet": config_name, "seed": seed, "command": command}
                ),
                flush=True,
            )
            if dry_run:
                continue
            log = (
                LOGS
                / "pgtnet"
                / f"{config_name.removesuffix('.yaml')}_seed{seed}.log"
            )
            with log.open("w", encoding="utf-8") as handle:
                subprocess.run(
                    command,
                    cwd=PGTNET_RUNTIME,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    if not dry_run:
        provenance.joinpath("completed_utc.txt").write_text(
            datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
        )
