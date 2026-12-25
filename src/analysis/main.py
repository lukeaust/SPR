"""Run every analysis step and generate the paper-named tables and figures."""

from __future__ import annotations

import os
import subprocess
import sys

from src.paths import ARTIFACTS, ROOT


def _run(module: str, *args: object) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    command = [sys.executable, "-m", module, *(str(value) for value in args)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def run_analysis() -> None:
    analysis = ARTIFACTS / "analysis"
    _run("src.analysis.select_strong_baseline_weights")
    phase_a = ARTIFACTS / "strong_baseline_fair_tuning_v1/analysis/phase_a_runs.csv"
    for wave in ("wave1", "wave2"):
        _run(
            "src.analysis.analyze_strong_baseline_stability",
            "--phase-a-runs", phase_a,
            "--phase-b-root", ARTIFACTS / f"strong_baseline_stability_{wave}",
            "--wave-config", ROOT / f"config/experiment/strong_baseline_stability_{wave}.yaml",
            "--output-dir", analysis / f"strong_baseline_stability_{wave}",
        )
    _run(
        "src.analysis.analyze_strong_baseline_confirmatory",
        "--run-root", ARTIFACTS / "strong_baseline_confirmatory_wave1",
        "--run-root", ARTIFACTS / "strong_baseline_confirmatory_wave2",
        "--config", ROOT / "config/experiment/strong_baseline_confirmatory_wave1.yaml",
        "--config", ROOT / "config/experiment/strong_baseline_confirmatory_wave2.yaml",
        "--output-dir", analysis / "tables",
    )
    for module in (
        "src.analysis.build_results",
        "src.analysis.build_baseline_results",
        "src.analysis.analyze_prior_consistency",
        "src.analysis.analyze_soft_vs_hard",
        "src.analysis.summarize_pgtnet",
        "src.analysis.build_framework_figure",
        "src.analysis.generate_paper_artifacts",
        "src.analysis.build_runtime_manifest",
        "src.analysis.verify_publication_artifacts",
        "src.analysis.verify_runtime_manifest",
    ):
        _run(module)


def main() -> int:
    run_analysis()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
