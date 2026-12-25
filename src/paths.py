"""Repository paths shared by training, preprocessing, and analysis."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ARTIFACTS = RESULTS / "artifacts"
LOGS = RESULTS / "logs"
PAPER = RESULTS / "paper"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"
PGTNET_RUNTIME = ARTIFACTS / "pgtnet"
PGTNET_SOURCE = ROOT / "src" / "models" / "pgtnet" / "vendor"


def ensure_result_directories() -> None:
    for path in (ARTIFACTS, LOGS, FIGURES, TABLES):
        path.mkdir(parents=True, exist_ok=True)
