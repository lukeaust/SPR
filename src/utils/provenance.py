"""Small, side-effect-free helpers for experiment provenance records."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_tree_hash() -> str:
    """Hash the release source/configuration when Git metadata is unavailable."""
    root = Path(__file__).resolve().parents[2]
    candidates = [root / "main.py", root / "requirements.txt"]
    for directory in (root / "src", root / "config"):
        if directory.is_dir():
            candidates.extend(path for path in directory.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in sorted(candidates):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(sha256(path).encode("ascii"))
    return "tree-sha256:" + digest.hexdigest()


def git_commit() -> str:
    override = os.environ.get("SPR_CODE_COMMIT")
    if override:
        return override
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return _source_tree_hash()


def split_hash(
    train_cases: Iterable[object],
    validation_cases: Iterable[object],
    test_cases: Iterable[object],
) -> str:
    payload = {
        "train": sorted(str(value) for value in train_cases),
        "validation": sorted(str(value) for value in validation_cases),
        "test": sorted(str(value) for value in test_cases),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
