"""Cross-platform semantic fingerprints for SPR data artifacts.

Byte hashes remain useful provenance, but CSV line endings and pickle container
bytes are not stable across operating systems.  The functions below hash the
ordered scientific content with an explicit, versioned binary encoding.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import struct
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = ("case:concept:name", "concept:name", "time:timestamp")
FINGERPRINT_VERSION = b"SPR-semantic-fingerprint-v2\x00"
FLOAT_DECIMAL_PLACES = 14


def sha256_file(path: Path) -> str:
    """Return the byte-level SHA-256 of a runtime artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_bytes(digest: Any, value: bytes) -> None:
    digest.update(struct.pack(">Q", len(value)))
    digest.update(value)


def _write_value(digest: Any, value: Any) -> None:
    """Encode one logical value without relying on Python pickle bytes."""
    if value is None or value is pd.NA:
        digest.update(b"N")
    elif isinstance(value, (list, tuple)):
        digest.update(b"L")
        digest.update(struct.pack(">Q", len(value)))
        for item in value:
            _write_value(digest, item)
    elif isinstance(value, (bool, np.bool_)):
        digest.update(b"B\x01" if bool(value) else b"B\x00")
    elif isinstance(value, (int, np.integer)):
        digest.update(b"I")
        _write_bytes(digest, str(int(value)).encode("ascii"))
    elif isinstance(value, (float, np.floating)):
        number = float(value)
        digest.update(b"F")
        if math.isnan(number):
            digest.update(b"NaN\x00\x00\x00\x00\x00")
        else:
            # NumPy delegates trigonometric functions to platform math
            # libraries, which can differ by one binary64 ULP.  Fourteen
            # decimal places are much stricter than the float32 precision
            # consumed by the models while making that harmless variation
            # portable.  NaN and infinity retain explicit IEEE encodings.
            if math.isfinite(number):
                number = round(number, FLOAT_DECIMAL_PLACES)
                if number == 0.0:
                    number = 0.0  # normalize negative zero
            digest.update(struct.pack(">d", number))
    elif isinstance(value, (pd.Timestamp, np.datetime64)):
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        digest.update(b"T")
        digest.update(struct.pack(">q", int(timestamp.value)))
    else:
        digest.update(b"S")
        _write_bytes(digest, str(value).encode("utf-8"))


def _new_digest(kind: str) -> Any:
    digest = hashlib.sha256()
    digest.update(FINGERPRINT_VERSION)
    _write_bytes(digest, kind.encode("ascii"))
    return digest


def canonical_csv_fingerprint(path: Path) -> str:
    """Hash canonical events in file order, independent of CSV line endings."""
    frame = pd.read_csv(
        path,
        usecols=list(CANONICAL_COLUMNS),
        dtype={CANONICAL_COLUMNS[0]: "string", CANONICAL_COLUMNS[1]: "string"},
    )
    timestamps = pd.to_datetime(frame[CANONICAL_COLUMNS[2]], utc=True)
    digest = _new_digest("canonical-event-log")
    digest.update(struct.pack(">Q", len(frame)))
    for case_id, activity, timestamp in zip(
        frame[CANONICAL_COLUMNS[0]], frame[CANONICAL_COLUMNS[1]], timestamps
    ):
        _write_value(digest, case_id)
        _write_value(digest, activity)
        _write_value(digest, timestamp)
    return digest.hexdigest()


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    """Hash DataFrame columns, row order, and logical cell values."""
    digest = _new_digest("processed-dataframe")
    digest.update(struct.pack(">Q", len(frame)))
    digest.update(struct.pack(">Q", len(frame.columns)))
    for column in frame.columns:
        _write_value(digest, str(column))
        for value in frame[column].array:
            _write_value(digest, value)
    return digest.hexdigest()


def processed_pickle_fingerprint(path: Path) -> str:
    frame = pd.read_pickle(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame in {path}")
    return dataframe_fingerprint(frame)


def scaler_fingerprint(path: Path) -> str:
    """Hash fitted StandardScaler state used by the model, not pickle bytes."""
    with path.open("rb") as handle:
        scaler = pickle.load(handle)
    digest = _new_digest("standard-scaler")
    for attribute in ("mean_", "var_", "scale_", "n_features_in_", "n_samples_seen_"):
        if not hasattr(scaler, attribute):
            raise ValueError(f"Scaler in {path} lacks {attribute}")
        _write_value(digest, attribute)
        value = getattr(scaler, attribute)
        values: Iterable[Any] = value if np.ndim(value) else (value,)
        values = list(values)
        digest.update(struct.pack(">Q", len(values)))
        for item in values:
            _write_value(digest, item)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        value, name = line.split(maxsplit=1)
        entries[name.strip()] = value
    return entries


def verify_manifest(observed: dict[str, str], manifest: Path) -> None:
    expected = read_manifest(manifest)
    if observed != expected:
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        changed = sorted(name for name in expected.keys() & observed.keys() if expected[name] != observed[name])
        raise RuntimeError(
            f"Semantic data contract mismatch for {manifest}: "
            f"missing={missing}, extra={extra}, changed={changed}"
        )
