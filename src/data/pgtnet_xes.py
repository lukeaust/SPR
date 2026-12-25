#!/usr/bin/env python3
"""Build the four PGTNet XES inputs from checksum-verified public data."""

from __future__ import annotations

import gzip
import hashlib
import re
import struct
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pm4py

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TIMESTAMP_DATE = re.compile(
    r'(<date\s+key="time:timestamp"\s+value=")([^"]+)("\s*/>)'
)


def semantic_event_fingerprint(frame: pd.DataFrame) -> str:
    """Hash event semantics independent of XES serialization and row grouping."""
    columns = ["case:concept:name", "concept:name", "time:timestamp"]
    canonical = frame[columns].copy()
    canonical["case:concept:name"] = canonical["case:concept:name"].astype(str)
    canonical["concept:name"] = canonical["concept:name"].astype(str)
    canonical["time:timestamp"] = pd.to_datetime(
        canonical["time:timestamp"], utc=True
    )
    canonical = canonical.sort_values(
        ["case:concept:name", "time:timestamp", "concept:name"], kind="stable"
    )
    digest = hashlib.sha256(b"SPR-PGTNet-event-semantics-v1\0")
    digest.update(struct.pack(">Q", len(canonical)))
    for row in canonical.itertuples(index=False, name=None):
        case_id, activity, timestamp = row
        for value in (case_id, activity, str(timestamp.value)):
            encoded = value.encode("utf-8")
            digest.update(struct.pack(">Q", len(encoded)))
            digest.update(encoded)
    return digest.hexdigest()


def write_canonical_xes(source_csv: Path, target_xes: Path) -> None:
    """Write a deterministic event log from the canonical three-column input."""
    frame = pd.read_csv(source_csv)
    frame["case:concept:name"] = frame["case:concept:name"].astype(str)
    frame["time:timestamp"] = pd.to_datetime(frame["time:timestamp"], utc=True)
    frame = frame.sort_values(
        ["case:concept:name", "time:timestamp"], kind="stable"
    ).reset_index(drop=True)
    formatted = pm4py.format_dataframe(
        frame,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )
    pm4py.write_xes(pm4py.convert_to_event_log(formatted), str(target_xes))


def write_timezone_normalized_xes(source_gzip: Path, target_xes: Path) -> None:
    """Preserve BPIC 2012 attributes while normalizing timestamps to UTC.

    PM4Py's Python 3.10 parser may ignore ISO-8601 numeric UTC offsets. Writing
    explicit UTC values prevents shifted temporal features while retaining the
    lifecycle attribute required by the upstream 36-type PGTNet encoding.
    """

    def replace_timestamp(match: re.Match[str]) -> str:
        value = datetime.fromisoformat(match.group(2).replace("Z", "+00:00"))
        normalized = value.astimezone(timezone.utc).isoformat(timespec="milliseconds")
        return f"{match.group(1)}{normalized}{match.group(3)}"

    with gzip.open(source_gzip, "rt", encoding="utf-8", newline="") as source, (
        target_xes.open("w", encoding="utf-8", newline="")
    ) as target:
        for line in source:
            target.write(TIMESTAMP_DATE.sub(replace_timestamp, line))


def main() -> int:
    downloads = RAW / "downloads"
    output = RAW / "logs"
    output.mkdir(parents=True, exist_ok=True)

    bpic2012_gzip = downloads / "BPI_Challenge_2012.xes.gz"
    canonical_inputs = {
        "helpdesk": RAW / "helpdesk.xes.csv",
        "bpic2017": RAW / "bpic2017.xes.csv",
        "sepsis_cases": RAW / "sepsis_cases.xes.csv",
    }
    required = (bpic2012_gzip, *canonical_inputs.values())
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("Run python main.py prepare before preparing PGTNet XES files")

    write_timezone_normalized_xes(
        bpic2012_gzip, output / "BPI_Challenge_2012.xes"
    )

    write_canonical_xes(canonical_inputs["helpdesk"], output / "Helpdesk.xes")
    write_canonical_xes(canonical_inputs["bpic2017"], output / "BPIC2017Offers.xes")
    write_canonical_xes(
        canonical_inputs["sepsis_cases"], output / "sepsis_cases.xes"
    )

    generated = {
        "bpic2012": output / "BPI_Challenge_2012.xes",
        "helpdesk": output / "Helpdesk.xes",
        "bpic2017": output / "BPIC2017Offers.xes",
        "sepsis_cases": output / "sepsis_cases.xes",
    }
    for dataset, xes_path in generated.items():
        source = pd.read_csv(RAW / f"{dataset}.xes.csv")
        observed = pm4py.read_xes(str(xes_path))
        source_fingerprint = semantic_event_fingerprint(source)
        observed_fingerprint = semantic_event_fingerprint(observed)
        if observed_fingerprint != source_fingerprint:
            raise RuntimeError(
                f"PGTNet XES semantic mismatch for {dataset}: "
                f"{observed_fingerprint} != {source_fingerprint}"
            )
        print(f"OK {dataset} semantic fingerprint: {observed_fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
