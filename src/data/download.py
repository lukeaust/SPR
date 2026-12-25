#!/usr/bin/env python3
"""Download the four public event logs and create canonical CSV inputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from lxml import etree

from src.data.fingerprints import (
    canonical_csv_fingerprint,
    sha256_file,
    verify_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "raw" / "SOURCES.yaml"
DEFAULT_CANONICAL_HASHES = ROOT / "data" / "raw" / "SHA256SUMS"


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "SPR-reproduction/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
    partial.replace(target)


def validate_source(path: Path, source: dict) -> None:
    if path.stat().st_size != int(source["size_bytes"]):
        raise ValueError(f"Unexpected size for {path}: {path.stat().st_size}")
    import hashlib

    observed = hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - source contract
    if observed != source["md5"]:
        raise ValueError(f"MD5 mismatch for {path}: {observed}")


def obtain_source(path: Path, source: dict, offline: bool = False) -> None:
    """Reuse a valid local source, otherwise download it unless offline."""
    if path.is_file():
        try:
            validate_source(path, source)
        except ValueError as error:
            if offline:
                raise ValueError(
                    f"Offline source validation failed for {path}; refusing network access"
                ) from error
            print(f"Existing source failed validation; downloading again: {path}")
        else:
            print(f"Using verified local source: {path}")
            return
    elif offline:
        raise FileNotFoundError(
            f"Offline source is missing: {path}. Supply the verified file or run with network access."
        )

    download(source["download_url"], path)
    validate_source(path, source)


def canonical_columns(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["case:concept:name", "concept:name", "time:timestamp"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing event-log columns: {missing}")
    canonical = frame[required].copy()
    canonical["case:concept:name"] = canonical["case:concept:name"].astype(str)
    canonical["concept:name"] = canonical["concept:name"].astype(str)
    canonical["time:timestamp"] = pd.to_datetime(canonical["time:timestamp"], utc=True)
    return canonical


def validate_canonical(path: Path, source: dict) -> None:
    frame = pd.read_csv(path, usecols=["case:concept:name", "concept:name", "time:timestamp"])
    observed = {
        "expected_events": len(frame),
        "expected_cases": frame["case:concept:name"].astype(str).nunique(),
        "expected_activities": frame["concept:name"].astype(str).nunique(),
    }
    for field, value in observed.items():
        if value != int(source[field]):
            raise ValueError(f"Canonical contract mismatch for {path}: {field}={value}")


def xes_attribute(element, key: str) -> str | None:
    for child in element:
        if child.tag.rsplit("}", 1)[-1] in {"string", "date", "int", "float", "boolean"}:
            if child.get("key") == key:
                return child.get("value")
    return None


def convert_xes(source: Path, target: Path, transform: str) -> None:
    xes_path = source.with_suffix("")
    with gzip.open(source, "rb") as compressed, xes_path.open("wb") as output:
        shutil.copyfileobj(compressed, output)
    row_count = 0
    with target.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["case:concept:name", "concept:name", "time:timestamp"])
        for _, trace in etree.iterparse(str(xes_path), events=("end",), tag="{*}trace"):
            trace_case = xes_attribute(trace, "concept:name")
            for event in trace.findall("{*}event"):
                activity = xes_attribute(event, "concept:name")
                timestamp = xes_attribute(event, "time:timestamp")
                if activity is None or timestamp is None:
                    raise ValueError(f"Event missing activity or timestamp in {source}")
                if transform == "wall_clock_utc":
                    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                    timestamp = parsed.replace(tzinfo=timezone.utc).isoformat(timespec="milliseconds")
                case_id = trace_case
                if transform == "bpic2017_offer_log":
                    if not activity.startswith("O_"):
                        continue
                    case_id = xes_attribute(event, "OfferID") or xes_attribute(event, "EventID")
                if case_id is None:
                    raise ValueError(f"Event missing case identifier in {source}")
                writer.writerow([case_id, activity, timestamp])
                row_count += 1
            trace.clear()
            while trace.getprevious() is not None:
                del trace.getparent()[0]
    print(f"Extracted {row_count} canonical events from {source.name}")


def convert_helpdesk(source: Path, target: Path) -> None:
    frame = pd.read_csv(source)
    frame = frame.rename(
        columns={
            "Case ID": "case:concept:name",
            "Activity": "concept:name",
            "Complete Timestamp": "time:timestamp",
        }
    )
    frame["case:concept:name"] = frame["case:concept:name"].astype(str).str.replace(" ", "", regex=False)
    canonical_columns(frame).to_csv(target, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--reuse-downloads",
        action="store_true",
        help="Offline mode: require valid local downloads and never access the network.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = yaml.safe_load(args.manifest.resolve().read_text(encoding="utf-8"))
    raw_dir = args.raw_dir.resolve()
    download_dir = raw_dir / "downloads"
    byte_hashes: list[str] = []
    semantic_hashes: dict[str, str] = {}
    for dataset, source in manifest["datasets"].items():
        downloaded = download_dir / source["source_filename"]
        obtain_source(downloaded, source, offline=args.reuse_downloads)
        target = raw_dir / f"{dataset}.xes.csv"
        if source["format"] == "xes_gzip":
            convert_xes(downloaded, target, source.get("transform", "trace_case"))
        elif source["format"] == "helpdesk_csv":
            convert_helpdesk(downloaded, target)
        else:
            raise ValueError(f"Unsupported source format: {source['format']}")
        validate_canonical(target, source)
        byte_hashes.append(f"{sha256_file(target)}  {target.name}")
        semantic_hashes[target.name] = canonical_csv_fingerprint(target)
        print(f"OK {dataset}: {target}")
    generated = raw_dir / "SHA256SUMS.generated"
    generated.write_text("\n".join(byte_hashes) + "\n", encoding="utf-8")
    verify_manifest(semantic_hashes, DEFAULT_CANONICAL_HASHES)
    print(f"Verified semantic input contract; wrote runtime byte hashes to {generated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
