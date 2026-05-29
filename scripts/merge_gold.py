#!/usr/bin/env python3
"""Merge gold JSONL files with deterministic episode/source de-duplication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SUPPORTED_KEYS = {"episode_id", "source_session_id"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise SystemExit(f"{path}:{lineno}: expected JSON object")
            records.append(record)
    return records


def _field(record: dict[str, Any], key: str) -> str:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return str(record.get(key) or metadata.get(key) or "").strip()


def _record_keys(record: dict[str, Any], keys: list[str]) -> set[tuple[str, str]]:
    values: set[tuple[str, str]] = set()
    for key in keys:
        value = _field(record, key)
        if value:
            values.add((key, value))
    return values


def _validate_keys(keys: list[str]) -> list[str]:
    if not keys:
        return ["episode_id", "source_session_id"]
    invalid = sorted(set(keys) - SUPPORTED_KEYS)
    if invalid:
        raise SystemExit(f"unsupported --dedupe-by key(s): {', '.join(invalid)}")
    return keys


def merge_records(
    inputs: list[tuple[str, list[dict[str, Any]]]],
    keys: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    merged: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for source, records in inputs:
        for record in records:
            record_keys = _record_keys(record, keys)
            duplicate_keys = sorted(record_keys & seen)
            if duplicate_keys:
                duplicates.append(
                    {
                        "source": source,
                        "episode_id": _field(record, "episode_id"),
                        "source_session_id": _field(record, "source_session_id"),
                        "duplicate_keys": [f"{key}:{value}" for key, value in duplicate_keys],
                    }
                )
                continue
            seen.update(record_keys)
            merged.append(record)
    return merged, duplicates


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-gold", action="append", default=[], type=Path)
    parser.add_argument("--new-gold", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dedupe-by", action="append", default=[])
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    keys = _validate_keys([str(key).strip() for key in args.dedupe_by if str(key).strip()])
    inputs: list[tuple[str, list[dict[str, Any]]]] = []
    for path in [*args.existing_gold, *args.new_gold]:
        inputs.append((str(path), _read_jsonl(path)))
    merged, duplicates = merge_records(inputs, keys)
    write_jsonl(args.output, merged)

    report = {
        "existing_gold": [str(path) for path in args.existing_gold],
        "new_gold": [str(path) for path in args.new_gold],
        "output": str(args.output),
        "dedupe_by": keys,
        "input_count": sum(len(records) for _, records in inputs),
        "merged_count": len(merged),
        "duplicate_count": len(duplicates),
        "duplicates_preview": duplicates[:20],
    }
    if args.report:
        if args.report.exists():
            raise SystemExit(f"refusing to overwrite existing report: {args.report}")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
