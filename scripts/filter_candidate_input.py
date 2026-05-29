#!/usr/bin/env python3
"""Filter candidate JSONL records by episode/source ids from existing gold."""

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
    if key == "task_id":
        return str(record.get("task_id") or metadata.get("task_id") or metadata.get("source_task_id") or "").strip()
    return str(record.get(key) or metadata.get(key) or "").strip()


def _keys_from_record(record: dict[str, Any], keys: list[str]) -> set[tuple[str, str]]:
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
        raise SystemExit(f"unsupported --exclude-by key(s): {', '.join(invalid)}")
    return keys


def build_exclusion_keys(gold_paths: list[Path], keys: list[str]) -> set[tuple[str, str]]:
    excluded: set[tuple[str, str]] = set()
    for path in gold_paths:
        for record in _read_jsonl(path):
            excluded.update(_keys_from_record(record, keys))
    return excluded


def filter_candidates(
    candidates: list[dict[str, Any]],
    excluded: set[tuple[str, str]],
    keys: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for record in candidates:
        record_keys = _keys_from_record(record, keys)
        drop_reasons = sorted(record_keys & excluded)
        duplicate_reasons = sorted(record_keys & seen)
        if drop_reasons or duplicate_reasons:
            dropped.append(
                {
                    "episode_id": _field(record, "episode_id"),
                    "source_session_id": _field(record, "source_session_id"),
                    "drop_reasons": [
                        f"{key}:{value}" for key, value in [*drop_reasons, *duplicate_reasons]
                    ],
                }
            )
            continue
        seen.update(record_keys)
        kept.append(record)
    return kept, dropped


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-input", required=True, type=Path)
    parser.add_argument("--exclude-gold", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclude-by", action="append", default=[])
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    keys = _validate_keys([str(key).strip() for key in args.exclude_by if str(key).strip()])
    candidates = _read_jsonl(args.candidate_input)
    excluded = build_exclusion_keys(args.exclude_gold, keys)
    kept, dropped = filter_candidates(candidates, excluded, keys)
    write_jsonl(args.output, kept)

    report = {
        "candidate_input": str(args.candidate_input),
        "exclude_gold": [str(path) for path in args.exclude_gold],
        "output": str(args.output),
        "exclude_by": keys,
        "input_count": len(candidates),
        "excluded_key_count": len(excluded),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped_preview": dropped[:20],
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
