#!/usr/bin/env python3
"""Select a stratified top-k candidate JSONL subset."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise SystemExit(f"{path}:{line_no}: expected JSON object")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def field(record: dict[str, Any], key: str) -> str:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    if key == "task_id":
        return str(record.get("task_id") or record.get("source_task_id") or metadata.get("task_id") or metadata.get("source_task_id") or "").strip()
    return str(record.get(key) or metadata.get(key) or "").strip()


def parse_prefer(values: list[str]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"invalid --prefer value, expected stratum=N: {value}")
        stratum, count = value.split("=", 1)
        stratum = stratum.strip()
        if not stratum:
            raise SystemExit(f"invalid --prefer stratum: {value}")
        try:
            parsed[stratum] = int(count)
        except ValueError as exc:
            raise SystemExit(f"invalid --prefer count: {value}") from exc
        if parsed[stratum] < 0:
            raise SystemExit(f"invalid negative --prefer count: {value}")
    return parsed


def parse_fallback_order(value: str, prefer: dict[str, int]) -> list[str]:
    order = [item.strip() for item in str(value or "").split(",") if item.strip()]
    for stratum in prefer:
        if stratum not in order:
            order.append(stratum)
    return order


def stable_record_key(record: dict[str, Any], original_index: int) -> tuple[str, str, str, int]:
    return (
        field(record, "task_id"),
        field(record, "episode_id"),
        field(record, "source_session_id"),
        original_index,
    )


def select_topk(
    records: list[dict[str, Any]],
    *,
    total: int,
    prefer: dict[str, int],
    fallback_order: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    indexed = list(enumerate(records))
    buckets: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for original_index, record in indexed:
        buckets[field(record, "stratum")].append((original_index, record))
    for stratum, bucket in buckets.items():
        bucket.sort(key=lambda item: stable_record_key(item[1], item[0]))

    selected: list[tuple[int, dict[str, Any]]] = []
    selected_ids: set[int] = set()

    for stratum, desired in prefer.items():
        for original_index, record in buckets.get(stratum, [])[:desired]:
            selected.append((original_index, record))
            selected_ids.add(original_index)

    while len(selected) < total:
        made_progress = False
        for stratum in fallback_order:
            for original_index, record in buckets.get(stratum, []):
                if original_index in selected_ids:
                    continue
                selected.append((original_index, record))
                selected_ids.add(original_index)
                made_progress = True
                break
            if len(selected) >= total:
                break
        if not made_progress:
            break

    selected = selected[:total]
    selected_records = [record for _, record in selected]
    selected_stratum_counts = dict(sorted(Counter(field(record, "stratum") for record in selected_records).items()))
    input_stratum_counts = dict(sorted(Counter(field(record, "stratum") for record in records).items()))
    report = {
        "input_count": len(records),
        "kept_count": len(selected_records),
        "total_requested": total,
        "prefer": prefer,
        "fallback_order": fallback_order,
        "input_stratum_counts": input_stratum_counts,
        "selected_stratum_counts": selected_stratum_counts,
        "selected_task_ids": [field(record, "task_id") for record in selected_records],
        "selected_episode_ids": [field(record, "episode_id") for record in selected_records],
        "selected_source_session_ids": [field(record, "source_session_id") for record in selected_records],
        "enough_candidates": len(selected_records) == total,
    }
    return selected_records, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--prefer", action="append", default=[])
    parser.add_argument("--fallback-order", default="")
    parser.add_argument("--dry-run", action="store_true", help="Print report without writing output or report files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.total < 1:
        raise SystemExit("--total must be >= 1")
    prefer = parse_prefer(args.prefer)
    fallback_order = parse_fallback_order(args.fallback_order, prefer)
    records = read_jsonl(args.candidate_input)
    selected, report = select_topk(records, total=args.total, prefer=prefer, fallback_order=fallback_order)
    report["candidate_input"] = str(args.candidate_input)
    if args.output:
        report["output"] = str(args.output)
    if args.report:
        report["report"] = str(args.report)

    if not args.dry_run:
        if args.output is None:
            raise SystemExit("--output is required unless --dry-run is set")
        write_jsonl(args.output, selected)
        if args.report:
            if args.report.exists():
                raise SystemExit(f"refusing to overwrite existing report: {args.report}")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
