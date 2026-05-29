"""Read-only inspection for collected summarizer gold JSONL files."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from ..pipeline.summarizer import SUMMARIZER_PROMPT_VERSION, TRAJECTORY_SUMMARY_PROMPT_FORMAT

logger = logging.getLogger(__name__)


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _field(record: dict[str, Any], key: str) -> str:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return _clean(record.get(key) or metadata.get(key))


def load_gold_preview(path: str, limit: int) -> tuple[list[dict[str, Any]], int]:
    """Load at most ``limit`` JSONL records; returns records and invalid line count."""
    records: list[dict[str, Any]] = []
    invalid_lines = 0
    max_records = max(0, int(limit))
    if max_records == 0:
        return records, invalid_lines

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines += 1
                continue
            if isinstance(record, dict):
                records.append(record)
            else:
                invalid_lines += 1
            if len(records) >= max_records:
                break
    return records, invalid_lines


def inspect_gold_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Inspect record schema/provenance without mutating records."""
    prompt_formats = Counter(_field(record, "prompt_format") or "(missing)" for record in records)
    teacher_models = Counter(_field(record, "teacher_model") or "(missing)" for record in records)
    prompt_versions = Counter(_field(record, "summarizer_prompt_version") or "(missing)" for record in records)

    required_columns = ["session_id", "trajectory", "gold_summary"]
    required_present = {
        column: sum(1 for record in records if _clean(record.get(column)))
        for column in required_columns
    }
    collected_at_present = sum(1 for record in records if _field(record, "collected_at"))
    metadata_present = sum(1 for record in records if isinstance(record.get("metadata"), dict))
    current_prompt_records = sum(
        1
        for record in records
        if _field(record, "prompt_format") == TRAJECTORY_SUMMARY_PROMPT_FORMAT
        and _field(record, "summarizer_prompt_version") == SUMMARIZER_PROMPT_VERSION
    )
    likely_legacy_records = len(records) - current_prompt_records

    return {
        "inspected_records": len(records),
        "required_columns_present": required_present,
        "metadata_present": metadata_present,
        "collected_at_present": collected_at_present,
        "prompt_format_counts": dict(prompt_formats),
        "teacher_model_counts": dict(teacher_models),
        "summarizer_prompt_version_counts": dict(prompt_versions),
        "current_prompt_records": current_prompt_records,
        "likely_legacy_or_mismatch_records": likely_legacy_records,
        "expected_prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "expected_summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
    }


def inspect_gold_file(path: str, limit: int = 20) -> dict[str, Any]:
    gold_path = Path(path)
    report: dict[str, Any] = {
        "path": str(gold_path),
        "exists": gold_path.exists(),
        "limit": max(0, int(limit)),
    }
    if not gold_path.exists():
        report["error"] = "file_not_found"
        return report

    records, invalid_lines = load_gold_preview(str(gold_path), limit)
    report.update(inspect_gold_records(records))
    report["invalid_lines_in_preview"] = invalid_lines
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only inspection for summarizer gold JSONL")
    parser.add_argument("--gold-data", required=True, help="Path to gold summaries JSONL")
    parser.add_argument("--limit", type=int, default=20, help="Maximum non-empty JSONL records to inspect")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )
    report = inspect_gold_file(args.gold_data, limit=args.limit)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
