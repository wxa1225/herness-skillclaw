"""Read-only quality scan for summarizer gold JSONL files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from ..pipeline.summarizer import (
    SUMMARY_ACCEPTABLE_MAX_SENTENCES,
    SUMMARY_IDEAL_MAX_SENTENCES,
    SUMMARY_IDEAL_MIN_SENTENCES,
    SUMMARY_MIN_USABLE_SENTENCES,
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
)
from .inspect_gold import load_gold_preview

_FORMAT_PATTERNS = {
    "markdown_bold": re.compile(r"\*\*[^*]+\*\*"),
    "heading": re.compile(r"(?m)^\s{0,3}#{1,6}\s+"),
    "bullet": re.compile(r"(?m)^\s{0,3}[-*]\s+"),
    "numbered_list": re.compile(r"(?m)^\s*\d+\.\s+"),
    "code_fence": re.compile(r"```"),
    "json_like": re.compile(r"^\s*[\[{].*[\]}]\s*$", re.S),
}


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _field(record: dict[str, Any], key: str) -> str:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return _clean(record.get(key) or metadata.get(key))


def count_sentences(text: str) -> int:
    """Count sentences with the same lightweight convention used by reward smoke."""
    parts = re.split(r"[.!?]+(?:\s|$)", _clean(text))
    return len([part for part in parts if part.strip()])


def scan_summary_format(summary: str) -> dict[str, bool]:
    """Return format issue flags for one summary."""
    return {
        name: bool(pattern.search(summary or ""))
        for name, pattern in _FORMAT_PATTERNS.items()
    }


def scan_gold_quality(
    records: list[dict[str, Any]],
    *,
    examples: int = 5,
) -> dict[str, Any]:
    """Scan records without mutating them."""
    sentence_counts: list[int] = []
    format_hit_counts = {name: 0 for name in _FORMAT_PATTERNS}
    issue_examples: list[dict[str, Any]] = []
    empty_summary_count = 0
    empty_trajectory_count = 0
    target_length_count = 0
    ideal_length_count = 0
    acceptable_long_count = 0
    under_informative_count = 0
    too_short_count = 0
    too_long_count = 0
    current_prompt_records = 0

    for idx, record in enumerate(records):
        summary = _clean(record.get("gold_summary") or record.get("summary") or record.get("_summary"))
        trajectory = _clean(record.get("trajectory") or record.get("_trajectory"))
        session_id = _clean(record.get("session_id") or record.get("id") or f"idx_{idx}")

        if not summary:
            empty_summary_count += 1
        if not trajectory:
            empty_trajectory_count += 1

        sentence_count = count_sentences(summary)
        sentence_counts.append(sentence_count)
        if SUMMARY_IDEAL_MIN_SENTENCES <= sentence_count <= SUMMARY_IDEAL_MAX_SENTENCES:
            ideal_length_count += 1
            target_length_count += 1
        elif SUMMARY_IDEAL_MAX_SENTENCES < sentence_count <= SUMMARY_ACCEPTABLE_MAX_SENTENCES:
            acceptable_long_count += 1
            target_length_count += 1
        elif sentence_count < SUMMARY_IDEAL_MIN_SENTENCES:
            too_short_count += 1
            if sentence_count < SUMMARY_MIN_USABLE_SENTENCES:
                under_informative_count += 1
        else:
            too_long_count += 1

        format_hits = scan_summary_format(summary)
        for name, hit in format_hits.items():
            if hit:
                format_hit_counts[name] += 1

        is_current_prompt = (
            _field(record, "prompt_format") == TRAJECTORY_SUMMARY_PROMPT_FORMAT
            and _field(record, "summarizer_prompt_version") == SUMMARIZER_PROMPT_VERSION
        )
        if is_current_prompt:
            current_prompt_records += 1

        issues = [name for name, hit in format_hits.items() if hit]
        if not summary:
            issues.append("empty_summary")
        if not trajectory:
            issues.append("empty_trajectory")
        if sentence_count < SUMMARY_IDEAL_MIN_SENTENCES:
            issues.append("too_short")
        if sentence_count < SUMMARY_MIN_USABLE_SENTENCES:
            issues.append("under_informative")
        if sentence_count > SUMMARY_ACCEPTABLE_MAX_SENTENCES:
            issues.append("too_long")
        if not is_current_prompt:
            issues.append("prompt_version_mismatch")

        if issues and len(issue_examples) < max(0, examples):
            issue_examples.append(
                {
                    "session_id": session_id,
                    "issues": issues,
                    "sentence_count": sentence_count,
                    "prompt_format": _field(record, "prompt_format") or "(missing)",
                    "summarizer_prompt_version": _field(record, "summarizer_prompt_version") or "(missing)",
                    "summary_preview": summary[:240],
                }
            )

    total = len(records)
    records_with_format_issues = sum(
        1
        for record in records
        if any(scan_summary_format(_clean(record.get("gold_summary"))).values())
    )
    return {
        "inspected_records": total,
        "empty_summary_count": empty_summary_count,
        "empty_trajectory_count": empty_trajectory_count,
        "sentence_count_min": min(sentence_counts) if sentence_counts else 0,
        "sentence_count_max": max(sentence_counts) if sentence_counts else 0,
        "sentence_count_avg": round(mean(sentence_counts), 2) if sentence_counts else 0.0,
        "ideal_length_count": ideal_length_count,
        "acceptable_long_count": acceptable_long_count,
        "target_length_count": target_length_count,
        "under_informative_count": under_informative_count,
        "too_short_count": too_short_count,
        "too_long_count": too_long_count,
        "format_hit_counts": format_hit_counts,
        "records_with_format_issues": records_with_format_issues,
        "current_prompt_records": current_prompt_records,
        "likely_legacy_or_mismatch_records": total - current_prompt_records,
        "expected_prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "expected_summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
        "issue_examples": issue_examples,
    }


def scan_gold_file(path: str, *, limit: int = 100, examples: int = 5) -> dict[str, Any]:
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
    report.update(scan_gold_quality(records, examples=examples))
    report["invalid_lines_in_preview"] = invalid_lines
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only quality scan for summarizer gold JSONL")
    parser.add_argument("--gold-data", required=True, help="Path to gold summaries JSONL")
    parser.add_argument("--limit", type=int, default=100, help="Maximum non-empty JSONL records to scan")
    parser.add_argument("--examples", type=int, default=5, help="Maximum issue examples to include")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = scan_gold_file(args.gold_data, limit=args.limit, examples=args.examples)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
