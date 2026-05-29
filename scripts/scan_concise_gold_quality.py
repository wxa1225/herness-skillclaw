#!/usr/bin/env python3
"""Scan concise grounded gold JSONL and optionally split clean/rejected rows."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


GENERIC_TEMPLATE_PHRASES = (
    "session could have been smoother",
    "terminal tool was used effectively",
    "terminal tool was used efficiently",
    "no further improvements were needed",
    "no room for further improvements",
    "the session could have benefited",
)

SKILL_VALUE_WORDS = (
    "effective",
    "helpful",
    "useful",
    "relevant",
    "guided",
    "provided guidance",
    "provided necessary guidance",
    "crucial",
)

RAW_TRACE_MARKERS = (
    "=== trajectory ===",
    "[step",
    "tool_calls",
    "tool_results",
    "tool_observations",
    "tool_call_id",
    "function_call",
    "<tool_call>",
)

CONNECTORS = {
    "and",
    "or",
    "but",
    "as",
    "because",
    "with",
    "for",
    "to",
    "in",
    "on",
    "by",
    "from",
    "of",
    "while",
    "when",
    "including",
}

FILE_RE = re.compile(r"\b[\w.-]+\.(?:py|json|ya?ml|toml|md|txt|csv|ini|cfg)\b")
COMMAND_RE = re.compile(r"\b(?:python3?|pytest|uv\s+run|make|bash|sh)\s+[^\n.;,`]+")
FUNCTION_RE = re.compile(r"`?([a-zA-Z_][a-zA-Z0-9_]{2,})`?\s*(?:\(|function\b|method\b)")
BACKTICK_IDENTIFIER_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_]{2,})`")
TEST_RE = re.compile(r"\b(?:test_[\w.-]+\.py|pytest|unit tests?|test cases?|tests? passed)\b", re.I)
FUNCTION_CALL_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\s*\(")
SNAKE_IDENTIFIER_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+\b")

REPETITION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "with",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise SystemExit(f"{path}:{line_no}: expected JSON object")
            records.append(value)
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _sentence_count(summary: str) -> int:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", summary.strip()) if p.strip()]
    return len(parts)


def _has_unmatched_quote(text: str) -> bool:
    # Do not count apostrophes in normal English contractions/possessives as
    # structural quotes. Backticks are handled separately.
    return text.count('"') % 2 == 1 or text.count("“") != text.count("”")


def _has_unmatched_parenthesis(text: str) -> bool:
    return text.count("(") != text.count(")") or text.count("[") != text.count("]")


def _evidence_flags(summary: str) -> dict[str, bool]:
    files = FILE_RE.findall(summary)
    commands = COMMAND_RE.findall(summary)
    tests = TEST_RE.findall(summary)
    functions = [
        item
        for item in set(FUNCTION_RE.findall(summary) + BACKTICK_IDENTIFIER_RE.findall(summary))
        if not item.startswith("test_")
    ]
    return {
        "file": bool(files),
        "function": bool(functions),
        "test": bool(tests),
        "command": bool(commands),
    }


def _unsupported_skill_claim(summary: str) -> bool:
    lowered = summary.lower()
    if not any(marker in lowered for marker in ("dogfood", "yuanbao", "skill", "skills")):
        return False
    for match in re.finditer(r"\b(?:dogfood|yuanbao|skill|skills)\b", lowered):
        window = lowered[max(0, match.start() - 90) : match.end() + 120]
        if any(word in window for word in SKILL_VALUE_WORDS):
            return True
    return False


def _normalize_repetition_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def _summary_sentences(summary: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", summary) if s.strip()]


def _repeated_sentence_count(summary: str) -> int:
    sentences = [_normalize_repetition_text(s) for s in _summary_sentences(summary)]
    counts = Counter(sentences)
    return sum(count - 1 for sentence, count in counts.items() if sentence and count > 1)


def _repeated_prefix_count(summary: str) -> int:
    prefixes: list[str] = []
    for sentence in _summary_sentences(summary):
        words = _normalize_repetition_text(sentence).split()
        if len(words) >= 8:
            prefixes.append(" ".join(words[:8]))
    counts = Counter(prefixes)
    return sum(count - 1 for prefix, count in counts.items() if prefix and count > 1)


def _mask_evidence_identifiers(text: str) -> str:
    masked = COMMAND_RE.sub(" ", text)
    masked = FILE_RE.sub(" ", masked)
    masked = FUNCTION_CALL_RE.sub(" ", masked)
    masked = BACKTICK_IDENTIFIER_RE.sub(" ", masked)
    masked = SNAKE_IDENTIFIER_RE.sub(" ", masked)
    return masked


def _high_signal_phrase_repetition(summary: str) -> dict[str, Any]:
    words = _normalize_repetition_text(_mask_evidence_identifiers(summary)).split()
    phrase_counts: Counter[str] = Counter()
    for size in (4, 5, 6):
        for idx in range(0, max(0, len(words) - size + 1)):
            phrase_words = words[idx : idx + size]
            content_words = [
                word
                for word in phrase_words
                if word not in REPETITION_STOPWORDS and len(word) >= 4
            ]
            if len(content_words) < 2:
                continue
            phrase_counts[" ".join(phrase_words)] += 1
    repeated = [(phrase, count) for phrase, count in phrase_counts.items() if count >= 3]
    repeated.sort(key=lambda item: (-item[1], item[0]))
    max_count = repeated[0][1] if repeated else 0
    return {
        "max_high_signal_phrase_count": max_count,
        "examples": [{"phrase": phrase, "count": count} for phrase, count in repeated[:5]],
    }


def _repeated_process_template(summary: str) -> bool:
    lowered = summary.lower()
    template_starts = (
        "the agent first",
        "the agent then",
        "the final outcome was successful",
        "the user aimed",
    )
    return sum(lowered.count(item) for item in template_starts) >= 6


def _excessive_tool_narration(summary: str) -> bool:
    lowered = summary.lower()
    tool_mentions = sum(
        lowered.count(item)
        for item in (
            "terminal tool",
            "write_file tool",
            "patch tool",
            "read_file tool",
            "tool was used",
            "tools were used",
        )
    )
    return tool_mentions >= 3


def _ungrounded_improvement_advice(summary: str) -> bool:
    lowered = summary.lower()
    return any(
        phrase in lowered
        for phrase in (
            "could have been smoother",
            "could have avoided",
            "would have benefited",
            "might have been beneficial",
            "should have",
            "could be improved",
        )
    )


def scan_summary(summary: str) -> dict[str, Any]:
    text = _clean_text(summary)
    lowered = text.lower()
    hard: list[str] = []
    warnings: list[str] = []
    if not text:
        hard.append("empty_summary")
    if any(marker in lowered for marker in RAW_TRACE_MARKERS):
        hard.append("raw_trace_marker")
    if any(phrase in lowered for phrase in GENERIC_TEMPLATE_PHRASES):
        hard.append("generic_template_phrase")
    if _unsupported_skill_claim(text):
        hard.append("unsupported_skill_claim")
    if _ungrounded_improvement_advice(text):
        hard.append("ungrounded_improvement_advice")
    if re.search(r"(^|\n)\s*(?:[-*]|\d+\.)\s+", text) or "```" in text or text.startswith("#"):
        hard.append("markdown_or_code_format")

    evidence = _evidence_flags(text)
    if sum(1 for value in evidence.values() if value) < 2:
        hard.append("missing_concrete_evidence")

    stripped = text.strip()
    if stripped:
        last_token = re.sub(r"[^A-Za-z]+", "", stripped.split()[-1]).lower()
        if stripped[-1] in ",:;":
            hard.append("hanging_punctuation")
        if last_token in CONNECTORS:
            hard.append("ends_with_connector")
        if lowered.endswith((" as they", " such as", " including", " the main lesson learned is")):
            hard.append("incomplete_clause")
        if stripped.count("`") % 2 == 1:
            hard.append("open_backtick")
        if _has_unmatched_quote(stripped):
            hard.append("unmatched_quote")
        if _has_unmatched_parenthesis(stripped):
            hard.append("unmatched_parenthesis")
        if stripped[0].islower():
            warnings.append("lowercase_start")

    repeated_sentences = _repeated_sentence_count(text)
    repeated_prefixes = _repeated_prefix_count(text)
    high_signal_repetition = _high_signal_phrase_repetition(text)
    if repeated_sentences:
        hard.append("repeated_sentence")
    if repeated_prefixes:
        hard.append("repeated_prefix")
    if high_signal_repetition["max_high_signal_phrase_count"] >= 3:
        hard.append("repeated_high_signal_phrase")
    if _repeated_process_template(text):
        hard.append("repeated_process_template")
    if _excessive_tool_narration(text):
        hard.append("excessive_tool_narration")

    sentences = _sentence_count(text)
    if sentences < 4:
        warnings.append("short_summary_under_4_sentences")
    if sentences > 7:
        warnings.append("long_summary_over_7_sentences")

    return {
        "hard_issues": sorted(set(hard)),
        "warnings": sorted(set(warnings)),
        "evidence_flags": evidence,
        "sentence_count": sentences,
        "summary_chars": len(text),
        "repeated_sentence_count": repeated_sentences,
        "repeated_prefix_count": repeated_prefixes,
        "max_high_signal_phrase_count": high_signal_repetition["max_high_signal_phrase_count"],
        "high_signal_phrase_examples": high_signal_repetition["examples"],
    }


def _record_id(record: dict[str, Any]) -> dict[str, str]:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return {
        "session_id": _clean_text(record.get("session_id")),
        "episode_id": _clean_text(record.get("episode_id") or metadata.get("episode_id")),
        "task_id": _clean_text(record.get("task_id") or metadata.get("task_id") or metadata.get("source_task_id")),
        "stratum": _clean_text(record.get("stratum") or metadata.get("stratum")),
    }


def _with_scan(record: dict[str, Any], scan: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    metadata = out.get("metadata") if isinstance(out.get("metadata"), dict) else {}
    metadata = dict(metadata)
    metadata["concise_quality_scan"] = scan
    out["metadata"] = metadata
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-data", required=True)
    parser.add_argument("--output-clean")
    parser.add_argument("--output-rejected")
    parser.add_argument("--report", required=True)
    parser.add_argument("--hard-fail-on-issues", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    input_path = Path(args.gold_data)
    report_path = Path(args.report)
    if not input_path.exists():
        raise SystemExit(f"gold data does not exist: {input_path}")
    for output in (args.output_clean, args.output_rejected, args.report):
        if output and Path(output).exists():
            raise SystemExit(f"output exists, refusing to overwrite: {output}")

    records = _read_jsonl(input_path)
    clean: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    hard_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        scan = scan_summary(record.get("gold_summary") or record.get("summary") or record.get("_summary"))
        hard_counts.update(scan["hard_issues"])
        warning_counts.update(scan["warnings"])
        scanned = _with_scan(record, scan)
        if scan["hard_issues"]:
            rejected.append(scanned)
            if len(examples) < 10:
                examples.append({"idx": idx, **_record_id(record), "hard_issues": scan["hard_issues"]})
        else:
            clean.append(scanned)

    if args.output_clean:
        _write_jsonl(Path(args.output_clean), clean)
    if args.output_rejected:
        _write_jsonl(Path(args.output_rejected), rejected)

    report = {
        "gold_data": str(input_path),
        "input_count": len(records),
        "clean_count": len(clean),
        "rejected_count": len(rejected),
        "hard_issue_count": sum(hard_counts.values()),
        "hard_issue_counts": dict(sorted(hard_counts.items())),
        "warning_counts": dict(sorted(warning_counts.items())),
        "examples": examples,
        "output_clean": args.output_clean or "",
        "output_rejected": args.output_rejected or "",
        "hard_fail_on_issues": bool(args.hard_fail_on_issues),
        "training_run": False,
        "teacher_collect_run": False,
        "grpo_run": False,
        "prompt_version_changed": False,
    }
    _write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.hard_fail_on_issues and rejected:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
