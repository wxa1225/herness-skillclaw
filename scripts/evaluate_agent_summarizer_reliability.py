#!/usr/bin/env python3
"""Offline factual-judge and routing replay for the summarizer project.

This script does not call providers or train models. It replays existing
prediction artifacts to answer three resume-relevant questions:

1. Are structurally clean summaries factually grounded?
2. How often can a small-model summary be accepted before fallback?
3. What would a shadow route decision log look like?
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_agent_summarizer_final_eval import (  # noqa: E402
    PAIRED_PREDICTIONS,
    _avg,
    _episode_id,
    _load_gold_index,
    _p95,
    _prompt_token_proxy,
    _quality_flags,
    _rate,
    _read_jsonl,
    _summary_text,
    _token_proxy,
    _write_json,
)


FILE_RE = re.compile(r"\b[\w.-]+\.(?:py|json|ya?ml|toml|md|txt|csv|ini|cfg)\b")
BACKTICK_RE = re.compile(r"`([^`]+)`")
FUNCTION_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\s*\(")
PASS_RE = re.compile(
    r"\b(?:passed|pass|successfully|successful|no errors|without errors|exit status of 0|exit code 0)\b",
    re.I,
)
FAILURE_RE = re.compile(r"\b(?:failed|failure|error|assertion|traceback|invalid|malformed|exception)\b", re.I)
GENERIC_FUNCTION_TOKENS = {
    "append",
    "assert",
    "copy",
    "dict",
    "false",
    "float",
    "int",
    "join",
    "len",
    "list",
    "lower",
    "none",
    "open",
    "print",
    "read_file",
    "return",
    "set",
    "split",
    "str",
    "strip",
    "terminal",
    "true",
    "unittest",
    "valueerror",
    "write_file",
}


def _extract_facts(text: str) -> dict[str, Any]:
    text = str(text or "")
    files = {item.lower() for item in FILE_RE.findall(text)}
    tests = {item for item in files if item.startswith("test_") or "/test_" in item}
    functions: set[str] = set()
    for raw in BACKTICK_RE.findall(text):
        value = raw.strip().split("/")[-1]
        if FILE_RE.fullmatch(value):
            continue
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", value):
            functions.add(value.lower())
    for value in FUNCTION_CALL_RE.findall(text):
        functions.add(value.lower())
    functions = {item for item in functions if item not in GENERIC_FUNCTION_TOKENS}
    return {
        "files": sorted(files),
        "tests": sorted(tests),
        "functions": sorted(functions),
        "mentions_success": bool(PASS_RE.search(text)),
        "mentions_failure": bool(FAILURE_RE.search(text)),
    }


def _recall(summary_items: list[str], reference_items: list[str]) -> float:
    if not reference_items:
        return 1.0
    return len(set(summary_items) & set(reference_items)) / len(set(reference_items))


def judge_factual_consistency(summary: str, gold: dict[str, Any]) -> dict[str, Any]:
    """Heuristic factual judge for concrete evidence in task summaries."""
    summary_facts = _extract_facts(summary)
    gold_summary = str(gold.get("gold_summary") or "")
    reference_facts = _extract_facts(gold_summary)

    file_recall = _recall(summary_facts["files"], reference_facts["files"])
    test_recall = _recall(summary_facts["tests"], reference_facts["tests"])
    function_recall = _recall(summary_facts["functions"], reference_facts["functions"])
    success_ok = not reference_facts["mentions_success"] or bool(summary_facts["mentions_success"])
    failure_ok = not reference_facts["mentions_failure"] or bool(
        summary_facts["mentions_failure"] or summary_facts["mentions_success"]
    )

    missing: list[str] = []
    if file_recall < 0.67:
        missing.append("file_or_artifact")
    if test_recall < 0.67:
        missing.append("test_evidence")
    if function_recall < 0.5:
        missing.append("function_or_key_object")
    if not success_ok:
        missing.append("final_success")
    if not failure_ok:
        missing.append("failure_recovery")

    pass_strict = not missing
    return {
        "pass": pass_strict,
        "missing_dimensions": missing,
        "file_recall": round(file_recall, 6),
        "test_recall": round(test_recall, 6),
        "function_recall": round(function_recall, 6),
        "success_ok": success_ok,
        "failure_ok": failure_ok,
        "summary_facts": summary_facts,
        "reference_facts": reference_facts,
    }


def _summarize_factual(rows: list[dict[str, Any]], gold_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    judgments = [
        judge_factual_consistency(_summary_text(row), gold_index.get(_episode_id(row), {}))
        for row in rows
    ]
    issue_counts: Counter[str] = Counter()
    for item in judgments:
        issue_counts.update(item["missing_dimensions"])
    total = len(rows)
    return {
        "evaluated_count": total,
        "pass_count": sum(1 for item in judgments if item["pass"]),
        "pass_rate": _rate(sum(1 for item in judgments if item["pass"]), total),
        "avg_file_recall": _avg([item["file_recall"] for item in judgments]),
        "avg_test_recall": _avg([item["test_recall"] for item in judgments]),
        "avg_function_recall": _avg([item["function_recall"] for item in judgments]),
        "issue_counts": dict(sorted(issue_counts.items())),
    }


def _route_rows(
    small_rows: list[dict[str, Any]],
    gold_index: dict[str, dict[str, Any]],
    *,
    route_name: str,
    require_factual_pass: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    for row in small_rows:
        episode_id = _episode_id(row)
        gold = gold_index.get(episode_id, {})
        summary = _summary_text(row)
        quality = _quality_flags(row, gold_index)
        factual = judge_factual_consistency(summary, gold)
        reasons: list[str] = []
        if quality["rejected"]:
            reasons.append("quality_gate")
        if require_factual_pass and not factual["pass"]:
            reasons.append("factual_judge")
        accepted = not reasons
        input_tokens = _prompt_token_proxy(row, gold)
        output_tokens = _token_proxy(summary)
        decisions.append(
            {
                "episode_id": episode_id,
                "task_id": row.get("task_id") or gold.get("task_id") or "",
                "stratum": row.get("stratum") or gold.get("stratum") or "",
                "route": route_name,
                "decision": "accept_small" if accepted else "fallback_to_strong",
                "fallback_reasons": reasons,
                "quality_clean": not quality["rejected"],
                "factual_pass": factual["pass"],
                "factual_missing_dimensions": factual["missing_dimensions"],
                "input_token_proxy": input_tokens,
                "output_token_proxy": output_tokens,
                "latency_ms": float(row.get("latency_ms") or 0.0),
            }
        )

    total = len(decisions)
    accepted = sum(1 for item in decisions if item["decision"] == "accept_small")
    fallback_reasons = Counter(reason for item in decisions for reason in item["fallback_reasons"])
    latencies = [item["latency_ms"] for item in decisions if item["latency_ms"] > 0]
    return decisions, {
        "route": route_name,
        "evaluated_count": total,
        "small_accept_count": accepted,
        "fallback_count": total - accepted,
        "small_accept_rate": _rate(accepted, total),
        "fallback_rate": _rate(total - accepted, total),
        "strong_call_avoidance_rate": _rate(accepted, total),
        "fallback_reason_counts": dict(sorted(fallback_reasons.items())),
        "avg_output_token_proxy": _avg([float(item["output_token_proxy"]) for item in decisions]),
        "avg_latency_ms": _avg(latencies),
        "p95_latency_ms": _p95(latencies),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--report")
    parser.add_argument("--decisions")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    gold_index = _load_gold_index()
    prediction_rows = {
        label: _read_jsonl(path)
        for label, path in PAIRED_PREDICTIONS.items()
        if label in {"base", "sft_v31", "sft_v31_postprocess"}
    }

    factual_metrics = {
        label: _summarize_factual(rows, gold_index)
        for label, rows in prediction_rows.items()
    }
    route_specs = [
        ("small_first_quality_gate", prediction_rows["sft_v31"], False),
        ("small_first_quality_gate_postprocess", prediction_rows["sft_v31_postprocess"], False),
        ("small_first_quality_and_factual_gate", prediction_rows["sft_v31_postprocess"], True),
    ]
    all_decisions: list[dict[str, Any]] = []
    route_metrics: list[dict[str, Any]] = []
    for route_name, rows, require_factual_pass in route_specs:
        decisions, metrics = _route_rows(
            rows,
            gold_index,
            route_name=route_name,
            require_factual_pass=require_factual_pass,
        )
        all_decisions.extend(decisions)
        route_metrics.append(metrics)

    report = {
        "run_id": args.run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "scope": "offline_factual_judge_and_shadow_routing_replay",
        "boundaries": {
            "training_run": False,
            "teacher_collect_run": False,
            "provider_called": False,
            "production_config_changed": False,
        },
        "source_artifacts": {label: str(PAIRED_PREDICTIONS[label].relative_to(ROOT)) for label in prediction_rows},
        "factual_judge": {
            "definition": "Pass requires concrete file/test/function evidence and final outcome to match teacher gold at a heuristic level.",
            "metrics": factual_metrics,
        },
        "routing_replay": {
            "note": "Fallback decisions are simulated from existing artifacts. No strong model was called during this replay.",
            "metrics": route_metrics,
        },
    }

    report_path = Path(args.report) if args.report else ROOT / f"records/agent_summarizer_reliability_eval_{args.run_id}.json"
    decisions_path = (
        Path(args.decisions)
        if args.decisions
        else ROOT / f"records/agent_summarizer_reliability_eval_{args.run_id}.decisions.jsonl"
    )
    _write_json(report_path, report)
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("w", encoding="utf-8") as f:
        for item in all_decisions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(report_path)
    print(decisions_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
