#!/usr/bin/env python3
"""Build the final offline eval archive for the agent summarizer project.

This script is intentionally read-only with respect to model providers: it does
not train, collect teacher labels, call a model, change prompts, or alter config.
It only replays existing prediction/candidate/shadow artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolve_server.pipeline.summary_postprocess import JUNK_MARKER_RE
from evolve_server.training.rewards import compute_grpo_reward_components
from scripts.scan_concise_gold_quality import scan_summary


INCOMPLETE_ISSUES = {
    "open_backtick",
    "ends_with_connector",
    "hanging_punctuation",
    "incomplete_clause",
    "unmatched_quote",
    "unmatched_parenthesis",
}
REPETITION_ISSUES = {
    "repeated_sentence",
    "repeated_prefix",
    "repeated_high_signal_phrase",
    "repeated_process_template",
}

PAIRED_PREDICTIONS = {
    "base": ROOT / "records/sft_summarizer_realpilot174_concise_v3_20260528T152625Z.heldout_predictions.base.jsonl",
    "sft_v3": ROOT / "records/sft_summarizer_realpilot174_concise_v31_20260529T045656Z.heldout_predictions.sft_v3.jsonl",
    "sft_v31": ROOT / "records/sft_summarizer_realpilot174_concise_v31_20260529T045656Z.heldout_predictions.sft_v31.jsonl",
    "sft_v31_postprocess": ROOT
    / "records/sft_summarizer_realpilot174_concise_v31_20260529T045656Z.heldout_predictions.sft_v31.postprocessed.helper.jsonl",
}
GOLD_PATHS = [
    ROOT / "data/episodes.realpilot174_concise.20260528T052641Z.gold.jsonl",
    ROOT / "data/episodes.realpilot174_concise.20260528T052641Z.sft_filtered.v31.eval.jsonl",
    ROOT / "data/episodes.realpilot174_concise.20260528T052641Z.sft_filtered.gold.jsonl",
]
SHADOW_PATH = (
    ROOT
    / "records/shadow_eval_summarizer_episode_segments_grpo_v2_rewardpatch_smallonly_20260528T043228Z.jsonl"
)
REVIEW_PACKET_PATH = ROOT / "records/episodes.realpilot174_concise.20260528T052641Z.sft_filtered.gold_review.jsonl"
CANDIDATE_PATHS = [
    ROOT / "records/realpilot150_concise.20260528T052641Z.combined_candidate_input.new_only.jsonl",
    ROOT / "records/realpilot150_concise_topup_candidates.20260528T052641Z_plus_20260528T114317Z.jsonl",
]
POSTPROCESS_REPORT = (
    ROOT / "records/sft_summarizer_realpilot174_concise_v31_20260529T045656Z.postprocess_replay_helper_report.json"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise SystemExit(f"{path}:{line_no}: expected JSON object")
            rows.append(value)
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _summary_text(row: dict[str, Any]) -> str:
    for key in ("summary", "small_summary", "generated_summary", "prediction", "gold_summary"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _episode_id(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return str(row.get("episode_id") or metadata.get("episode_id") or row.get("session_id") or "").strip()


def _token_proxy(text: str) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def _prompt_token_proxy(row: dict[str, Any], gold: dict[str, Any]) -> int:
    explicit = row.get("prompt_tokens") or row.get("token_estimate")
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool):
        return int(explicit)
    trajectory = str(gold.get("trajectory") or row.get("trajectory") or "")
    return max(_token_proxy(trajectory), int(math.ceil(len(trajectory) / 4.0)))


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(float(ordered[index]), 6)


def _rate(count: int, total: int) -> float:
    return round(count / total, 6) if total else 0.0


def _load_gold_index() -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for path in GOLD_PATHS:
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            episode_id = _episode_id(row)
            if not episode_id:
                continue
            merged = dict(index.get(episode_id) or {})
            merged.update({k: v for k, v in row.items() if v not in (None, "")})
            index[episode_id] = merged
    return index


def _reward(row: dict[str, Any], gold_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if isinstance(row.get("reward"), dict):
        return row["reward"]
    gold = gold_index.get(_episode_id(row), {})
    return compute_grpo_reward_components(
        _summary_text(row),
        str(gold.get("trajectory") or row.get("trajectory") or ""),
        str(gold.get("gold_summary") or row.get("gold_summary") or ""),
        quality_penalty_weight=0.25,
    )


def _quality_flags(row: dict[str, Any], gold_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summary = _summary_text(row)
    scan = scan_summary(summary)
    hard = set(scan.get("hard_issues") or [])
    quality = row.get("quality") if isinstance(row.get("quality"), dict) else {}
    reward = _reward(row, gold_index)
    gold = gold_index.get(_episode_id(row), {})
    input_tokens = _prompt_token_proxy(row, gold)
    output_tokens = _token_proxy(summary)
    evidence = scan.get("evidence_flags") if isinstance(scan.get("evidence_flags"), dict) else {}

    echo_tool_trace = bool(
        hard & {"raw_trace_marker", "excessive_tool_narration"}
        or quality.get("raw_trace_echo")
        or quality.get("tool_trace_echo")
    )
    repetition = bool(
        hard & REPETITION_ISSUES
        or quality.get("repetition_issue")
        or quality.get("repeated_sentence")
        or quality.get("repeated_prefix")
        or quality.get("repeated_high_signal_phrase")
    )
    junk_tail = bool(JUNK_MARKER_RE.search(summary))
    incomplete_ending = bool(hard & INCOMPLETE_ISSUES or quality.get("incomplete_ending"))
    format_issue = bool("markdown_or_code_format" in hard or quality.get("format_issue"))
    unsupported_skill_claim = bool("unsupported_skill_claim" in hard or quality.get("unsupported_skill_claim"))
    missing_concrete_evidence = bool("missing_concrete_evidence" in hard or quality.get("missing_concrete_evidence"))

    rejected = bool(
        hard
        or echo_tool_trace
        or repetition
        or junk_tail
        or incomplete_ending
        or format_issue
        or unsupported_skill_claim
        or missing_concrete_evidence
    )
    return {
        "hard_issues": sorted(hard),
        "warnings": scan.get("warnings") or [],
        "clean": not rejected,
        "rejected": rejected,
        "echo_tool_trace": echo_tool_trace,
        "repetition": repetition,
        "junk_tail": junk_tail,
        "incomplete_ending": incomplete_ending,
        "format_issue": format_issue,
        "unsupported_skill_claim": unsupported_skill_claim,
        "missing_concrete_evidence": missing_concrete_evidence,
        "sentence_count": scan.get("sentence_count", 0),
        "input_token_proxy": input_tokens,
        "summary_tokens": output_tokens,
        "total_token_proxy": input_tokens + output_tokens,
        "compression_ratio": round(output_tokens / input_tokens, 6) if input_tokens else 0.0,
        "latency_ms": float(row.get("latency_ms") or 0.0),
        "evidence_coverage": _rate(sum(1 for value in evidence.values() if value), len(evidence)),
        "reference_score": float(reward.get("reference", 0.0)),
        "reward_proxy": float(reward.get("final_reward", 0.0)),
    }


def _summarize_prediction_rows(label: str, rows: list[dict[str, Any]], gold_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    flags = [_quality_flags(row, gold_index) for row in rows]
    total = len(rows)
    counts = Counter()
    for item in flags:
        for key in (
            "clean",
            "rejected",
            "echo_tool_trace",
            "repetition",
            "junk_tail",
            "incomplete_ending",
            "format_issue",
            "unsupported_skill_claim",
            "missing_concrete_evidence",
        ):
            counts[key] += int(bool(item[key]))
    hard_issue_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    for item in flags:
        hard_issue_counts.update(item["hard_issues"])
        warning_counts.update(item["warnings"])
    factual_proxy_pass_count = sum(
        1
        for item in flags
        if item["reference_score"] >= 0.5
        and not item["missing_concrete_evidence"]
        and not item["unsupported_skill_claim"]
        and not item["echo_tool_trace"]
    )
    avg_input_tokens = _avg([float(item["input_token_proxy"]) for item in flags])
    avg_output_tokens = _avg([float(item["summary_tokens"]) for item in flags])
    avg_total_tokens = _avg([float(item["total_token_proxy"]) for item in flags])
    latency_values = [float(item["latency_ms"]) for item in flags if float(item["latency_ms"]) > 0]

    return {
        "model_or_setting": label,
        "evaluated_count": total,
        "clean_count": counts["clean"],
        "reject_count": counts["rejected"],
        "clean_rate": _rate(counts["clean"], total),
        "reject_rate": _rate(counts["rejected"], total),
        "echo_tool_trace": counts["echo_tool_trace"],
        "repetition": counts["repetition"],
        "junk_tail": counts["junk_tail"],
        "incomplete_ending": counts["incomplete_ending"],
        "format_issue": counts["format_issue"],
        "unsupported_skill_claim": counts["unsupported_skill_claim"],
        "missing_concrete_evidence": counts["missing_concrete_evidence"],
        "reference_score": _avg([item["reference_score"] for item in flags]),
        "reward_proxy": _avg([item["reward_proxy"] for item in flags]),
        "factual_consistency_proxy_rate": _rate(factual_proxy_pass_count, total),
        "avg_input_token_proxy": avg_input_tokens,
        "avg_output_token_proxy": avg_output_tokens,
        "avg_total_token_proxy": avg_total_tokens,
        "avg_compression_ratio": round(avg_output_tokens / avg_input_tokens, 6) if avg_input_tokens else 0.0,
        "avg_context_reduction_rate": round(1.0 - (avg_output_tokens / avg_input_tokens), 6)
        if avg_input_tokens
        else 0.0,
        "avg_latency_ms": _avg(latency_values),
        "p95_latency_ms": _p95(latency_values),
        "avg_evidence_coverage": _avg([float(item["evidence_coverage"]) for item in flags]),
        "hard_issue_counts": dict(sorted(hard_issue_counts.items())),
        "warning_counts": dict(sorted(warning_counts.items())),
        "avg_summary_tokens": _avg([float(item["summary_tokens"]) for item in flags]),
    }


def _build_cost_proxy(paired_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    by_label = {str(item["model_or_setting"]): item for item in paired_metrics}
    baseline = by_label.get("sft_v31") or {}
    postprocess = by_label.get("sft_v31_postprocess") or {}
    before_tokens = float(baseline.get("avg_total_token_proxy") or 0.0)
    after_tokens = float(postprocess.get("avg_total_token_proxy") or 0.0)
    return {
        "available": True,
        "type": "token_proxy_only",
        "note": "Monetary cost requires provider price tables and deployment model IDs; this archive computes token-based cost proxy only.",
        "sft_v31_avg_total_token_proxy": round(before_tokens, 6),
        "postprocess_avg_total_token_proxy": round(after_tokens, 6),
        "postprocess_token_proxy_delta": round(after_tokens - before_tokens, 6),
        "postprocess_token_proxy_reduction_rate": round((before_tokens - after_tokens) / before_tokens, 6)
        if before_tokens
        else 0.0,
    }


def _load_paired_predictions() -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    for label, path in PAIRED_PREDICTIONS.items():
        if not path.exists():
            raise SystemExit(f"missing paired prediction artifact: {path}")
        predictions[label] = _read_jsonl(path)
    episode_sets = [{_episode_id(row) for row in rows} for rows in predictions.values()]
    if len({tuple(sorted(items)) for items in episode_sets}) != 1:
        raise SystemExit("paired prediction artifacts do not cover the same episode IDs")
    return predictions


def _record_categories(row: dict[str, Any], gold_index: dict[str, dict[str, Any]]) -> list[str]:
    episode_id = _episode_id(row)
    gold = gold_index.get(episode_id, {})
    stratum = str(row.get("stratum") or gold.get("stratum") or "")
    task_id = str(row.get("task_id") or gold.get("task_id") or "")
    trajectory = str(gold.get("trajectory") or row.get("trajectory") or "")
    prompt_tokens = _prompt_token_proxy(row, gold)
    tool_hits = len(re.findall(r"\b(?:Tools:|tool_call|write_file|terminal|patch|read_file)\b", trajectory))
    lowered = trajectory.lower()
    categories: list[str] = []
    if prompt_tokens >= 3000:
        categories.append("long_prompt")
    if 0 < prompt_tokens <= 1800:
        categories.append("short_prompt")
    if tool_hits >= 8:
        categories.append("tool_heavy")
    if stratum == "failure_recovery_or_tool_error" or re.search(
        r"\b(traceback|assertionerror|exit_code[\"']?\s*[:=]\s*1|command failed)\b",
        lowered,
    ):
        categories.append("failure_episode")
    if task_id.startswith("gap") or "gap" in task_id:
        categories.append("gap_fill_task")
    if stratum:
        categories.append(f"stratum:{stratum}")
    return sorted(set(categories))


def _packet_row(row: dict[str, Any], source: str, gold_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    episode_id = _episode_id(row)
    gold = gold_index.get(episode_id, {})
    trajectory = str(gold.get("trajectory") or row.get("trajectory") or "")
    return {
        "episode_id": episode_id,
        "task_id": row.get("task_id") or gold.get("task_id") or "",
        "stratum": row.get("stratum") or gold.get("stratum") or "",
        "source": source,
        "prompt_token_proxy": _prompt_token_proxy(row, gold),
        "trajectory_chars": int(row.get("trajectory_chars") or len(trajectory)),
        "categories": _record_categories(row, gold_index),
    }


def _build_stratified_packet(
    paired_predictions: dict[str, list[dict[str, Any]]],
    gold_index: dict[str, dict[str, Any]],
    *,
    target_size: int,
) -> dict[str, Any]:
    selected: dict[str, dict[str, Any]] = {}

    def add(row: dict[str, Any], source: str) -> None:
        episode_id = _episode_id(row)
        if episode_id and episode_id not in selected:
            selected[episode_id] = _packet_row(row, source, gold_index)

    for row in paired_predictions["sft_v31"]:
        add(row, "paired_prediction")

    if SHADOW_PATH.exists():
        for row in _read_jsonl(SHADOW_PATH):
            add(row, "shadow_replay")

    if REVIEW_PACKET_PATH.exists():
        for row in _read_jsonl(REVIEW_PACKET_PATH):
            add(row, "manual_gold_review_packet")

    for path in CANDIDATE_PATHS:
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            add(row, f"candidate:{path.name}")
            if len(selected) >= min(target_size, 60):
                break

    for episode_id, row in sorted(gold_index.items(), key=lambda item: (str(item[1].get("stratum") or ""), item[0])):
        add(row, "realpilot174_concise_gold")
        if len(selected) >= target_size:
            break

    rows = list(selected.values())[:target_size]
    source_counts = Counter(row["source"] for row in rows)
    stratum_counts = Counter(str(row["stratum"]) for row in rows)
    category_counts = Counter(category for row in rows for category in row["categories"])
    prediction_coverage = {
        "paired_comparison_episode_count": len(paired_predictions["sft_v31"]),
        "paired_settings": list(PAIRED_PREDICTIONS),
        "note": "Only paired_prediction rows have all four model outputs; other packet rows document data coverage from existing shadow/candidate/gold artifacts without new inference.",
    }
    return {
        "target_size": target_size,
        "selected_count": len(rows),
        "rows": rows,
        "source_counts": dict(sorted(source_counts.items())),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "prediction_coverage": prediction_coverage,
    }


def _shadow_supporting_metrics(gold_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not SHADOW_PATH.exists():
        return {"available": False}
    rows = _read_jsonl(SHADOW_PATH)
    normalized = []
    for row in rows:
        out = dict(row)
        out["summary"] = _summary_text(row)
        normalized.append(out)
    return {
        "available": True,
        "source": str(SHADOW_PATH.relative_to(ROOT)),
        "metrics": _summarize_prediction_rows("shadow_grpo_v2_rewardpatch_smallonly", normalized, gold_index),
        "gate_decisions": dict(Counter(str(row.get("gate_decision") or "") for row in rows)),
        "fallback_reasons": dict(Counter(str(row.get("fallback_reason") or "") for row in rows)),
    }


def _load_postprocess_report() -> dict[str, Any]:
    if not POSTPROCESS_REPORT.exists():
        return {}
    report = json.loads(POSTPROCESS_REPORT.read_text(encoding="utf-8"))
    return {
        "source": str(POSTPROCESS_REPORT.relative_to(ROOT)),
        "before": report.get("before"),
        "after": report.get("after"),
        "delta": report.get("delta"),
        "changed_count": report.get("changed_count"),
        "changed_episode_ids": report.get("changed_episode_ids"),
        "all_original_failed_cases_recovered": report.get("all_original_failed_cases_recovered"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--target-size", type=int, default=80)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.target_size < 50 or args.target_size > 100:
        raise SystemExit("--target-size must be between 50 and 100")

    gold_index = _load_gold_index()
    paired_predictions = _load_paired_predictions()
    paired_episode_ids = sorted({_episode_id(row) for row in paired_predictions["sft_v31"]})
    paired_metrics = [
        _summarize_prediction_rows(label, paired_predictions[label], gold_index)
        for label in ("base", "sft_v3", "sft_v31", "sft_v31_postprocess")
    ]
    output = {
        "run_id": args.run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "scope": "offline_eval_and_documentation_archive",
        "boundaries": {
            "training_run": False,
            "teacher_collect_run": False,
            "grpo_run": False,
            "prompt_version_changed": False,
            "production_config_changed": False,
            "provider_called": False,
        },
        "source_artifacts": {
            "paired_predictions": {label: str(path.relative_to(ROOT)) for label, path in PAIRED_PREDICTIONS.items()},
            "gold_paths": [str(path.relative_to(ROOT)) for path in GOLD_PATHS if path.exists()],
            "shadow_path": str(SHADOW_PATH.relative_to(ROOT)) if SHADOW_PATH.exists() else "",
            "manual_gold_review_packet": str(REVIEW_PACKET_PATH.relative_to(ROOT)) if REVIEW_PACKET_PATH.exists() else "",
            "candidate_paths": [str(path.relative_to(ROOT)) for path in CANDIDATE_PATHS if path.exists()],
        },
        "stratified_eval_packet": _build_stratified_packet(
            paired_predictions,
            gold_index,
            target_size=args.target_size,
        ),
        "paired_comparison": {
            "episode_count": len(paired_episode_ids),
            "episode_ids": paired_episode_ids,
            "metrics": paired_metrics,
            "comparison_note": "Strict four-way comparison is limited to existing paired prediction artifacts; no model was re-run to fill additional episodes.",
        },
        "cost_proxy": _build_cost_proxy(paired_metrics),
        "postprocess_replay": _load_postprocess_report(),
        "supporting_shadow_replay": _shadow_supporting_metrics(gold_index),
    }

    output_path = Path(args.output) if args.output else ROOT / f"records/agent_summarizer_final_eval_{args.run_id}.json"
    _write_json(output_path, output)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
