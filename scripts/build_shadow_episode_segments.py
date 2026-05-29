#!/usr/bin/env python3
"""Build task_episode_v1 shadow-eval inputs from raw rich sessions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolve_server.pipeline.summarizer import (  # noqa: E402
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
    build_session_trajectory,
    build_trajectory_summary_messages,
)
from evolve_server.training.episodes import (  # noqa: E402
    EPISODE_TRAJECTORY_UNIT,
    plan_task_episodes,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build not-for-training task_episode_v1 shadow-eval input JSONL."
    )
    parser.add_argument("--input-sessions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--min-review-chars", type=int, default=600)
    parser.add_argument("--min-filter-chars", type=int, default=420)
    parser.add_argument("--max-episode-turns", type=int, default=4)
    parser.add_argument("--max-episode-chars", type=int, default=2500)
    parser.add_argument("--max-episode-tokens", type=int, default=650)
    return parser.parse_args()


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(record, dict):
                records.append(record)
    return records


def _validate_outputs(output: Path, report: Path) -> None:
    if output.exists():
        raise SystemExit(f"output already exists: {output}")
    if report.exists():
        raise SystemExit(f"report already exists: {report}")


def _numeric_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "avg": 0.0, "p50": 0, "p90": 0, "p95": 0, "max": 0}
    ordered = sorted(values)

    def pct(q: float) -> float | int:
        if len(ordered) == 1:
            return ordered[0]
        idx = round((len(ordered) - 1) * q)
        return ordered[int(idx)]

    return {
        "min": ordered[0],
        "avg": round(mean(ordered), 2),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "max": ordered[-1],
    }


def _approx_tokens(text: str) -> int:
    return max(0, (len(str(text or "")) + 3) // 4)


def _source_lookup(sessions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for session in sessions:
        sid = str(session.get("session_id") or session.get("id") or "").strip()
        if sid:
            lookup[sid] = session
    return lookup


def _metadata_value(episode: dict[str, Any], source: dict[str, Any], key: str) -> Any:
    episode_meta = episode.get("metadata") if isinstance(episode.get("metadata"), dict) else {}
    source_meta = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    return episode.get(key) or episode_meta.get(key) or source.get(key) or source_meta.get(key)


def _build_record(episode: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    trajectory = build_session_trajectory(episode)
    messages = build_trajectory_summary_messages(trajectory)
    prompt_chars = sum(len(str(message.get("content", ""))) for message in messages)
    prompt_token_estimate = _approx_tokens("\n\n".join(str(m.get("content", "")) for m in messages))
    source_task_id = _metadata_value(episode, source, "task_id")
    stratum = _metadata_value(episode, source, "stratum")
    metadata = episode.get("metadata") if isinstance(episode.get("metadata"), dict) else {}
    shadow_metadata = {
        **metadata,
        "task_id": source_task_id,
        "source_task_id": source_task_id,
        "stratum": stratum,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
        "not_for_training": True,
        "production_result_replaced": False,
    }
    return {
        "session_id": episode.get("episode_id") or episode.get("session_id"),
        "source_session_id": episode.get("source_session_id"),
        "episode_id": episode.get("episode_id"),
        "episode_index": episode.get("episode_index"),
        "episode_count": episode.get("episode_count"),
        "task_id": source_task_id,
        "source_task_id": source_task_id,
        "stratum": stratum,
        "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
        "turns": episode.get("turns") or [],
        "turn_count": episode.get("turn_count"),
        "trajectory_chars": len(trajectory),
        "prompt_chars": prompt_chars,
        "prompt_token_estimate": prompt_token_estimate,
        "token_estimate": episode.get("token_estimate"),
        "action": episode.get("action"),
        "evidence_band": episode.get("evidence_band"),
        "evidence_flags": episode.get("evidence_flags") or {},
        "review_reason": episode.get("review_reason") or [],
        "filter_reason": episode.get("filter_reason") or [],
        "segment_ids": episode.get("segment_ids") or [],
        "segment_indices": episode.get("segment_indices") or [],
        "episode_merge_reason": episode.get("episode_merge_reason"),
        "prompts": episode.get("prompts") or [],
        "tool_names": episode.get("tool_names") or [],
        "artifact_paths": episode.get("artifact_paths") or [],
        "metadata": shadow_metadata,
        "not_for_training": True,
        "production_result_replaced": False,
    }


def main() -> None:
    args = _parse_args()
    output = Path(args.output)
    report_path = Path(args.report)
    _validate_outputs(output, report_path)

    sessions = _load_jsonl(args.input_sessions)
    source_by_id = _source_lookup(sessions)
    episodes, plan_report = plan_task_episodes(
        sessions,
        limit=args.limit,
        examples=args.examples,
        min_review_chars=args.min_review_chars,
        min_filter_chars=args.min_filter_chars,
        max_episode_turns=args.max_episode_turns,
        max_episode_chars=args.max_episode_chars,
        max_episode_tokens=args.max_episode_tokens,
    )
    selected_episodes = [episode for episode in episodes if episode.get("action") != "filter"]
    records = [
        _build_record(episode, source_by_id.get(str(episode.get("source_session_id") or ""), {}))
        for episode in selected_episodes
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    action_counts = Counter(str(record.get("action") or "") for record in records)
    stratum_counts = Counter(str(record.get("stratum") or "(missing)") for record in records)
    task_id_counts = Counter(str(record.get("task_id") or "(missing)") for record in records)
    prompt_tokens = [int(record.get("prompt_token_estimate") or 0) for record in records]
    prompt_chars = [int(record.get("prompt_chars") or 0) for record in records]
    trajectory_chars = [int(record.get("trajectory_chars") or 0) for record in records]
    skipped_no_evidence_count = sum(
        1
        for episode in episodes
        if episode.get("action") == "filter" or not (episode.get("turns") or [])
    )
    report = {
        "input_sessions": args.input_sessions,
        "output": str(output),
        "report": str(report_path),
        "source_session_count": len(sessions),
        "selected_source_session_count": plan_report.get("selected_sessions", len(sessions)),
        "episode_segment_count": len(records),
        "planned_episode_count": len(episodes),
        "skipped_no_evidence_count": skipped_no_evidence_count,
        "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
        "prompt_length_distribution": {
            "chars": _numeric_stats(prompt_chars),
            "token_estimate": _numeric_stats(prompt_tokens),
        },
        "trajectory_length_distribution": _numeric_stats(trajectory_chars),
        "segments_over_4096_prompt_tokens_estimate": sum(value > 4096 for value in prompt_tokens),
        "stratum_counts": dict(stratum_counts),
        "task_id_counts": dict(task_id_counts),
        "action_counts": dict(action_counts),
        "planner_report": {
            "task_segments": plan_report.get("task_segments"),
            "planned_episodes": plan_report.get("planned_episodes"),
            "action_counts": plan_report.get("action_counts"),
            "merge_reason_counts": plan_report.get("merge_reason_counts"),
            "blocked_merge_reason_counts": plan_report.get("blocked_merge_reason_counts"),
            "episode_turn_count_stats": plan_report.get("episode_turn_count_stats"),
            "episode_trajectory_char_stats": plan_report.get("episode_trajectory_char_stats"),
            "episode_token_estimate_stats": plan_report.get("episode_token_estimate_stats"),
        },
        "not_for_training": True,
        "production_result_replaced": False,
        "prompt_version_changed": False,
        "training_run": False,
        "teacher_collect_run": False,
        "grpo_run": False,
        "provider_calls": False,
        "model_calls": False,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "report": str(report_path),
                "source_session_count": len(sessions),
                "episode_segment_count": len(records),
                "skipped_no_evidence_count": skipped_no_evidence_count,
                "segments_over_4096_prompt_tokens_estimate": report[
                    "segments_over_4096_prompt_tokens_estimate"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
