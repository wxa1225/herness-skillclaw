"""Read-only audit for raw session JSONL sources before teacher collect."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..pipeline.summarizer import build_session_trajectory
from .collect import load_excluded_session_ids, plan_collect_sessions


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _record_session_id(record: dict[str, Any]) -> str:
    return _clean_text(record.get("session_id") or record.get("id"))


def _preview_text(value: Any, limit: int = 220) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _load_session_jsonl(path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    invalid_lines = 0
    non_dict_records = 0
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines += 1
                continue
            if not isinstance(record, dict):
                non_dict_records += 1
                continue
            records.append(record)
    return records, {
        "path": path,
        "loaded_records": len(records),
        "invalid_lines": invalid_lines,
        "non_dict_records": non_dict_records,
    }


def _turn_user_text(turn: dict[str, Any]) -> str:
    return _clean_text(
        turn.get("prompt_text")
        or turn.get("instruction")
        or turn.get("prompt")
        or turn.get("user")
    )


def _looks_like_session_json_payload(text: str) -> bool:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    markers = ('"session_id"', '"interactions"', '"total_interactions"', '"tool_calls"')
    return sum(1 for marker in markers if marker in stripped) >= 2


def _turn_response_text(turn: dict[str, Any]) -> str:
    return _clean_text(
        turn.get("response_text")
        or turn.get("response")
        or turn.get("assistant")
        or turn.get("output")
    )


def _skill_names(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value:
        if isinstance(item, dict):
            name = _clean_text(item.get("skill_name") or item.get("name"))
        else:
            name = _clean_text(item)
        if name:
            names.append(name)
    return names


def _numeric_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "avg": 0.0, "max": 0}
    return {
        "min": min(values),
        "avg": round(sum(values) / len(values), 2),
        "max": max(values),
    }


def _count_issue(issue_counts: dict[str, int], issues: list[str]) -> None:
    for issue in issues:
        issue_counts[issue] = issue_counts.get(issue, 0) + 1


def _analyze_session(
    session: dict[str, Any],
    *,
    duplicate_session_ids: set[str],
    min_trajectory_chars: int,
    max_trajectory_chars: int,
) -> dict[str, Any]:
    session_id = _record_session_id(session)
    turns = session.get("turns")
    hard_issues: list[str] = []
    review_issues: list[str] = []

    if not session_id:
        hard_issues.append("missing_session_id")
    elif session_id in duplicate_session_ids:
        hard_issues.append("duplicate_session_id")

    if not isinstance(turns, list):
        hard_issues.append("turns_not_list")
        turns = []
    if not turns:
        hard_issues.append("no_turns")

    user_text_turns = 0
    json_payload_user_turns = 0
    user_prompts: list[str] = []
    response_text_turns = 0
    tool_call_turns = 0
    tool_error_turns = 0
    skill_names: set[str] = set()
    has_rollouts = False
    has_prm = False
    has_judge_scores = isinstance(session.get("_judge_scores"), dict)

    for turn in turns:
        if not isinstance(turn, dict):
            continue
        user_text = _turn_user_text(turn)
        if user_text:
            user_text_turns += 1
            if user_text not in user_prompts:
                user_prompts.append(user_text)
            if _looks_like_session_json_payload(user_text):
                json_payload_user_turns += 1
        if _turn_response_text(turn):
            response_text_turns += 1
        if turn.get("tool_calls"):
            tool_call_turns += 1
        if turn.get("tool_errors"):
            tool_error_turns += 1
        if turn.get("_rollout_idx") is not None:
            has_rollouts = True
        if turn.get("prm_score") is not None:
            has_prm = True
        for key in ("read_skills", "modified_skills", "injected_skills"):
            skill_names.update(_skill_names(turn.get(key)))

    if turns and not user_text_turns:
        hard_issues.append("missing_user_text")
    if json_payload_user_turns:
        hard_issues.append("json_payload_user_text")
    if turns and not response_text_turns and not tool_call_turns:
        hard_issues.append("missing_agent_evidence")

    trajectory = build_session_trajectory(session)
    trajectory_chars = len(trajectory.strip())
    if not trajectory.strip() or trajectory.strip() == "(empty session)":
        hard_issues.append("empty_trajectory")
    elif trajectory_chars < min_trajectory_chars:
        review_issues.append("short_trajectory_review")
    elif trajectory_chars > max_trajectory_chars:
        review_issues.append("long_trajectory_review")

    if len(turns) == 1:
        review_issues.append("single_turn_review")

    return {
        "session_id": session_id,
        "turn_count": len(turns),
        "trajectory_chars": trajectory_chars,
        "hard_issues": hard_issues,
        "review_issues": review_issues,
        "signals": {
            "has_user_text": user_text_turns > 0,
            "has_agent_text": response_text_turns > 0,
            "has_tool_calls": tool_call_turns > 0,
            "has_tool_errors": tool_error_turns > 0,
            "has_skills": bool(skill_names),
            "has_rollouts": has_rollouts,
            "has_prm": has_prm,
            "has_judge_scores": has_judge_scores,
        },
        "user_text_turns": user_text_turns,
        "unique_user_prompt_count": len(user_prompts),
        "json_payload_user_turns": json_payload_user_turns,
        "response_text_turns": response_text_turns,
        "tool_call_turns": tool_call_turns,
        "tool_error_turns": tool_error_turns,
        "skill_names": sorted(skill_names),
        "trajectory_preview": _preview_text(trajectory),
    }


def audit_session_source(
    input_sessions_path: str,
    *,
    exclude_session_ids_from: list[str] | None = None,
    limit: int = 0,
    examples: int = 5,
    min_trajectory_chars: int = 120,
    max_trajectory_chars: int = 12000,
) -> dict[str, Any]:
    """Audit a raw session JSONL source without writing files or calling a teacher."""
    sessions, load_report = _load_session_jsonl(input_sessions_path)
    excluded_ids, exclude_report = load_excluded_session_ids(exclude_session_ids_from or [])
    selected_sessions, selection_plan = plan_collect_sessions(
        sessions,
        exclude_session_ids=excluded_ids,
        limit=limit,
        preview=examples,
    )

    selected_id_counts: dict[str, int] = {}
    for session in selected_sessions:
        session_id = _record_session_id(session)
        if session_id:
            selected_id_counts[session_id] = selected_id_counts.get(session_id, 0) + 1
    duplicate_selected_ids = {
        session_id for session_id, count in selected_id_counts.items() if count > 1
    }

    hard_issue_counts: dict[str, int] = {}
    review_issue_counts: dict[str, int] = {}
    hard_issue_examples: list[dict[str, Any]] = []
    review_examples: list[dict[str, Any]] = []
    clean_examples: list[dict[str, Any]] = []
    turn_counts: list[int] = []
    trajectory_chars: list[int] = []
    unique_user_prompt_counts: list[int] = []
    multi_prompt_records = 0
    signal_counts = {
        "with_user_text": 0,
        "with_agent_text": 0,
        "with_tool_calls": 0,
        "with_tool_errors": 0,
        "with_skills": 0,
        "with_rollouts": 0,
        "with_prm": 0,
        "with_judge_scores": 0,
    }
    eligible_count = 0
    manual_review_count = 0

    for idx, session in enumerate(selected_sessions):
        analysis = _analyze_session(
            session,
            duplicate_session_ids=duplicate_selected_ids,
            min_trajectory_chars=min_trajectory_chars,
            max_trajectory_chars=max_trajectory_chars,
        )
        turn_counts.append(int(analysis["turn_count"]))
        trajectory_chars.append(int(analysis["trajectory_chars"]))
        unique_prompt_count = int(analysis["unique_user_prompt_count"])
        unique_user_prompt_counts.append(unique_prompt_count)
        if unique_prompt_count > 1:
            multi_prompt_records += 1
        signals = analysis["signals"]
        if signals["has_user_text"]:
            signal_counts["with_user_text"] += 1
        if signals["has_agent_text"]:
            signal_counts["with_agent_text"] += 1
        if signals["has_tool_calls"]:
            signal_counts["with_tool_calls"] += 1
        if signals["has_tool_errors"]:
            signal_counts["with_tool_errors"] += 1
        if signals["has_skills"]:
            signal_counts["with_skills"] += 1
        if signals["has_rollouts"]:
            signal_counts["with_rollouts"] += 1
        if signals["has_prm"]:
            signal_counts["with_prm"] += 1
        if signals["has_judge_scores"]:
            signal_counts["with_judge_scores"] += 1

        hard_issues = list(analysis["hard_issues"])
        review_issues = list(analysis["review_issues"])
        _count_issue(hard_issue_counts, hard_issues)
        _count_issue(review_issue_counts, review_issues)

        example = {
            "idx": idx,
            "session_id": analysis["session_id"] or f"idx_{idx}",
            "turn_count": analysis["turn_count"],
            "trajectory_chars": analysis["trajectory_chars"],
            "trajectory_preview": analysis["trajectory_preview"],
        }
        if hard_issues:
            if len(hard_issue_examples) < max(0, examples):
                hard_issue_examples.append({**example, "issues": hard_issues})
            continue

        eligible_count += 1
        if review_issues:
            manual_review_count += 1
            if len(review_examples) < max(0, examples):
                review_examples.append({**example, "issues": review_issues})
        elif len(clean_examples) < max(0, examples):
            clean_examples.append(example)

    return {
        "input_sessions_path": input_sessions_path,
        "load_report": load_report,
        "exclude_report": exclude_report,
        "selection_plan": selection_plan,
        "selected_sessions": len(selected_sessions),
        "eligible_for_collect": eligible_count,
        "hard_issue_records": len(selected_sessions) - eligible_count,
        "manual_review_records": manual_review_count,
        "hard_issue_counts": hard_issue_counts,
        "review_issue_counts": review_issue_counts,
        "turn_count_stats": _numeric_stats(turn_counts),
        "trajectory_char_stats": _numeric_stats(trajectory_chars),
        "unique_user_prompt_count_stats": _numeric_stats(unique_user_prompt_counts),
        "multi_prompt_records": multi_prompt_records,
        "signal_counts": signal_counts,
        "policy": {
            "hard_issues_block_collect": [
                "missing_session_id",
                "duplicate_session_id",
                "turns_not_list",
                "no_turns",
                "missing_user_text",
                "json_payload_user_text",
                "missing_agent_evidence",
                "empty_trajectory",
            ],
            "review_issues_do_not_block_collect": [
                "short_trajectory_review",
                "long_trajectory_review",
                "single_turn_review",
            ],
            "min_trajectory_chars": min_trajectory_chars,
            "max_trajectory_chars": max_trajectory_chars,
        },
        "hard_issue_examples": hard_issue_examples,
        "review_examples": review_examples,
        "clean_examples": clean_examples,
        "writes_files": False,
        "calls_teacher": False,
    }
