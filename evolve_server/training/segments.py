"""Task-segment utilities for segment-aware summarizer training data."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..pipeline.summarizer import build_session_trajectory

SEGMENT_TRAJECTORY_UNIT = "task_segment_v1"


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _record_session_id(record: dict[str, Any]) -> str:
    return _clean_text(record.get("session_id") or record.get("id"))


def _turn_user_text(turn: dict[str, Any]) -> str:
    return _clean_text(
        turn.get("prompt_text")
        or turn.get("instruction")
        or turn.get("prompt")
        or turn.get("user")
    )


def _prompt_key(prompt: str) -> str:
    return " ".join(str(prompt or "").split())


def _preview_text(value: Any, limit: int = 220) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _numeric_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "avg": 0.0, "max": 0}
    return {"min": min(values), "avg": round(sum(values) / len(values), 2), "max": max(values)}


def split_session_by_user_task(session: dict[str, Any]) -> list[dict[str, Any]]:
    """Split one raw session into contiguous user-task segments.

    The split boundary is a changed non-empty user prompt. Consecutive turns
    with the same prompt remain in one segment, and turns without a new prompt
    attach to the current segment.
    """
    turns = session.get("turns")
    if not isinstance(turns, list) or not turns:
        return []

    source_session_id = _record_session_id(session)
    chunks: list[tuple[int, int, str, list[dict[str, Any]]]] = []
    current_turns: list[dict[str, Any]] = []
    current_prompt = ""
    current_key = ""
    start_idx = 0

    for turn_idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        prompt = _turn_user_text(turn)
        key = _prompt_key(prompt)
        if current_turns and key and key != current_key:
            chunks.append((start_idx, turn_idx - 1, current_prompt, current_turns))
            current_turns = []
            start_idx = turn_idx
            current_prompt = prompt
            current_key = key
        elif not current_turns:
            start_idx = turn_idx
            current_prompt = prompt
            current_key = key
        elif not current_key and key:
            current_prompt = prompt
            current_key = key
        current_turns.append(deepcopy(turn))

    if current_turns:
        chunks.append((start_idx, len(turns) - 1, current_prompt, current_turns))

    segment_count = len(chunks)
    segments: list[dict[str, Any]] = []
    for segment_index, (start, end, prompt, segment_turns) in enumerate(chunks, 1):
        segment_id = f"{source_session_id}::seg{segment_index:03d}"
        metadata = {
            "trajectory_unit": SEGMENT_TRAJECTORY_UNIT,
            "source_session_id": source_session_id,
            "segment_id": segment_id,
            "segment_index": segment_index,
            "segment_count": segment_count,
            "segment_turn_start": start,
            "segment_turn_end": end,
            "segment_turn_count": len(segment_turns),
            "segment_user_prompt": prompt,
        }
        segments.append(
            {
                "session_id": segment_id,
                "turns": segment_turns,
                "metadata": metadata,
                "trajectory_unit": SEGMENT_TRAJECTORY_UNIT,
                "source_session_id": source_session_id,
                "segment_id": segment_id,
                "segment_index": segment_index,
                "segment_count": segment_count,
            }
        )
    return segments


def split_sessions_by_user_task(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split many sessions into task segments, preserving input order."""
    segments: list[dict[str, Any]] = []
    for session in sessions:
        segments.extend(split_session_by_user_task(session))
    return segments


def plan_task_segments(
    sessions: list[dict[str, Any]],
    *,
    include_segment_ids: set[str] | None = None,
    limit: int = 0,
    preview: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create a read-only plan for segment-aware collect."""
    include_segment_ids = include_segment_ids or set()
    all_segments = split_sessions_by_user_task(sessions)
    selected: list[dict[str, Any]] = []
    skipped_by_include = 0
    seen_ids: set[str] = set()
    duplicate_segment_ids: set[str] = set()
    segment_counts_by_session: dict[str, int] = {}

    for segment in all_segments:
        segment_id = _record_session_id(segment)
        source_session_id = _clean_text(segment.get("source_session_id"))
        if segment_id in seen_ids:
            duplicate_segment_ids.add(segment_id)
        if segment_id:
            seen_ids.add(segment_id)
        if source_session_id:
            segment_counts_by_session[source_session_id] = segment_counts_by_session.get(source_session_id, 0) + 1
        if include_segment_ids and segment_id not in include_segment_ids:
            skipped_by_include += 1
            continue
        selected.append(segment)

    missing_include_segment_ids = sorted(include_segment_ids - seen_ids)
    selected = selected[: int(limit)] if int(limit) > 0 else selected
    turn_counts: list[int] = []
    trajectory_chars: list[int] = []
    examples: list[dict[str, Any]] = []
    for segment in selected:
        turns = segment.get("turns") if isinstance(segment.get("turns"), list) else []
        trajectory = build_session_trajectory(segment)
        turn_counts.append(len(turns))
        trajectory_chars.append(len(trajectory))
        if len(examples) < max(0, preview):
            metadata = segment.get("metadata") if isinstance(segment.get("metadata"), dict) else {}
            examples.append(
                {
                    "segment_id": _record_session_id(segment),
                    "source_session_id": _clean_text(segment.get("source_session_id")),
                    "segment_index": segment.get("segment_index"),
                    "segment_count": segment.get("segment_count"),
                    "turn_count": len(turns),
                    "trajectory_chars": len(trajectory),
                    "segment_user_prompt": _preview_text(metadata.get("segment_user_prompt")),
                    "trajectory_preview": _preview_text(trajectory),
                }
            )

    report = {
        "trajectory_unit": SEGMENT_TRAJECTORY_UNIT,
        "input_sessions": len(sessions),
        "source_sessions_with_segments": len(segment_counts_by_session),
        "total_segments": len(all_segments),
        "include_segment_ids": len(include_segment_ids),
        "skipped_by_include": skipped_by_include,
        "missing_include_segment_ids_preview": missing_include_segment_ids[: max(0, preview)],
        "selected_segments": len(selected),
        "segment_count_per_session_stats": _numeric_stats(list(segment_counts_by_session.values())),
        "segment_turn_count_stats": _numeric_stats(turn_counts),
        "segment_trajectory_char_stats": _numeric_stats(trajectory_chars),
        "duplicate_segment_ids": sorted(duplicate_segment_ids)[: max(0, preview)],
        "selected_segment_ids_preview": [_record_session_id(segment) for segment in selected[: max(0, preview)]],
        "examples": examples,
        "writes_files": False,
        "calls_teacher": False,
    }
    return selected, report

