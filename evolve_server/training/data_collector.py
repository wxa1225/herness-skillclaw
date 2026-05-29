"""Gold data collector for GRPO summarizer training.

Runs the existing pipeline with the strong model (e.g., gpt-4o) and
collects (session_id, trajectory, gold_summary) triplets for training.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.llm_client import AsyncLLMClient
from ..pipeline.summarizer import (
    _extract_session_metadata,
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
    build_session_trajectory,
    build_trajectory_summary_messages,
)

logger = logging.getLogger(__name__)


async def collect_gold_summary(
    llm: AsyncLLMClient,
    session: dict[str, Any],
    *,
    teacher_model: str | None = None,
) -> dict[str, Any]:
    """Generate a gold summary for a single session using the strong model."""
    _extract_session_metadata(session)
    trajectory = build_session_trajectory(session)
    teacher_model = str(teacher_model or getattr(llm, "model", "") or "").strip()
    summary = await llm.chat(
        build_trajectory_summary_messages(trajectory),
        max_tokens=2048,
        temperature=0.2,
    )
    collected_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    source_metadata = session.get("metadata")
    if not isinstance(source_metadata, dict):
        source_metadata = {}
    trajectory_unit = str(session.get("trajectory_unit") or source_metadata.get("trajectory_unit") or "raw_session")
    source_session_id = str(session.get("source_session_id") or source_metadata.get("source_session_id") or "").strip()
    segment_id = str(session.get("segment_id") or source_metadata.get("segment_id") or "").strip()
    segment_index = session.get("segment_index", source_metadata.get("segment_index"))
    segment_count = session.get("segment_count", source_metadata.get("segment_count"))
    episode_id = str(session.get("episode_id") or source_metadata.get("episode_id") or "").strip()
    episode_index = session.get("episode_index", source_metadata.get("episode_index"))
    episode_count = session.get("episode_count", source_metadata.get("episode_count"))
    segment_ids = session.get("segment_ids", source_metadata.get("segment_ids"))
    segment_indices = session.get("segment_indices", source_metadata.get("segment_indices"))
    episode_merge_reason = str(
        session.get("episode_merge_reason") or source_metadata.get("episode_merge_reason") or ""
    ).strip()
    source_segment_unit = str(
        session.get("source_segment_unit") or source_metadata.get("source_segment_unit") or ""
    ).strip()
    evidence_flags = session.get("evidence_flags", source_metadata.get("evidence_flags"))
    review_reason = session.get("review_reason", source_metadata.get("review_reason"))
    filter_reason = session.get("filter_reason", source_metadata.get("filter_reason"))
    candidate_policy_version = str(
        session.get("candidate_policy_version") or source_metadata.get("candidate_policy_version") or ""
    ).strip()
    candidate_bucket = str(
        session.get("candidate_bucket") or source_metadata.get("candidate_bucket") or ""
    ).strip()
    candidate_reason = str(
        session.get("candidate_reason") or source_metadata.get("candidate_reason") or ""
    ).strip()
    candidate_sample_stratum = str(
        session.get("candidate_sample_stratum") or source_metadata.get("candidate_sample_stratum") or ""
    ).strip()
    metadata = {
        **source_metadata,
        "skills_referenced": sorted(str(s) for s in session.get("_skills_referenced") or []),
        "avg_prm": session.get("_avg_prm"),
        "has_tool_errors": session.get("_has_tool_errors", False),
        "num_turns": len(session.get("turns", [])),
        "trajectory_unit": trajectory_unit,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "teacher_model": teacher_model,
        "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
        "collected_at": collected_at,
    }

    record = {
        "session_id": session.get("session_id", ""),
        "trajectory": trajectory,
        "gold_summary": summary,
        "trajectory_unit": trajectory_unit,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "teacher_model": teacher_model,
        "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
        "collected_at": collected_at,
        "metadata": metadata,
    }
    if source_session_id:
        record["source_session_id"] = source_session_id
    if segment_id:
        record["segment_id"] = segment_id
    if segment_index is not None:
        record["segment_index"] = segment_index
    if segment_count is not None:
        record["segment_count"] = segment_count
    episode_fields = {
        "episode_id": episode_id,
        "episode_index": episode_index,
        "episode_count": episode_count,
        "segment_ids": segment_ids,
        "segment_indices": segment_indices,
        "episode_merge_reason": episode_merge_reason,
        "source_segment_unit": source_segment_unit,
        "evidence_flags": evidence_flags,
        "review_reason": review_reason,
        "filter_reason": filter_reason,
        "candidate_policy_version": candidate_policy_version,
        "candidate_bucket": candidate_bucket,
        "candidate_reason": candidate_reason,
        "candidate_sample_stratum": candidate_sample_stratum,
    }
    for key, value in episode_fields.items():
        if value not in ("", None, [], {}):
            record[key] = value
            metadata[key] = value
    return record


async def collect_gold_summaries_batch(
    llm: AsyncLLMClient,
    sessions: list[dict[str, Any]],
    *,
    teacher_model: str | None = None,
) -> list[dict[str, Any]]:
    """Collect gold summaries for a batch of sessions."""
    import asyncio

    results = await asyncio.gather(
        *[collect_gold_summary(llm, s, teacher_model=teacher_model) for s in sessions],
        return_exceptions=True,
    )

    valid: list[dict[str, Any]] = []
    for session, result in zip(sessions, results):
        if isinstance(result, BaseException):
            logger.warning(
                "[DataCollector] failed for session %s: %s",
                session.get("session_id"),
                result,
            )
            continue
        if result.get("gold_summary"):
            valid.append(result)

    return valid


def save_gold_data(
    records: list[dict[str, Any]],
    output_path: str,
) -> None:
    """Append gold summary records to a JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("[DataCollector] saved %d records to %s", len(records), path)


def load_gold_data(input_path: str) -> list[dict[str, Any]]:
    """Load gold summary records from a JSONL file."""
    records: list[dict[str, Any]] = []
    path = Path(input_path)
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
