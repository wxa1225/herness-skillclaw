"""Build HuggingFace datasets from collected gold summaries."""

from __future__ import annotations

from typing import Any

from ..pipeline.summarizer import (
    CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION,
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
    build_concise_grounded_summary_messages,
    build_trajectory_summary_messages,
    build_trajectory_summary_user_content,
)


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def normalize_gold_record(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize historical and current gold JSONL records to one schema."""
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    prompt_format = record.get("prompt_format") or metadata.get("prompt_format")
    teacher_model = record.get("teacher_model") or metadata.get("teacher_model")
    prompt_version = record.get("summarizer_prompt_version") or metadata.get("summarizer_prompt_version")
    collected_at = record.get("collected_at") or metadata.get("collected_at")
    return {
        "session_id": _clean_text(record.get("session_id") or record.get("id")),
        "trajectory": _clean_text(record.get("trajectory") or record.get("_trajectory")),
        "gold_summary": _clean_text(record.get("gold_summary") or record.get("summary") or record.get("_summary")),
        "metadata": metadata,
        "prompt_format": _clean_text(prompt_format),
        "teacher_model": _clean_text(teacher_model),
        "summarizer_prompt_version": _clean_text(prompt_version),
        "collected_at": _clean_text(collected_at),
    }


def build_summarizer_prompt_text(
    trajectory: str,
    *,
    prompt_version: str = SUMMARIZER_PROMPT_VERSION,
) -> str:
    """Build a plain text prompt fallback for older SFT stacks."""
    messages = build_summarizer_messages_for_version(trajectory, prompt_version=prompt_version)
    return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages)


def build_summarizer_messages_for_version(
    trajectory: str,
    *,
    prompt_version: str = SUMMARIZER_PROMPT_VERSION,
) -> list[dict[str, str]]:
    """Build the prompt matching the gold record's declared prompt version."""
    if prompt_version == CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION:
        return build_concise_grounded_summary_messages(trajectory)
    return build_trajectory_summary_messages(trajectory)


def build_grpo_prompt(
    trajectory: str,
    *,
    prompt_version: str = SUMMARIZER_PROMPT_VERSION,
) -> list[dict[str, str]]:
    """Build the conversational prompt used by GRPO training."""
    return build_summarizer_messages_for_version(trajectory, prompt_version=prompt_version)


def build_sft_prompt(
    trajectory: str,
    *,
    conversational: bool = True,
    prompt_version: str = SUMMARIZER_PROMPT_VERSION,
) -> Any:
    """Build the SFT prompt in conversational or plain-text format."""
    if conversational:
        return build_summarizer_messages_for_version(trajectory, prompt_version=prompt_version)
    return build_summarizer_prompt_text(trajectory, prompt_version=prompt_version)


def build_sft_completion(gold_summary: str, *, conversational: bool = True) -> Any:
    """Build the SFT completion in conversational or plain-text format."""
    gold_summary = _clean_text(gold_summary)
    if conversational:
        return [{"role": "assistant", "content": gold_summary}]
    return gold_summary


def gold_record_to_training_sample(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a gold record into the default GRPO training sample."""
    return gold_record_to_grpo_sample(record)


def gold_record_to_grpo_sample(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a gold record into a GRPO sample.

    The extra columns are intentionally kept: TRL forwards them to reward
    functions, which lets reward computation align by dataset row rather than
    guessing from batch indices.
    """
    normalized = normalize_gold_record(record)
    return {
        "prompt": build_grpo_prompt(
            normalized["trajectory"],
            prompt_version=normalized["summarizer_prompt_version"],
        ),
        "gold_summary": normalized["gold_summary"],
        "trajectory": normalized["trajectory"],
        "session_id": normalized["session_id"],
        "metadata": normalized["metadata"],
        "prompt_format": normalized["prompt_format"],
        "teacher_model": normalized["teacher_model"],
        "summarizer_prompt_version": normalized["summarizer_prompt_version"],
        "collected_at": normalized["collected_at"],
    }


def gold_record_to_sft_sample(
    record: dict[str, Any],
    *,
    conversational: bool = True,
) -> dict[str, Any]:
    """Convert a gold record into a prompt-completion SFT sample."""
    normalized = normalize_gold_record(record)
    return {
        "prompt": build_sft_prompt(
            normalized["trajectory"],
            conversational=conversational,
            prompt_version=normalized["summarizer_prompt_version"],
        ),
        "completion": build_sft_completion(normalized["gold_summary"], conversational=conversational),
        "gold_summary": normalized["gold_summary"],
        "trajectory": normalized["trajectory"],
        "session_id": normalized["session_id"],
        "metadata": normalized["metadata"],
        "prompt_format": normalized["prompt_format"],
        "teacher_model": normalized["teacher_model"],
        "summarizer_prompt_version": normalized["summarizer_prompt_version"],
        "collected_at": normalized["collected_at"],
    }


def build_grpo_dataset(gold_records: list[dict[str, Any]]) -> "datasets.Dataset":
    """Create a HuggingFace Dataset from gold records."""
    from datasets import Dataset

    samples = [
        sample
        for sample in (gold_record_to_grpo_sample(r) for r in gold_records)
        if sample["trajectory"] and sample["gold_summary"]
    ]
    return Dataset.from_list(samples)


def build_sft_dataset(
    gold_records: list[dict[str, Any]],
    *,
    conversational: bool = True,
) -> "datasets.Dataset":
    """Create a prompt-completion SFT Dataset from gold records."""
    from datasets import Dataset

    samples = [
        sample
        for sample in (gold_record_to_sft_sample(r, conversational=conversational) for r in gold_records)
        if sample["trajectory"] and sample["gold_summary"]
    ]
    return Dataset.from_list(samples)


__all__ = [
    "build_grpo_dataset",
    "build_grpo_prompt",
    "build_sft_completion",
    "build_sft_dataset",
    "build_sft_prompt",
    "build_summarizer_prompt_text",
    "build_trajectory_summary_messages",
    "build_trajectory_summary_user_content",
    "gold_record_to_grpo_sample",
    "gold_record_to_sft_sample",
    "gold_record_to_training_sample",
    "normalize_gold_record",
    "SUMMARIZER_PROMPT_VERSION",
    "TRAJECTORY_SUMMARY_PROMPT_FORMAT",
]
