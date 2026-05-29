"""GRPO-trained summarizer for inference.

Uses the fine-tuned small model for single-call inference (no GRPO sampling).
Falls back to the strong model LLM-based summarizer if the small model
is not available or the mode is not "inference".
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import TYPE_CHECKING, Any

from .summary_postprocess import postprocess_summary
from .summarizer import (
    SUMMARY_ACCEPTABLE_MAX_SENTENCES,
    SUMMARY_MIN_USABLE_SENTENCES,
    _extract_session_metadata,
    build_session_trajectory,
    build_trajectory_summary_messages,
)

if TYPE_CHECKING:
    from ..core.llm_client import AsyncLLMClient

logger = logging.getLogger(__name__)

_DISALLOWED_FORMAT_RE = re.compile(
    r"```|\*\*[^*]+\*\*|</?summary\b|^\s{0,3}(#{1,6}\s+|[-*]\s+|\d+\.\s+)",
    re.M,
)
_JSON_LIKE_RE = re.compile(r"^\s*[\[{].*[\]}]\s*$", re.S)
_HARD_RAW_TRACE_MARKER_RE = re.compile(
    r"===\s*TRAJECTORY\s*===|\[Step\b|\btool_calls\b|\btool_results\b|"
    r"\btool_observations\b|\btool_call_id\b|\bfunction_call\b|"
    r"\brole\s*=\s*(?:assistant|user)\b|[\"']role[\"']\s*:\s*[\"'](?:assistant|user)[\"']",
    re.I,
)
_RAW_TRACE_MARKER_RE = _HARD_RAW_TRACE_MARKER_RE
_SOFT_TOOL_NAME_RE = re.compile(r"\b(?:write_file|read_file|exec_command|apply_patch)\b", re.I)
_JSON_PAYLOAD_RE = re.compile(r"[\[{][\s\S]{120,}[\]}]")
_SOFT_TRACE_STRUCTURAL_CLUE_RE = re.compile(
    r"\btool\s+(?:was\s+)?called\b|\btool\s+results?\b|\barguments?\b|"
    r"\bstdout\b|\bstderr\b|\btraceback\b|\bcommand\s+dump\b|"
    r"\bshell\s+command\b|\bexit\s+code\b|\breturncode\b",
    re.I,
)
_ENDING_CONNECTOR_RE = re.compile(
    r"\b(?:and|or|but|as|because|with|for|to|in|on|by|from|of|while|when)\s*$",
    re.I,
)
_DANGLING_PHRASE_RE = re.compile(r"\b(?:as\s+they|such\s+as|including)\s*$", re.I)
_STOPWORDS_FOR_REPETITION = {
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


def _env_truthy(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _count_summary_sentences(summary: str) -> int:
    parts = re.split(r"[.!?]+(?:\s|$)", str(summary or "").strip())
    return len([part for part in parts if part.strip()])


def _summary_sentences(summary: str) -> list[str]:
    return [
        part.strip()
        for part in re.split(r"[.!?]+(?:\s|$)", str(summary or "").strip())
        if part.strip()
    ]


def _normalize_repetition_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def _single_quote_count_without_apostrophes(text: str) -> int:
    without_apostrophes = re.sub(r"(?<=\w)'(?=\w)", "", text)
    return without_apostrophes.count("'")


def _has_incomplete_ending(summary: str) -> bool:
    """Detect likely decoding truncation without treating all prose without periods as fatal."""
    text = str(summary or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if text.count("`") % 2 == 1:
        return True
    if text.count('"') % 2 == 1 or _single_quote_count_without_apostrophes(text) % 2 == 1:
        return True
    if text.count("(") != text.count(")"):
        return True
    if text[-1] in ",:;":
        return True
    if _ENDING_CONNECTOR_RE.search(lowered):
        return True
    if _DANGLING_PHRASE_RE.search(lowered):
        return True
    return False


def _summary_repetition_stats(summary: str) -> dict[str, int]:
    sentences = _summary_sentences(summary)
    normalized_sentences = [_normalize_repetition_text(sentence) for sentence in sentences]
    sentence_counts: dict[str, int] = {}
    for sentence in normalized_sentences:
        if sentence:
            sentence_counts[sentence] = sentence_counts.get(sentence, 0) + 1
    repeated_sentence_count = sum(count - 1 for count in sentence_counts.values() if count > 1)

    prefix_counts: dict[str, int] = {}
    for sentence in normalized_sentences:
        words = sentence.split()
        if len(words) >= 8:
            prefix = " ".join(words[:8])
            prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
    repeated_prefix_count = sum(count - 1 for count in prefix_counts.values() if count > 1)

    high_signal_phrase_count = 0
    phrase_counts: dict[str, int] = {}
    words = _normalize_repetition_text(summary).split()
    for size in (4, 5, 6):
        for idx in range(0, max(0, len(words) - size + 1)):
            phrase_words = words[idx : idx + size]
            content_words = [
                word
                for word in phrase_words
                if word not in _STOPWORDS_FOR_REPETITION and len(word) >= 4
            ]
            if len(content_words) < 2:
                continue
            phrase = " ".join(phrase_words)
            phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1
    if phrase_counts:
        high_signal_phrase_count = max(phrase_counts.values())

    return {
        "repeated_sentence_count": repeated_sentence_count,
        "repeated_prefix_count": repeated_prefix_count,
        "max_high_signal_phrase_count": high_signal_phrase_count,
    }


def _has_repetition_issue(summary: str) -> bool:
    stats = _summary_repetition_stats(summary)
    return (
        stats["repeated_sentence_count"] > 0
        or stats["repeated_prefix_count"] >= 2
        or stats["max_high_signal_phrase_count"] >= 3
    )


def _has_soft_raw_trace_leak(summary: str) -> bool:
    """Reject soft tool names only when they look like copied trace syntax."""
    if not _SOFT_TOOL_NAME_RE.search(summary):
        return False
    if _JSON_PAYLOAD_RE.search(summary):
        return True
    structural_hits = _SOFT_TRACE_STRUCTURAL_CLUE_RE.findall(summary)
    if len(structural_hits) >= 2:
        return True
    sentence_count = _count_summary_sentences(summary)
    if sentence_count > SUMMARY_ACCEPTABLE_MAX_SENTENCES and structural_hits:
        return True
    return False


def _is_small_summary_usable(summary: str) -> bool:
    """Quality gate for online small-model summaries before skill evolution."""
    summary = str(summary or "").strip()
    if not summary:
        return False
    if _RAW_TRACE_MARKER_RE.search(summary):
        return False
    if _has_soft_raw_trace_leak(summary):
        return False
    sentence_count = _count_summary_sentences(summary)
    if sentence_count < SUMMARY_MIN_USABLE_SENTENCES or sentence_count > SUMMARY_ACCEPTABLE_MAX_SENTENCES:
        return False
    if _has_incomplete_ending(summary):
        return False
    if _has_repetition_issue(summary):
        return False
    return not (_DISALLOWED_FORMAT_RE.search(summary) or _JSON_LIKE_RE.search(summary))


class GRPOSummarizer:
    """Inference-time summarizer using a fine-tuned small model."""

    def __init__(
        self,
        llm: AsyncLLMClient,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        postprocess_enabled: bool = False,
    ):
        self._llm = llm
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._postprocess_enabled = postprocess_enabled

    async def summarize_session(self, session: dict[str, Any]) -> str:
        """Generate a summary for a single session using the small model."""
        trajectory = session.get("_trajectory") or build_session_trajectory(session)
        messages = build_trajectory_summary_messages(trajectory)
        try:
            summary = await self._llm.chat(
                messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
            summary = str(summary or "").strip()
            if self._postprocess_enabled:
                summary, metadata = postprocess_summary(summary)
                session["_summary_postprocess"] = metadata
            return summary
        except Exception as e:
            logger.warning(
                "[GRPOSummarizer] small model call failed for session %s: %s",
                session.get("session_id"),
                e,
            )
            return ""


def _summarize_postprocess_enabled(grpo_config: Any | None) -> bool:
    if grpo_config is not None and bool(getattr(grpo_config, "summarize_postprocess_enabled", False)):
        return True
    return _env_truthy("SUMMARIZER_GRPO_POSTPROCESS_ENABLED")


async def summarize_sessions_with_grpo(
    llm: AsyncLLMClient,
    sessions: list[dict],
    grpo_config: Any | None = None,
    strong_llm: AsyncLLMClient | None = None,
) -> list[str]:
    """Summarize sessions using the GRPO-trained small model with fallback.

    If grpo_config.mode == "inference" and a small model client is available,
    uses the small model. Otherwise falls back to the strong model with the same
    trajectory prompt. Small-model outputs that fail the summary quality gate
    also fall back when strong_llm is available.
    """
    if not sessions:
        return []

    for session in sessions:
        _extract_session_metadata(session)
        session["_trajectory"] = build_session_trajectory(session)

    use_small_model = (
        grpo_config is not None
        and getattr(grpo_config, "mode", "off") == "inference"
        and getattr(grpo_config, "model", "")
        and getattr(grpo_config, "base_url", "")
    )

    if use_small_model:
        postprocess_enabled = _summarize_postprocess_enabled(grpo_config)
        summarizer = GRPOSummarizer(llm, postprocess_enabled=postprocess_enabled)
        summaries = await asyncio.gather(
            *[summarizer.summarize_session(s) for s in sessions],
            return_exceptions=True,
        )
    else:
        if strong_llm is None:
            strong_llm = llm
        summarizer = GRPOSummarizer(strong_llm)
        summaries = await asyncio.gather(
            *[summarizer.summarize_session(s) for s in sessions],
            return_exceptions=True,
        )

    result: list[str] = []
    fallback_count = 0
    for session, summary in zip(sessions, summaries):
        if isinstance(summary, BaseException):
            logger.warning(
                "[Summarizer] exception for session %s: %s",
                session.get("session_id"),
                summary,
            )
            summary = ""
        summary = str(summary or "").strip()
        if use_small_model and not _is_small_summary_usable(summary) and strong_llm is not None:
            logger.warning(
                "[Summarizer] small-model summary failed quality gate for session %s; falling back",
                session.get("session_id"),
            )
            try:
                summary = await GRPOSummarizer(strong_llm).summarize_session(session)
                fallback_count += 1
            except Exception as e:
                logger.warning(
                    "[Summarizer] strong-model fallback failed for session %s: %s",
                    session.get("session_id"),
                    e,
                )
                summary = ""
        session["_summary"] = summary
        result.append(summary)

    logger.info(
        "[Summarizer] summarized %d sessions (small_model=%s, fallbacks=%d)",
        len(result),
        use_small_model,
        fallback_count,
    )
    return result
