"""Deterministic postprocessing for small-model summaries.

The helper is intentionally conservative: it keeps the clean prefix of a
generated summary and never repairs content by regeneration.
"""

from __future__ import annotations

import re
from typing import Any

JUNK_MARKER_RE = re.compile(r"\bporno\w*\b", re.I)
CONNECTOR_END_RE = re.compile(
    r"\b(?:and|or|but|as|because|with|for|to|in|on|by|from|of|while|when|including)\s*$",
    re.I,
)
DANGLING_PHRASE_RE = re.compile(
    r"\b(?:as\s+they|such\s+as|including|the\s+main\s+lesson\s+learned\s+is)\s*$",
    re.I,
)


def _normalize_repetition_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower())).strip()


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for match in re.finditer(r"[^.!?]+(?:[.!?]+|$)", text):
        raw = match.group(0)
        if not raw.strip():
            continue
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        start = match.start() + leading
        end = match.end() - trailing
        if start < end:
            spans.append((start, end, text[start:end]))
    return spans


def _first_repetition_cut(text: str) -> tuple[int | None, dict[str, Any] | None]:
    seen_sentences: dict[str, int] = {}
    seen_prefixes: dict[str, int] = {}
    for start, _end, sentence in _sentence_spans(text):
        normalized = _normalize_repetition_text(sentence)
        if normalized and normalized in seen_sentences:
            return start, {
                "reason": "repeated_sentence",
                "excerpt": re.sub(r"\s+", " ", sentence).strip()[:160],
            }
        if normalized:
            seen_sentences[normalized] = start

        words = normalized.split()
        if len(words) >= 8:
            prefix = " ".join(words[:8])
            if prefix in seen_prefixes:
                return start, {
                    "reason": "repeated_prefix",
                    "excerpt": re.sub(r"\s+", " ", sentence).strip()[:160],
                }
            seen_prefixes[prefix] = start
    return None, None


def _first_junk_cut(text: str) -> tuple[int | None, dict[str, Any] | None]:
    match = JUNK_MARKER_RE.search(text)
    if not match:
        return None, None
    return match.start(), {"reason": "junk_marker", "marker": match.group(0)}


def _last_sentence_boundary_before(text: str, end: int) -> int:
    boundaries = list(re.finditer(r"[.!?]+(?:[\"')\]]*)\s*", text[: max(0, end)]))
    return boundaries[-1].end() if boundaries else 0


def _cut_to_clean_boundary(text: str, issue_start: int) -> str:
    boundary = _last_sentence_boundary_before(text, issue_start)
    if boundary > 0:
        return text[:boundary].rstrip()
    return text[: max(0, issue_start)].rstrip()


def _trim_incomplete_tail(text: str) -> tuple[str, list[str]]:
    actions: list[str] = []
    text = str(text or "").strip()
    while text:
        before = text
        if text.count("`") % 2 == 1:
            text = _cut_to_clean_boundary(text, text.rfind("`"))
            actions.append("trim_open_backtick")
        elif text[-1] in ",:;":
            text = _cut_to_clean_boundary(text, len(text) - 1)
            actions.append("trim_hanging_punctuation")
        else:
            connector = CONNECTOR_END_RE.search(text)
            dangling = DANGLING_PHRASE_RE.search(text)
            if dangling:
                text = _cut_to_clean_boundary(text, dangling.start())
                actions.append("trim_incomplete_clause")
            elif connector:
                text = _cut_to_clean_boundary(text, connector.start())
                actions.append("trim_connector_ending")
        text = text.strip()
        if text == before:
            break
    return text, actions


def postprocess_summary(summary: str) -> tuple[str, dict[str, Any]]:
    """Cut deterministic junk/repetition tails and trim incomplete endings.

    Returns ``(summary, metadata)``. Metadata includes the required stable keys:
    ``changed``, ``actions``, ``original_chars``, and ``final_chars``.
    """
    original = str(summary or "").strip()
    candidates: list[dict[str, Any]] = []

    junk_pos, junk = _first_junk_cut(original)
    if junk_pos is not None and junk is not None:
        candidates.append({"position": junk_pos, **junk})

    repeat_pos, repeat = _first_repetition_cut(original)
    if repeat_pos is not None and repeat is not None:
        candidates.append({"position": repeat_pos, **repeat})

    cut = min(candidates, key=lambda item: int(item["position"])) if candidates else None
    text = original[: int(cut["position"])].rstrip() if cut else original
    trim_text, trim_actions = _trim_incomplete_tail(text)

    actions: list[str] = []
    if cut:
        actions.append(f"cut_{cut['reason']}")
    actions.extend(trim_actions)

    return trim_text, {
        "changed": trim_text != original,
        "actions": actions,
        "original_chars": len(original),
        "final_chars": len(trim_text),
        "cut": cut,
        "trim_actions": trim_actions,
    }
