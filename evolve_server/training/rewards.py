"""Reward computation for GRPO-based summarizer training.

Reward signals:
1. dense_proxy  -- keyword/phrase overlap between summary and trajectory
2. reference    -- lexical overlap with teacher gold summary
3. structure    -- coverage of required summary dimensions + output format
4. session_judge / skill_verifier -- downstream sparse signals for other stages
"""

from __future__ import annotations

import re
from typing import Any

from ..pipeline.summarizer import (
    SUMMARY_ACCEPTABLE_MAX_SENTENCES,
    SUMMARY_IDEAL_MAX_SENTENCES,
    SUMMARY_IDEAL_MIN_SENTENCES,
    SUMMARY_MIN_USABLE_SENTENCES,
)
from ..pipeline.grpo_summarizer import (  # noqa: E402
    _has_incomplete_ending,
    _summary_repetition_stats,
)

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "need",
        "dare",
        "ought",
        "used",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "just",
        "don",
        "now",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "and",
        "but",
        "or",
        "if",
        "while",
        "about",
        "also",
    }
)

_TOOL_NAMES = frozenset(
    {
        "read",
        "write",
        "edit",
        "bash",
        "glob",
        "grep",
        "ls",
        "notebook",
        "replace",
        "find",
        "diff",
        "mcp",
    }
)

_SKILL_VALUE_CLAIM_RE = re.compile(
    r"\b(?:skill|skills|dogfood|yuanbao|python_coding|guidance)\b[^.!?]{0,120}"
    r"\b(?:effective|helpful|useful|relevant|guided|guidance|provided\s+necessary|"
    r"necessary\s+(?:functions|context|guidance)|crucial|important|worked\s+seamlessly)\b",
    re.IGNORECASE,
)
_SUPPORTED_SKILL_VALUE_RE = re.compile(
    r"\b(?:skill|skills|dogfood|yuanbao|python_coding|guidance)\b[^.!?]{0,120}"
    r"\b(?:effective|helpful|useful|relevant|guided|provided\s+necessary|crucial|important)\b",
    re.IGNORECASE,
)
_GENERIC_TEMPLATE_PATTERNS = (
    "provided necessary guidance",
    "necessary functions and guidelines",
    "adhered to best practices",
    "could have been smoother",
    "session could have been smoother",
    "no further improvements were needed",
    "completed satisfactorily",
    "worked seamlessly",
    "guiding the agent",
    "potential improvements",
    "handled it effectively",
)
_CONCRETE_TOKEN_RE = re.compile(
    r"\b(?:python3\s+test_[\w.-]+\.py|[a-zA-Z0-9_.-]+\.(?:py|json|yaml|yml|toml|txt|md)|"
    r"test_[a-zA-Z0-9_]+|[a-zA-Z_][a-zA-Z0-9_]{2,}\(\)|[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+)\b"
)


def _tokenize_for_reward(text: str) -> set[str]:
    """Extract content-bearing tokens from text."""
    text = text.lower()
    tokens = set(re.findall(r"[a-z][a-z0-9_-]{2,}", text))
    tokens -= _STOP_WORDS
    tokens -= _TOOL_NAMES
    return tokens


def extract_completion_text(completion: Any) -> str:
    """Normalize TRL completion payloads to assistant text."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, dict):
        content = completion.get("content", "")
        if isinstance(content, list):
            return "\n".join(extract_completion_text(item) for item in content).strip()
        return str(content or "").strip()
    if isinstance(completion, list):
        parts = [extract_completion_text(item) for item in completion]
        return "\n".join(part for part in parts if part).strip()
    return str(completion).strip()


def compute_reference_reward(summary: str, gold_summary: str) -> float:
    """Compute F1-style lexical overlap against a reference summary."""
    summ_tokens = _tokenize_for_reward(summary)
    gold_tokens = _tokenize_for_reward(gold_summary)

    if not gold_tokens:
        return 0.0
    if not summ_tokens:
        return 0.0

    overlap = summ_tokens & gold_tokens
    recall = len(overlap) / len(gold_tokens)
    precision = len(overlap) / len(summ_tokens)

    if recall + precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)


def _count_sentences(text: str) -> int:
    """Count natural-language sentences with a lightweight heuristic."""
    parts = re.split(r"[.!?]+(?:\s|$)", str(text or "").strip())
    return len([part for part in parts if part.strip()])


def compute_summary_format_reward(summary: str) -> float:
    """Reward target length and plain-text output constraints."""
    summary = str(summary or "").strip()
    if not summary:
        return 0.0

    sentence_count = _count_sentences(summary)
    if SUMMARY_IDEAL_MIN_SENTENCES <= sentence_count <= SUMMARY_IDEAL_MAX_SENTENCES:
        length_score = 1.0
    elif SUMMARY_IDEAL_MAX_SENTENCES < sentence_count <= SUMMARY_ACCEPTABLE_MAX_SENTENCES:
        length_score = 0.85
    elif sentence_count < SUMMARY_IDEAL_MIN_SENTENCES:
        length_score = max(0.0, sentence_count / float(SUMMARY_IDEAL_MIN_SENTENCES))
        if sentence_count < SUMMARY_MIN_USABLE_SENTENCES:
            length_score *= 0.7
    else:
        length_score = max(
            0.0,
            1.0 - (sentence_count - SUMMARY_ACCEPTABLE_MAX_SENTENCES) / float(SUMMARY_ACCEPTABLE_MAX_SENTENCES),
        )

    lower = summary.lower()
    plain_text_score = 1.0
    if "```" in summary:
        plain_text_score -= 0.4
    if (summary.startswith("{") and summary.endswith("}")) or (summary.startswith("[") and summary.endswith("]")):
        plain_text_score -= 0.4
    if re.search(r"(?m)^\s{0,3}(#{1,6}\s+|[-*]\s+|\d+\.\s+)", summary):
        plain_text_score -= 0.2
    if "<summary" in lower or "</summary" in lower:
        plain_text_score -= 0.2

    return max(0.0, min(1.0, 0.65 * length_score + 0.35 * plain_text_score))


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in text for pattern in patterns)


def _trajectory_has_skills(trajectory: str) -> bool:
    return bool(re.search(r"(read_skills|modified_skills|injected|skill_name)", trajectory, re.IGNORECASE))


def _trajectory_has_tools(trajectory: str) -> bool:
    return bool(re.search(r"(^|\n)\s*Tools:|[a-zA-Z_][a-zA-Z0-9_]*\(", trajectory))


def _trajectory_has_errors(trajectory: str) -> bool:
    return _contains_any(
        trajectory.lower(),
        ("error", "failed", "failure", "exception", "traceback", "✗", "⚠"),
    )


def compute_structural_summary_reward(summary: str, trajectory: str) -> float:
    """Reward coverage of the prompt-required summary dimensions."""
    summary_lower = str(summary or "").lower()
    trajectory_text = str(trajectory or "")
    if not summary_lower.strip():
        return 0.0

    checks: list[float] = []
    checks.append(
        1.0
        if _contains_any(summary_lower, ("goal", "task", "user wanted", "objective", "request"))
        else 0.0
    )
    checks.append(
        1.0
        if _contains_any(
            summary_lower,
            ("trajectory", "step", "sequence", "path", "first", "then", "after", "attempted"),
        )
        else 0.0
    )

    if _trajectory_has_skills(trajectory_text):
        checks.append(
            1.0
            if _contains_any(summary_lower, ("skill", "read_skills", "injected", "modified", "guidance"))
            else 0.0
        )
    else:
        checks.append(1.0 if _contains_any(summary_lower, ("no skill", "no skills", "skill")) else 0.8)

    checks.append(
        1.0
        if _contains_any(
            summary_lower,
            ("turning point", "critical", "error", "failed", "success", "worked", "switched", "because"),
        )
        else 0.0
    )

    if _trajectory_has_tools(trajectory_text):
        checks.append(1.0 if _contains_any(summary_lower, ("tool", "command", "terminal", "file", "search")) else 0.0)
    else:
        checks.append(0.8)

    outcome_terms = ("outcome", "result", "final", "completed", "incomplete", "quality", "success", "failed")
    if _trajectory_has_errors(trajectory_text):
        checks.append(1.0 if _contains_any(summary_lower, outcome_terms + ("error", "failure")) else 0.0)
    else:
        checks.append(1.0 if _contains_any(summary_lower, outcome_terms) else 0.0)

    coverage_score = sum(checks) / len(checks)
    format_score = compute_summary_format_reward(summary)
    return max(0.0, min(1.0, 0.65 * coverage_score + 0.35 * format_score))


def compute_dense_proxy_reward(
    summary: str,
    trajectory: str,
) -> float:
    """Compute keyword overlap between summary and trajectory.

    Returns a float in [0, 1] measuring how many content-bearing tokens
    from the trajectory appear in the summary. Uses F1-style harmonic mean
    of precision and recall over trajectory tokens.
    """
    traj_tokens = _tokenize_for_reward(trajectory)
    summ_tokens = _tokenize_for_reward(summary)

    if not traj_tokens:
        return 0.0
    if not summ_tokens:
        return 0.0

    overlap = traj_tokens & summ_tokens
    recall = len(overlap) / len(traj_tokens)
    precision = len(overlap) / len(summ_tokens)

    if recall + precision == 0:
        return 0.0
    f1 = 2 * recall * precision / (recall + precision)

    skill_bonus = min(0.15, _count_skill_mentions(summary, trajectory) * 0.05)

    return min(1.0, f1 * 0.85 + skill_bonus)


def _count_skill_mentions(summary: str, trajectory: str) -> int:
    """Count distinct skill names mentioned in both summary and trajectory."""
    skill_pattern = re.compile(
        r"(?:skill_name|read_skills|modified_skills|injected)[=:\"]\s*[\[\"']?([a-zA-Z0-9_-]+)"
    )
    traj_skills = set(skill_pattern.findall(trajectory.lower()))

    summary_lower = summary.lower()
    return sum(1 for s in traj_skills if s in summary_lower)


def _extract_concrete_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _CONCRETE_TOKEN_RE.finditer(str(text or "")):
        token = re.sub(r"\s+", " ", match.group(0).lower()).strip()
        if token:
            tokens.add(token[:-2] if token.endswith("()") else token)
    return tokens


def _unsupported_skill_claim_flag(summary: str, trajectory: str, gold_summary: str) -> bool:
    """Flag value judgments about skill usefulness that are not supported by gold."""
    summary_text = str(summary or "")
    if not _SKILL_VALUE_CLAIM_RE.search(summary_text):
        return False

    gold_text = str(gold_summary or "")
    if summary_text.strip().lower() == gold_text.strip().lower():
        return False
    trajectory_text = str(trajectory or "")
    if _SUPPORTED_SKILL_VALUE_RE.search(gold_text):
        return False
    if re.search(r"\bmodified_skills\b", trajectory_text, re.IGNORECASE) and _SUPPORTED_SKILL_VALUE_RE.search(
        trajectory_text
    ):
        return False
    return True


def _contradiction_flag(summary: str) -> bool:
    lower = str(summary or "").lower()
    skill_value = bool(re.search(r"\bskills?\b[^.!?]{0,80}\b(?:effective|helpful|useful|relevant)\b", lower))
    skill_irrelevant = bool(
        re.search(r"\bskills?\b[^.!?]{0,100}\b(?:irrelevant|unnecessary|not directly used|had no impact)\b", lower)
    )
    if skill_value and skill_irrelevant:
        return True

    no_issue = bool(re.search(r"\b(?:no issues|no errors|no failures|without issues|without errors)\b", lower))
    explicit_failure = bool(
        re.search(r"\b(?:initial|first|earlier|previous|then|but|however)\b[^.!?]{0,80}"
                  r"\b(?:failed|failure|assertion error|incorrect|mismatch)\b", lower)
    )
    if no_issue and explicit_failure:
        return True

    no_check = bool(re.search(r"\b(?:no explicit check|lack of post-patch testing|without testing)\b", lower))
    passed_tests = bool(re.search(r"\b(?:tests? passed|all tests passing|verified by running|ran the tests)\b", lower))
    if no_check and passed_tests:
        return True

    no_tools = bool(re.search(r"\b(?:no tools|used no tools)\b", lower))
    tool_mentions = bool(re.search(r"\b(?:terminal|patch|write_file|read_file|tool)\b", lower))
    return no_tools and tool_mentions


def _generic_template_score(summary: str) -> float:
    lower = str(summary or "").lower()
    hits = sum(1 for phrase in _GENERIC_TEMPLATE_PATTERNS if phrase in lower)
    if hits <= 0:
        return 0.0
    return min(0.20, 0.08 + 0.04 * (hits - 1))


def _missing_concrete_evidence_flag(summary: str, trajectory: str, gold_summary: str) -> bool:
    reference_tokens = _extract_concrete_tokens(trajectory) | _extract_concrete_tokens(gold_summary)
    if not reference_tokens:
        return False
    summary_tokens = _extract_concrete_tokens(summary)
    if not summary_tokens:
        return True
    return not bool(summary_tokens & reference_tokens)


def compute_quality_penalties(summary: str, trajectory: str, gold_summary: str) -> dict[str, dict[str, Any]]:
    """Return deterministic, explainable quality penalties for GRPO reward shaping."""
    repetition_stats = _summary_repetition_stats(summary)
    repetition_flag = (
        repetition_stats["repeated_sentence_count"] > 0
        or repetition_stats["repeated_prefix_count"] >= 2
        or repetition_stats["max_high_signal_phrase_count"] >= 3
    )
    incomplete_ending_flag = _has_incomplete_ending(summary)
    unsupported_skill_flag = _unsupported_skill_claim_flag(summary, trajectory, gold_summary)
    contradiction = _contradiction_flag(summary)
    generic_score = _generic_template_score(summary)
    missing_concrete = _missing_concrete_evidence_flag(summary, trajectory, gold_summary)

    return {
        "repetition": {
            "flag": repetition_flag,
            "score": 0.20 if repetition_flag else 0.0,
            "details": repetition_stats,
        },
        "incomplete_ending": {
            "flag": incomplete_ending_flag,
            "score": 0.25 if incomplete_ending_flag else 0.0,
        },
        "unsupported_skill_claim": {
            "flag": unsupported_skill_flag,
            "score": 0.25 if unsupported_skill_flag else 0.0,
        },
        "contradiction": {
            "flag": contradiction,
            "score": 0.15 if contradiction else 0.0,
        },
        "generic_template": {
            "flag": generic_score > 0.0,
            "score": generic_score,
        },
        "missing_concrete_evidence": {
            "flag": missing_concrete,
            "score": 0.20 if missing_concrete else 0.0,
            "details": {
                "summary_tokens": sorted(_extract_concrete_tokens(summary)),
                "reference_tokens": sorted(
                    _extract_concrete_tokens(trajectory) | _extract_concrete_tokens(gold_summary)
                ),
            },
        },
    }


def compute_quality_penalty_score(summary: str, trajectory: str, gold_summary: str) -> float:
    penalties = compute_quality_penalties(summary, trajectory, gold_summary)
    return max(0.0, min(1.0, sum(float(item["score"]) for item in penalties.values())))


def compute_grpo_reward_components(
    summary: str,
    trajectory: str,
    gold_summary: str,
    weights: dict[str, float] | None = None,
    quality_penalty_weight: float = 0.0,
) -> dict[str, Any]:
    """Compute base reward, quality penalties, and final shaped reward."""
    if weights is None:
        weights = {"dense_proxy": 0.20, "reference": 0.60, "structure": 0.20}

    dense_weight = max(0.0, float(weights.get("dense_proxy", 0.0)))
    reference_weight = max(0.0, float(weights.get("reference", 0.0)))
    structure_weight = max(0.0, float(weights.get("structure", 0.0)))
    total_weight = dense_weight + reference_weight + structure_weight
    if total_weight <= 0:
        base_reward = 0.0
        dense = reference = structure = 0.0
    else:
        dense = compute_dense_proxy_reward(summary, trajectory)
        reference = compute_reference_reward(summary, gold_summary)
        structure = compute_structural_summary_reward(summary, trajectory)
        base_reward = (
            dense_weight * dense
            + reference_weight * reference
            + structure_weight * structure
        ) / total_weight

    quality_penalty_weight = max(0.0, float(quality_penalty_weight))
    penalties = compute_quality_penalties(summary, trajectory, gold_summary)
    quality_penalty_score = max(0.0, min(1.0, sum(float(item["score"]) for item in penalties.values())))
    final_reward = max(0.0, min(1.0, base_reward - quality_penalty_weight * quality_penalty_score))
    return {
        "dense_proxy": dense,
        "reference": reference,
        "structure": structure,
        "base_reward": max(0.0, min(1.0, base_reward)),
        "quality_penalties": penalties,
        "quality_penalty_score": quality_penalty_score,
        "quality_penalty_weight": quality_penalty_weight,
        "final_reward": final_reward,
        "final_reward_delta": final_reward - max(0.0, min(1.0, base_reward)),
    }


def compute_grpo_summary_reward(
    summary: str,
    trajectory: str,
    gold_summary: str,
    weights: dict[str, float] | None = None,
    quality_penalty_weight: float = 0.0,
) -> float:
    """Compute the online GRPO reward for one generated summary.

    The reward is intentionally limited to fields present in the gold JSONL
    record so it can be computed during GRPO without running downstream judge
    or verifier stages.
    """
    return float(
        compute_grpo_reward_components(
            summary,
            trajectory,
            gold_summary,
            weights=weights,
            quality_penalty_weight=quality_penalty_weight,
        )["final_reward"]
    )


def compute_session_judge_reward(session: dict[str, Any]) -> float:
    """Extract the session_judge overall_score as a reward.

    Returns 0.5 (neutral) if judge score is not yet available.
    """
    judge_scores = session.get("_judge_scores")
    if not isinstance(judge_scores, dict):
        return 0.5
    overall = judge_scores.get("overall_score")
    if isinstance(overall, (int, float)) and not isinstance(overall, bool):
        return max(0.0, min(1.0, float(overall)))
    return 0.5


def compute_skill_verifier_reward(verification: dict[str, Any] | None) -> float:
    """Extract skill verifier accept/reject as a reward.

    Returns:
      +1.0 if accepted
      -0.5 if rejected
       0.0 if verifier not run or disabled
    """
    if not verification or not isinstance(verification, dict):
        return 0.0
    if not verification.get("enabled"):
        return 0.0
    if verification.get("accepted"):
        return 1.0
    return -0.5


def compute_combined_reward(
    summary: str,
    trajectory: str,
    session: dict[str, Any],
    verification: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute the weighted combination of all three reward signals."""
    if weights is None:
        weights = {"dense_proxy": 0.50, "session_judge": 0.30, "skill_verifier": 0.20}

    dense = compute_dense_proxy_reward(summary, trajectory)
    judge = compute_session_judge_reward(session)
    verifier = compute_skill_verifier_reward(verification)

    # Normalize verifier from [-0.5, 1.0] to [0, 1]
    verifier_normalized = (verifier + 0.5) / 1.5

    return (
        weights["dense_proxy"] * dense
        + weights["session_judge"] * judge
        + weights["skill_verifier"] * verifier_normalized
    )
