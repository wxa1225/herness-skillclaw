"""Read-only task-episode planning for summarizer data audits."""

from __future__ import annotations

import json
import hashlib
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from statistics import mean
from typing import Any

from ..pipeline.summarizer import build_session_trajectory
from .segments import SEGMENT_TRAJECTORY_UNIT, split_session_by_user_task

EPISODE_TRAJECTORY_UNIT = "task_episode_v1"
EPISODE_CANDIDATE_POLICY_VERSION = "episode_candidate_policy_v3"

_CONTINUATION_RE = re.compile(
    r"^(now|then|also|next|continue|modify|update|fix|debug|refactor|"
    r"improve|add|change|handle|test|run|rerun|extend|adjust|please)\b",
    re.I,
)
_INDEPENDENT_TASK_RE = re.compile(r"^(create|write|build|generate|make)\b", re.I)
_TOKEN_RE = re.compile(r"\w+|[^\s\w]")
_FINAL_OUTCOME_RE = re.compile(
    r"\boutcome\s*[:=]\s*(?:success|partial_success|failed_blocked)\b",
    re.I,
)
_FINAL_CHANGED_FILES_RE = re.compile(
    r"\b(?:files?[_\s-]*(?:changed|modified|created|updated)|"
    r"changed[_\s-]*files|modified[_\s-]*files|created[_\s-]*files)\s*[:=]",
    re.I,
)
_FINAL_BLOCKER_STATUS_RE = re.compile(
    r"\b(?:blockers?|blocked)\s*[:=]|\bno\s+blockers?\b",
    re.I,
)
_FINAL_STOP_TOKEN_RE = re.compile(
    r"(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>|</s>)\s*$",
    re.I,
)
_TASK_COMPLETION_RE = re.compile(
    r"\b(?:completed|complete|done|successfully|passed|fixed|created|implemented|verified)\b"
    r"|\boutcome\s*[:=]\s*(?:success|partial_success|failed_blocked|failed|blocked)\b",
    re.I,
)
_NEXT_STEP_RE = re.compile(
    r"\b(?:next,\s*let'?s|let'?s\s+(?:proceed|create|run|verify|fix)|"
    r"i\s+(?:will|would)\s+(?:now\s+)?(?:create|run|verify|fix|proceed)|"
    r"i'?ll\s+(?:now\s+)?(?:create|run|verify|fix|proceed)|"
    r"next\s+(?:step|i\s+will)|still\s+need|remaining|not\s+yet|in\s+progress)\b",
    re.I,
)
_VERIFICATION_COMMAND_RE = re.compile(
    r"\bverification[_\s-]*commands?\s*[:=]|"
    r"\b(?:pytest|unittest|python3?\s+[^;&|]*test|npm\s+test|pnpm\s+test|yarn\s+test|"
    r"go\s+test|cargo\s+test|mvn\s+test|gradle\s+test|make\s+test|"
    r"verification\s+command|verified\s+with|ran\s+tests?)\b",
    re.I,
)
_VERIFICATION_OUTPUT_RE = re.compile(
    r"\bverification[_\s-]*(?:output|stdout[_\s-]*stderr)\s*[:=]|"
    r"\b(?:exit_code|stdout|stderr|passed|failed|failures?|errors?|traceback|output|verification\s+output)\b",
    re.I,
)


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _preview_text(value: Any, limit: int = 220) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _record_session_id(record: dict[str, Any]) -> str:
    return _clean_text(record.get("session_id") or record.get("id"))


def _turn_user_text(turn: dict[str, Any]) -> str:
    return _clean_text(
        turn.get("prompt_text")
        or turn.get("instruction")
        or turn.get("prompt")
        or turn.get("user")
    )


def _looks_like_tool_call_payload(value: Any) -> bool:
    text = str(value or "").strip()
    if not (text.startswith("[") or text.startswith("{")):
        return False
    return '"function"' in text and '"arguments"' in text


def _turn_response_text(turn: dict[str, Any]) -> str:
    for key in ("response_text", "response", "assistant", "output"):
        value = turn.get(key)
        if not value:
            continue
        if key == "response" and turn.get("tool_calls") and _looks_like_tool_call_payload(value):
            return ""
        return _clean_text(value)
    return ""


def _parse_tool_arguments(value: Any) -> dict[str, Any]:
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _tool_infos(turn: dict[str, Any]) -> list[dict[str, Any]]:
    infos: list[dict[str, Any]] = []
    for tool_call in turn.get("tool_calls") or []:
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
        name = _clean_text(function.get("name") or "unknown")
        args = _parse_tool_arguments(function.get("arguments"))
        path = _clean_text(args.get("path") or args.get("file_path") or args.get("filename"))
        command = _clean_text(args.get("command"))
        content = args.get("content") if isinstance(args.get("content"), str) else ""
        infos.append(
            {
                "name": name,
                "path": path,
                "command": command,
                "content_chars": len(content),
            }
        )
    return infos


def _turn_tool_result_text(turn: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("tool_results", "tool_observations", "tool_errors"):
        for item in turn.get(key) or []:
            if isinstance(item, dict):
                parts.append(_clean_text(item.get("content")))
                parts.append(_clean_text(item.get("command")))
                parts.append(_clean_text(item.get("error_type")))
            else:
                parts.append(_clean_text(item))
    return " ".join(part for part in parts if part)


def _last_visible_response_text(turns: list[dict[str, Any]]) -> str:
    for turn in reversed(turns):
        response = _turn_response_text(turn)
        if response:
            return response
    return ""


def _strip_final_stop_tokens(text: str) -> str:
    cleaned = str(text or "").strip()
    while True:
        stripped = _FINAL_STOP_TOKEN_RE.sub("", cleaned).strip()
        if stripped == cleaned:
            return cleaned
        cleaned = stripped


def _completion_evidence_flags(turns: list[dict[str, Any]], tool_infos: list[dict[str, Any]]) -> dict[str, bool]:
    response_texts = [_turn_response_text(turn) for turn in turns]
    final_response = _strip_final_stop_tokens(_last_visible_response_text(turns))
    all_response_text = " ".join(text for text in response_texts if text)
    tool_result_text = " ".join(_turn_tool_result_text(turn) for turn in turns)
    terminal_commands = [
        info["command"]
        for info in tool_infos
        if info.get("name") == "terminal" and info.get("command")
    ]

    verification_command_visible = bool(terminal_commands) or bool(
        _VERIFICATION_COMMAND_RE.search(all_response_text)
    )
    verification_output_visible = bool(
        terminal_commands and _VERIFICATION_OUTPUT_RE.search(tool_result_text)
    ) or bool(_VERIFICATION_OUTPUT_RE.search(all_response_text))
    final_outcome_schema_visible = bool(_FINAL_OUTCOME_RE.search(final_response))
    final_changed_files_visible = bool(_FINAL_CHANGED_FILES_RE.search(final_response))
    final_blocker_status_visible = bool(_FINAL_BLOCKER_STATUS_RE.search(final_response))
    final_report_complete = (
        final_outcome_schema_visible
        and final_changed_files_visible
        and final_blocker_status_visible
    )
    final_outcome_visible = final_outcome_schema_visible
    task_completion_visible = bool(_TASK_COMPLETION_RE.search(final_response))
    unfinished_final_response = bool(_NEXT_STEP_RE.search(final_response)) and not (
        final_report_complete and task_completion_visible
    )
    completion_evidence_ready = (
        final_report_complete
        and verification_command_visible
        and verification_output_visible
        and task_completion_visible
        and not unfinished_final_response
    )
    return {
        "final_outcome_visible": final_outcome_visible,
        "final_outcome_schema_visible": final_outcome_schema_visible,
        "final_changed_files_visible": final_changed_files_visible,
        "final_blocker_status_visible": final_blocker_status_visible,
        "final_report_complete": final_report_complete,
        "verification_command_visible": verification_command_visible,
        "verification_output_visible": verification_output_visible,
        "task_completion_visible": task_completion_visible,
        "unfinished_final_response": unfinished_final_response,
        "completion_evidence_ready": completion_evidence_ready,
    }


def _has_skill_evidence(turn: dict[str, Any]) -> bool:
    return any(turn.get(key) for key in ("read_skills", "modified_skills", "injected_skills"))


def _has_tool_result_or_error(turn: dict[str, Any]) -> bool:
    return any(turn.get(key) for key in ("tool_results", "tool_observations", "tool_errors"))


def _approx_token_count(text: str) -> int:
    return len(_TOKEN_RE.findall(text or ""))


def _numeric_stats(values: list[int | float]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "avg": 0.0, "p50": 0, "p90": 0, "p95": 0, "max": 0}
    sorted_values = sorted(values)

    def percentile(p: float) -> float | int:
        if len(sorted_values) == 1:
            return sorted_values[0]
        k = (len(sorted_values) - 1) * p
        lo = math.floor(k)
        hi = math.ceil(k)
        if lo == hi:
            return sorted_values[lo]
        return sorted_values[lo] * (hi - k) + sorted_values[hi] * (k - lo)

    return {
        "min": sorted_values[0],
        "avg": round(mean(sorted_values), 2),
        "p50": round(percentile(0.50), 2),
        "p90": round(percentile(0.90), 2),
        "p95": round(percentile(0.95), 2),
        "max": sorted_values[-1],
    }


def _is_continuation_prompt(prompt: str) -> bool:
    prompt = str(prompt or "").strip()
    return bool(_CONTINUATION_RE.search(prompt)) and not bool(_INDEPENDENT_TASK_RE.search(prompt))


def _is_independent_task_prompt(prompt: str) -> bool:
    return bool(_INDEPENDENT_TASK_RE.search(str(prompt or "").strip()))


def _segment_prompt(segment: dict[str, Any]) -> str:
    metadata = segment.get("metadata") if isinstance(segment.get("metadata"), dict) else {}
    prompt = _clean_text(metadata.get("segment_user_prompt"))
    if prompt:
        return prompt
    turns = segment.get("turns") if isinstance(segment.get("turns"), list) else []
    return _turn_user_text(turns[0]) if turns else ""


def _segment_feature(
    segment: dict[str, Any],
    *,
    min_review_chars: int,
    min_filter_chars: int,
) -> dict[str, Any]:
    turns = segment.get("turns") if isinstance(segment.get("turns"), list) else []
    trajectory = build_session_trajectory(segment)
    tool_infos = [info for turn in turns for info in _tool_infos(turn)]
    tool_names = [info["name"] for info in tool_infos if info["name"]]
    artifact_paths = [info["path"] for info in tool_infos if info["path"]]
    prompt = _segment_prompt(segment)
    visible_agent = any(_turn_response_text(turn) for turn in turns)
    raw_response_tool_payload = any(
        _looks_like_tool_call_payload(turn.get("response")) for turn in turns if turn.get("response")
    )
    has_tool_calls = bool(tool_names)
    has_tool_result_or_error = any(_has_tool_result_or_error(turn) for turn in turns)
    has_skill_evidence = any(_has_skill_evidence(turn) for turn in turns)
    completion_flags = _completion_evidence_flags(turns, tool_infos)
    only_write_file = has_tool_calls and set(tool_names) == {"write_file"}
    trajectory_chars = len(trajectory)
    token_estimate = _approx_token_count(trajectory)

    evidence_score = 0
    evidence_score += 2 if has_tool_calls else 0
    evidence_score += 2 if visible_agent else 0
    evidence_score += 2 if any(name != "write_file" for name in tool_names) else 0
    evidence_score += 2 if has_tool_result_or_error else 0
    evidence_score += 2 if has_skill_evidence else 0
    evidence_score += 1 if len(turns) >= 2 else 0
    evidence_score += 1 if trajectory_chars >= min_review_chars else 0
    evidence_score += 1 if trajectory_chars >= 900 else 0
    evidence_band = "thin" if evidence_score <= 3 else ("usable" if evidence_score <= 5 else "rich")

    evidence_flags = {
        "single_turn": len(turns) == 1,
        "short_trajectory": trajectory_chars < min_review_chars,
        "very_short_trajectory": trajectory_chars < min_filter_chars,
        "has_tool_calls": has_tool_calls,
        "has_visible_agent": visible_agent,
        "has_tool_result_or_error": has_tool_result_or_error,
        "has_skill_evidence": has_skill_evidence,
        "only_write_file": only_write_file,
        "raw_response_tool_payload": raw_response_tool_payload,
        "thin_evidence": evidence_band == "thin",
        **completion_flags,
    }

    review_reason: list[str] = []
    if evidence_flags["thin_evidence"]:
        review_reason.append("thin_evidence")
    if evidence_flags["short_trajectory"]:
        review_reason.append("short_trajectory")
    if not visible_agent:
        review_reason.append("no_visible_agent")
    if not has_tool_calls:
        review_reason.append("no_tool_calls")
    if only_write_file and not visible_agent:
        review_reason.append("write_file_only_without_agent_context")
    if has_tool_calls:
        if not completion_flags["final_outcome_schema_visible"]:
            review_reason.append("missing_final_outcome_schema")
            review_reason.append("missing_final_outcome")
        elif not completion_flags["final_report_complete"]:
            review_reason.append("incomplete_final_report")
            if not completion_flags["final_changed_files_visible"]:
                review_reason.append("missing_changed_files_summary")
            if not completion_flags["final_blocker_status_visible"]:
                review_reason.append("missing_blocker_status")
        if not completion_flags["verification_command_visible"]:
            review_reason.append("missing_verification_command")
        if not completion_flags["verification_output_visible"]:
            review_reason.append("missing_verification_output")
        if not completion_flags["task_completion_visible"]:
            review_reason.append("missing_task_completion")
        if completion_flags["unfinished_final_response"]:
            review_reason.append("unfinished_final_response")

    filter_reason: list[str] = []
    if evidence_flags["very_short_trajectory"] and (
        evidence_flags["thin_evidence"] or not visible_agent or not has_tool_calls
    ):
        filter_reason.append("very_short_trajectory")
    if not has_tool_calls and not visible_agent:
        filter_reason.append("no_action_evidence")

    return {
        "segment_id": _record_session_id(segment),
        "source_session_id": _clean_text(segment.get("source_session_id")),
        "segment_index": segment.get("segment_index"),
        "segment_count": segment.get("segment_count"),
        "turns": deepcopy(turns),
        "turn_count": len(turns),
        "trajectory": trajectory,
        "trajectory_chars": trajectory_chars,
        "token_estimate": token_estimate,
        "prompt": prompt,
        "is_continuation_prompt": _is_continuation_prompt(prompt),
        "is_independent_task_prompt": _is_independent_task_prompt(prompt),
        "tool_names": tool_names,
        "artifact_paths": artifact_paths,
        "evidence_score": evidence_score,
        "evidence_band": evidence_band,
        "evidence_flags": evidence_flags,
        "review_reason": review_reason,
        "filter_reason": filter_reason,
    }


def _combined_episode_features(
    features: list[dict[str, Any]],
    *,
    min_review_chars: int,
    min_filter_chars: int,
) -> dict[str, Any]:
    turns = [turn for feature in features for turn in feature["turns"]]
    turn_count = sum(int(feature["turn_count"]) for feature in features)
    trajectory_chars = sum(int(feature["trajectory_chars"]) for feature in features)
    token_estimate = sum(int(feature["token_estimate"]) for feature in features)
    tool_infos = [info for turn in turns for info in _tool_infos(turn)]
    tool_names = [info["name"] for info in tool_infos if info["name"]]
    artifact_paths = [info["path"] for info in tool_infos if info["path"]]
    has_tool_calls = any(feature["evidence_flags"]["has_tool_calls"] for feature in features)
    has_visible_agent = any(feature["evidence_flags"]["has_visible_agent"] for feature in features)
    has_tool_result_or_error = any(
        feature["evidence_flags"]["has_tool_result_or_error"] for feature in features
    )
    has_skill_evidence = any(feature["evidence_flags"]["has_skill_evidence"] for feature in features)
    completion_flags = _completion_evidence_flags(turns, tool_infos)
    only_write_file = has_tool_calls and bool(tool_names) and set(tool_names) == {"write_file"}

    evidence_score = 0
    evidence_score += 2 if has_tool_calls else 0
    evidence_score += 2 if has_visible_agent else 0
    evidence_score += 2 if any(name != "write_file" for name in tool_names) else 0
    evidence_score += 2 if has_tool_result_or_error else 0
    evidence_score += 2 if has_skill_evidence else 0
    evidence_score += 1 if turn_count >= 2 else 0
    evidence_score += 1 if trajectory_chars >= min_review_chars else 0
    evidence_score += 1 if trajectory_chars >= 900 else 0
    evidence_band = "thin" if evidence_score <= 3 else ("usable" if evidence_score <= 5 else "rich")

    evidence_flags = {
        "single_turn": turn_count == 1,
        "short_trajectory": trajectory_chars < min_review_chars,
        "very_short_trajectory": trajectory_chars < min_filter_chars,
        "has_tool_calls": has_tool_calls,
        "has_visible_agent": has_visible_agent,
        "has_tool_result_or_error": has_tool_result_or_error,
        "has_skill_evidence": has_skill_evidence,
        "only_write_file": only_write_file,
        "raw_response_tool_payload": any(
            feature["evidence_flags"]["raw_response_tool_payload"] for feature in features
        ),
        "thin_evidence": evidence_band == "thin",
        **completion_flags,
    }

    review_reason: list[str] = []
    if evidence_flags["thin_evidence"]:
        review_reason.append("thin_evidence")
    if evidence_flags["short_trajectory"]:
        review_reason.append("short_trajectory")
    if not has_visible_agent:
        review_reason.append("no_visible_agent")
    if not has_tool_calls:
        review_reason.append("no_tool_calls")
    if only_write_file and not has_visible_agent:
        review_reason.append("write_file_only_without_agent_context")
    if has_tool_calls:
        if not completion_flags["final_outcome_schema_visible"]:
            review_reason.append("missing_final_outcome_schema")
            review_reason.append("missing_final_outcome")
        elif not completion_flags["final_report_complete"]:
            review_reason.append("incomplete_final_report")
            if not completion_flags["final_changed_files_visible"]:
                review_reason.append("missing_changed_files_summary")
            if not completion_flags["final_blocker_status_visible"]:
                review_reason.append("missing_blocker_status")
        if not completion_flags["verification_command_visible"]:
            review_reason.append("missing_verification_command")
        if not completion_flags["verification_output_visible"]:
            review_reason.append("missing_verification_output")
        if not completion_flags["task_completion_visible"]:
            review_reason.append("missing_task_completion")
        if completion_flags["unfinished_final_response"]:
            review_reason.append("unfinished_final_response")

    filter_reason: list[str] = []
    if evidence_flags["very_short_trajectory"] and (
        evidence_flags["thin_evidence"] or not has_visible_agent or not has_tool_calls
    ):
        filter_reason.append("very_short_trajectory")
    if not has_tool_calls and not has_visible_agent:
        filter_reason.append("no_action_evidence")

    return {
        "turn_count": turn_count,
        "trajectory_chars": trajectory_chars,
        "token_estimate": token_estimate,
        "tool_names": tool_names,
        "artifact_paths": artifact_paths,
        "evidence_score": evidence_score,
        "evidence_band": evidence_band,
        "evidence_flags": evidence_flags,
        "review_reason": review_reason,
        "filter_reason": filter_reason,
    }


def _same_artifact(left: list[dict[str, Any]], right: dict[str, Any]) -> bool:
    left_paths = {path for feature in left for path in feature["artifact_paths"]}
    return bool(left_paths & set(right["artifact_paths"]))


def _can_merge_adjacent(
    current: list[dict[str, Any]],
    candidate: dict[str, Any],
    *,
    max_episode_turns: int,
    max_episode_chars: int,
    max_episode_tokens: int,
) -> tuple[bool, str]:
    turn_count = sum(int(feature["turn_count"]) for feature in current) + int(candidate["turn_count"])
    char_count = sum(int(feature["trajectory_chars"]) for feature in current) + int(
        candidate["trajectory_chars"]
    )
    token_count = sum(int(feature["token_estimate"]) for feature in current) + int(
        candidate["token_estimate"]
    )
    if turn_count > max_episode_turns:
        return False, "over_turn_cap"
    if char_count > max_episode_chars:
        return False, "over_char_cap"
    if token_count > max_episode_tokens:
        return False, "over_token_cap"

    if _same_artifact(current, candidate):
        return True, "same_artifact"
    if candidate["is_continuation_prompt"]:
        return True, "continuation_prompt"
    return False, "no_continuation_or_artifact_signal"


def _episode_summary(
    episode: dict[str, Any],
    *,
    include_prompts: bool = True,
) -> dict[str, Any]:
    summary = {
        "episode_id": episode["episode_id"],
        "source_session_id": episode["source_session_id"],
        "segment_ids": episode["segment_ids"],
        "segment_indices": episode["segment_indices"],
        "episode_merge_reason": episode["episode_merge_reason"],
        "action": episode["action"],
        "turn_count": episode["turn_count"],
        "trajectory_chars": episode["trajectory_chars"],
        "token_estimate": episode["token_estimate"],
        "evidence_flags": episode["evidence_flags"],
        "review_reason": episode["review_reason"],
        "filter_reason": episode["filter_reason"],
    }
    if include_prompts:
        summary["prompt_preview"] = [_preview_text(prompt, 160) for prompt in episode["prompts"]]
    return summary


def _candidate_summary(episode: dict[str, Any], bucket: str, reason: str) -> dict[str, Any]:
    summary = _episode_summary(episode)
    summary["candidate_bucket"] = bucket
    summary["candidate_reason"] = reason
    summary["evidence_band"] = episode["evidence_band"]
    return summary


def _episode_with_candidate_metadata(
    episode: dict[str, Any],
    *,
    bucket: str,
    reason: str,
    sample_stratum: str = "",
) -> dict[str, Any]:
    selected = deepcopy(episode)
    metadata = selected.get("metadata") if isinstance(selected.get("metadata"), dict) else {}
    metadata = {
        **metadata,
        "candidate_policy_version": EPISODE_CANDIDATE_POLICY_VERSION,
        "candidate_bucket": bucket,
        "candidate_reason": reason,
    }
    if sample_stratum:
        metadata["candidate_sample_stratum"] = sample_stratum
    selected["metadata"] = metadata
    selected["candidate_policy_version"] = EPISODE_CANDIDATE_POLICY_VERSION
    selected["candidate_bucket"] = bucket
    selected["candidate_reason"] = reason
    if sample_stratum:
        selected["candidate_sample_stratum"] = sample_stratum
    return selected


def _stable_episode_key(episode: dict[str, Any], seed: str) -> str:
    return hashlib.sha256(f"{seed}:{episode.get('episode_id', '')}".encode("utf-8")).hexdigest()


def classify_episode_collect_candidate(episode: dict[str, Any]) -> tuple[str, str]:
    """Classify one planned episode for teacher collect candidacy."""
    action = str(episode.get("action") or "")
    flags = episode.get("evidence_flags") if isinstance(episode.get("evidence_flags"), dict) else {}
    review_reason = episode.get("review_reason") if isinstance(episode.get("review_reason"), list) else []
    evidence_band = str(episode.get("evidence_band") or "")

    if action == "filter":
        return "exclude", "planner_filter"
    has_tool = bool(flags.get("has_tool_calls"))
    has_agent = bool(flags.get("has_visible_agent"))
    completion_ready = bool(flags.get("completion_evidence_ready"))
    if has_tool and not completion_ready:
        if not flags.get("final_outcome_schema_visible"):
            return "manual_review", "missing_final_outcome_schema"
        if not flags.get("final_report_complete"):
            return "manual_review", "incomplete_final_report"
        if flags.get("unfinished_final_response") or not flags.get("task_completion_visible"):
            return "manual_review", "not_collect_due_to_unfinished_outcome"
        return "manual_review", "not_collect_due_to_missing_verification"
    if action in {"keep", "merge"}:
        return "auto_collect", "ready_episode"

    if (
        action == "review"
        and evidence_band in {"usable", "rich"}
        and review_reason == ["short_trajectory"]
        and has_agent
        and has_tool
    ):
        return "auto_collect", "short_but_has_agent_and_tool"

    if not has_tool and has_agent:
        return "manual_review", "agent_only_no_tool_calls"
    if has_tool and not has_agent:
        return "manual_review", "tool_only_no_visible_agent"
    if evidence_band == "thin":
        return "manual_review", "thin_evidence"
    return "manual_review", "review_required"


def _sample_auto_collect_candidates(
    auto_items: list[tuple[dict[str, Any], str]],
    *,
    sample_size: int,
    sample_seed: str,
) -> list[tuple[dict[str, Any], str, str]]:
    if sample_size <= 0:
        return []

    selected: list[tuple[dict[str, Any], str, str]] = []
    seen_episode_ids: set[str] = set()
    small_quota = max(1, min(3, sample_size // 5)) if sample_size >= 5 else 1

    def take(
        stratum: str,
        predicate: Any,
        quota: int,
    ) -> None:
        nonlocal selected
        pool = [
            item
            for item in auto_items
            if predicate(item) and item[0]["episode_id"] not in seen_episode_ids
        ]
        pool = sorted(pool, key=lambda item: _stable_episode_key(item[0], f"{sample_seed}:{stratum}"))
        for episode, reason in pool[: max(0, quota)]:
            if len(selected) >= sample_size:
                return
            selected.append((episode, reason, stratum))
            seen_episode_ids.add(episode["episode_id"])

    take(
        "short_but_has_agent_and_tool",
        lambda item: item[1] == "short_but_has_agent_and_tool",
        small_quota,
    )
    take(
        "multi_turn_ready",
        lambda item: item[1] == "ready_episode" and int(item[0].get("turn_count") or 0) > 1,
        small_quota,
    )
    take(
        "usable_ready",
        lambda item: item[1] == "ready_episode" and item[0].get("evidence_band") == "usable",
        small_quota,
    )
    take(
        "fill_auto_collect",
        lambda item: True,
        sample_size - len(selected),
    )
    return selected[:sample_size]


def plan_task_episodes(
    sessions: list[dict[str, Any]],
    *,
    limit: int = 0,
    examples: int = 5,
    min_review_chars: int = 600,
    min_filter_chars: int = 420,
    max_episode_turns: int = 4,
    max_episode_chars: int = 2500,
    max_episode_tokens: int = 650,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Plan task episodes from raw sessions without teacher calls or writes.

    The planner is evidence-aware and continuation-aware: it keeps independent
    task segments separate by default, marks thin evidence for review/filter,
    and merges only adjacent segments with a continuation prompt or same
    artifact/path evidence.
    """
    selected_sessions = sessions[: int(limit)] if int(limit) > 0 else sessions
    segment_features_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_turns = 0
    for session in selected_sessions:
        raw_turns += len(session.get("turns") if isinstance(session.get("turns"), list) else [])
        for segment in split_session_by_user_task(session):
            feature = _segment_feature(
                segment,
                min_review_chars=min_review_chars,
                min_filter_chars=min_filter_chars,
            )
            segment_features_by_source[feature["source_session_id"]].append(feature)

    all_segment_features = [
        feature for features in segment_features_by_source.values() for feature in features
    ]
    groups_by_source: dict[str, list[tuple[list[dict[str, Any]], list[str]]]] = defaultdict(list)
    blocked_merge_reasons: Counter[str] = Counter()

    for source_session_id, features in segment_features_by_source.items():
        ordered = sorted(features, key=lambda item: int(item["segment_index"] or 0))
        current: list[dict[str, Any]] = []
        merge_reasons: list[str] = []
        for feature in ordered:
            if not current:
                current = [feature]
                merge_reasons = []
                continue
            can_merge, reason = _can_merge_adjacent(
                current,
                feature,
                max_episode_turns=max_episode_turns,
                max_episode_chars=max_episode_chars,
                max_episode_tokens=max_episode_tokens,
            )
            if can_merge:
                current.append(feature)
                merge_reasons.append(reason)
                continue
            blocked_merge_reasons[reason] += 1
            groups_by_source[source_session_id].append((current, merge_reasons))
            current = [feature]
            merge_reasons = []
        if current:
            groups_by_source[source_session_id].append((current, merge_reasons))

    episodes: list[dict[str, Any]] = []
    merge_reason_counts: Counter[str] = Counter()
    for source_session_id, groups in groups_by_source.items():
        episode_count = len(groups)
        for episode_index, (features, merge_reasons) in enumerate(groups, 1):
            combined = _combined_episode_features(
                features,
                min_review_chars=min_review_chars,
                min_filter_chars=min_filter_chars,
            )
            if merge_reasons:
                for reason in merge_reasons:
                    merge_reason_counts[reason] += 1
                episode_merge_reason = "+".join(sorted(set(merge_reasons)))
            else:
                episode_merge_reason = "single_segment"

            if combined["filter_reason"]:
                action = "filter"
            elif combined["review_reason"]:
                action = "review"
            elif len(features) > 1:
                action = "merge"
            else:
                action = "keep"

            segment_ids = [feature["segment_id"] for feature in features]
            turns = [turn for feature in features for turn in feature["turns"]]
            episode_id = f"{source_session_id}::ep{episode_index:03d}"
            metadata = {
                "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
                "source_session_id": source_session_id,
                "episode_id": episode_id,
                "episode_index": episode_index,
                "episode_count": episode_count,
                "segment_ids": segment_ids,
                "segment_indices": [feature["segment_index"] for feature in features],
                "episode_merge_reason": episode_merge_reason,
                "evidence_flags": combined["evidence_flags"],
                "review_reason": combined["review_reason"],
                "filter_reason": combined["filter_reason"],
            }
            episodes.append(
                {
                    "session_id": episode_id,
                    "turns": turns,
                    "metadata": metadata,
                    "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
                    "source_session_id": source_session_id,
                    "episode_id": episode_id,
                    "episode_index": episode_index,
                    "episode_count": episode_count,
                    "segment_ids": segment_ids,
                    "segment_indices": metadata["segment_indices"],
                    "source_segment_unit": SEGMENT_TRAJECTORY_UNIT,
                    "episode_merge_reason": episode_merge_reason,
                    "action": action,
                    "turn_count": combined["turn_count"],
                    "trajectory_chars": combined["trajectory_chars"],
                    "token_estimate": combined["token_estimate"],
                    "evidence_score": combined["evidence_score"],
                    "evidence_band": combined["evidence_band"],
                    "evidence_flags": combined["evidence_flags"],
                    "review_reason": combined["review_reason"],
                    "filter_reason": combined["filter_reason"],
                    "prompts": [feature["prompt"] for feature in features],
                    "tool_names": combined["tool_names"],
                    "artifact_paths": combined["artifact_paths"],
                }
            )

    action_counts = Counter(episode["action"] for episode in episodes)
    segment_evidence_counts = Counter(feature["evidence_band"] for feature in all_segment_features)
    episode_evidence_counts = Counter(episode["evidence_band"] for episode in episodes)
    non_filtered = [episode for episode in episodes if episode["action"] != "filter"]
    ready = [episode for episode in episodes if episode["action"] in {"keep", "merge"}]
    merged_episodes = [episode for episode in episodes if len(episode["segment_ids"]) > 1]
    review_episodes = [episode for episode in episodes if episode["action"] == "review"]
    filtered_episodes = [episode for episode in episodes if episode["action"] == "filter"]

    def ratio(count: int, total: int) -> float:
        return round(count / total, 4) if total else 0.0

    report = {
        "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
        "source_segment_unit": SEGMENT_TRAJECTORY_UNIT,
        "input_sessions": len(sessions),
        "selected_sessions": len(selected_sessions),
        "raw_turns": raw_turns,
        "task_segments": len(all_segment_features),
        "planned_episodes": len(episodes),
        "kept_count": action_counts["keep"],
        "merged_count": len(merged_episodes),
        "filtered_count": len(filtered_episodes),
        "review_count": len(review_episodes),
        "ready_count": len(ready),
        "action_counts": dict(action_counts),
        "merge_reason_counts": dict(merge_reason_counts),
        "blocked_merge_reason_counts": dict(blocked_merge_reasons),
        "segment_evidence_band_counts": dict(segment_evidence_counts),
        "episode_evidence_band_counts": dict(episode_evidence_counts),
        "low_evidence_ratio_before": ratio(segment_evidence_counts["thin"], len(all_segment_features)),
        "low_evidence_ratio_after": ratio(episode_evidence_counts["thin"], len(episodes)),
        "low_evidence_ratio_after_non_filtered": ratio(
            sum(1 for episode in non_filtered if episode["evidence_band"] == "thin"),
            len(non_filtered),
        ),
        "episode_turn_count_stats": _numeric_stats([episode["turn_count"] for episode in episodes]),
        "episode_trajectory_char_stats": _numeric_stats(
            [episode["trajectory_chars"] for episode in episodes]
        ),
        "episode_token_estimate_stats": _numeric_stats([episode["token_estimate"] for episode in episodes]),
        "episode_segment_count_stats": _numeric_stats([len(episode["segment_ids"]) for episode in episodes]),
        "policy": {
            "default": "keep_independent_segments",
            "merge_allowed_when": ["adjacent_same_artifact_path", "adjacent_continuation_prompt"],
            "merge_not_allowed_for": ["template_similarity_only", "independent_adjacent_tasks"],
            "min_review_chars": min_review_chars,
            "min_filter_chars": min_filter_chars,
            "max_episode_turns": max_episode_turns,
            "max_episode_chars": max_episode_chars,
            "max_episode_tokens": max_episode_tokens,
        },
        "corpus_warnings": {
            "segments_without_skill_evidence": sum(
                1 for feature in all_segment_features if not feature["evidence_flags"]["has_skill_evidence"]
            ),
            "segments_without_tool_result_or_error": sum(
                1
                for feature in all_segment_features
                if not feature["evidence_flags"]["has_tool_result_or_error"]
            ),
            "episodes_without_completion_evidence": sum(
                1
                for episode in episodes
                if episode["evidence_flags"].get("has_tool_calls")
                and not episode["evidence_flags"].get("completion_evidence_ready")
            ),
            "episodes_with_unfinished_final_response": sum(
                1 for episode in episodes if episode["evidence_flags"].get("unfinished_final_response")
            ),
        },
        "merge_examples": [
            _episode_summary(episode)
            for episode in merged_episodes[: max(0, examples)]
        ],
        "filtered_examples": [
            _episode_summary(episode)
            for episode in filtered_episodes[: max(0, examples)]
        ],
        "review_examples": [
            _episode_summary(episode)
            for episode in review_episodes[: max(0, examples)]
        ],
        "plan_examples": [
            _episode_summary(episode)
            for episode in episodes[: max(0, examples)]
        ],
        "writes_files": False,
        "calls_teacher": False,
    }
    return episodes, report


def plan_episode_collect_candidates(
    sessions: list[dict[str, Any]],
    *,
    limit: int = 0,
    examples: int = 5,
    min_review_chars: int = 600,
    min_filter_chars: int = 420,
    max_episode_turns: int = 4,
    max_episode_chars: int = 2500,
    max_episode_tokens: int = 650,
    sample_auto: int = 0,
    sample_seed: str = EPISODE_CANDIDATE_POLICY_VERSION,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Plan collect candidates from task episodes without writing files."""
    episodes, episode_report = plan_task_episodes(
        sessions,
        limit=limit,
        examples=0,
        min_review_chars=min_review_chars,
        min_filter_chars=min_filter_chars,
        max_episode_turns=max_episode_turns,
        max_episode_chars=max_episode_chars,
        max_episode_tokens=max_episode_tokens,
    )

    candidate_records: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    bucket_evidence_band_counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples_by_bucket: dict[str, list[dict[str, Any]]] = {
        "auto_collect": [],
        "manual_review": [],
        "exclude": [],
    }
    auto_items: list[tuple[dict[str, Any], str]] = []

    for episode in episodes:
        bucket, reason = classify_episode_collect_candidate(episode)
        bucket_counts[bucket] += 1
        reason_counts[reason] += 1
        bucket_evidence_band_counts[bucket][str(episode.get("evidence_band") or "unknown")] += 1
        if bucket == "auto_collect":
            auto_items.append((episode, reason))
        candidate_records.append(
            {
                "episode_id": episode["episode_id"],
                "session_id": episode["session_id"],
                "source_session_id": episode["source_session_id"],
                "segment_ids": episode["segment_ids"],
                "candidate_bucket": bucket,
                "candidate_reason": reason,
                "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
                "candidate_policy_version": EPISODE_CANDIDATE_POLICY_VERSION,
            }
        )
        if len(examples_by_bucket[bucket]) < max(0, examples):
            examples_by_bucket[bucket].append(_candidate_summary(episode, bucket, reason))

    auto_count = bucket_counts["auto_collect"]
    auto_sample = _sample_auto_collect_candidates(
        auto_items,
        sample_size=max(0, int(sample_auto)),
        sample_seed=sample_seed,
    )
    auto_sample_examples: list[dict[str, Any]] = []
    auto_sample_stratum_counts: Counter[str] = Counter()
    for episode, reason, stratum in auto_sample:
        item = _candidate_summary(episode, "auto_collect", reason)
        item["sample_stratum"] = stratum
        auto_sample_examples.append(item)
        auto_sample_stratum_counts[stratum] += 1

    report = {
        "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
        "candidate_policy_version": EPISODE_CANDIDATE_POLICY_VERSION,
        "input_sessions": episode_report["input_sessions"],
        "selected_sessions": episode_report["selected_sessions"],
        "raw_turns": episode_report["raw_turns"],
        "task_segments": episode_report["task_segments"],
        "planned_episodes": episode_report["planned_episodes"],
        "candidate_bucket_counts": dict(bucket_counts),
        "candidate_reason_counts": dict(reason_counts),
        "candidate_evidence_band_counts": {
            bucket: dict(counts) for bucket, counts in bucket_evidence_band_counts.items()
        },
        "auto_collect_count": auto_count,
        "manual_review_count": bucket_counts["manual_review"],
        "exclude_count": bucket_counts["exclude"],
        "estimated_candidate_capacity": {
            "meets_50": auto_count >= 50,
            "meets_100": auto_count >= 100,
            "meets_200": auto_count >= 200,
        },
        "auto_collect_sample": {
            "requested": max(0, int(sample_auto)),
            "selected": len(auto_sample_examples),
            "sample_seed": sample_seed,
            "stratum_counts": dict(auto_sample_stratum_counts),
            "policy": [
                "deterministic hash sampling",
                "prioritize short-but-supported auto candidates",
                "include multi-turn ready candidates when available",
                "include usable ready candidates when available",
                "fill remaining slots from all auto_collect candidates",
            ],
            "examples": auto_sample_examples,
        },
        "episode_plan_summary": {
            "kept_count": episode_report["kept_count"],
            "merged_count": episode_report["merged_count"],
            "review_count": episode_report["review_count"],
            "filtered_count": episode_report["filtered_count"],
            "low_evidence_ratio_before": episode_report["low_evidence_ratio_before"],
            "low_evidence_ratio_after_non_filtered": episode_report["low_evidence_ratio_after_non_filtered"],
            "blocked_merge_reason_counts": episode_report["blocked_merge_reason_counts"],
            "segment_evidence_band_counts": episode_report["segment_evidence_band_counts"],
            "episode_evidence_band_counts": episode_report["episode_evidence_band_counts"],
            "corpus_warnings": episode_report["corpus_warnings"],
        },
        "candidate_policy": {
            "auto_collect": [
                "episode action is keep or merge with completion_evidence_ready",
                "completion_evidence_ready requires the final assistant response to include outcome=success|partial_success|failed_blocked plus files-changed and blocker status fields",
                "verification command/output may come from tool results or the final assistant response",
                "or review is only short_trajectory with rich/usable evidence, visible agent, tool calls, and completion_evidence_ready",
            ],
            "manual_review": [
                "rich/usable evidence but missing final outcome schema, mandatory final report fields, verification evidence, or task completion",
                "thin evidence with partial agent/tool evidence",
                "agent-only/no_tool_calls",
                "tool-only/no_visible_agent",
                "usable but missing either tool evidence or visible agent",
            ],
            "exclude": [
                "planner filter",
                "very_short_trajectory with thin or missing action evidence",
                "no action evidence",
            ],
        },
        "examples_by_bucket": examples_by_bucket,
        "writes_files": False,
        "calls_teacher": False,
        "writes_candidate_file": False,
    }
    return candidate_records, report


def plan_episode_collect_inputs(
    sessions: list[dict[str, Any]],
    *,
    candidate_policy: str = "none",
    include_episode_ids: set[str] | None = None,
    episode_limit: int = 0,
    examples: int = 5,
    min_review_chars: int = 600,
    min_filter_chars: int = 420,
    max_episode_turns: int = 4,
    max_episode_chars: int = 2500,
    max_episode_tokens: int = 650,
    sample_auto: int = 0,
    sample_seed: str = EPISODE_CANDIDATE_POLICY_VERSION,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select task_episode_v1 collect inputs without teacher calls or writes."""
    include_episode_ids = include_episode_ids or set()
    candidate_policy = str(candidate_policy or "none").strip()
    if candidate_policy not in {"none", "auto-collect"}:
        raise ValueError(f"unsupported candidate policy: {candidate_policy}")
    if sample_auto and candidate_policy != "auto-collect":
        raise ValueError("--sample-auto requires candidate_policy='auto-collect'")

    episodes, episode_report = plan_task_episodes(
        sessions,
        examples=0,
        min_review_chars=min_review_chars,
        min_filter_chars=min_filter_chars,
        max_episode_turns=max_episode_turns,
        max_episode_chars=max_episode_chars,
        max_episode_tokens=max_episode_tokens,
    )

    classified: list[tuple[dict[str, Any], str, str]] = []
    all_episode_ids: set[str] = set()
    bucket_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    skipped_by_include = 0
    for episode in episodes:
        episode_id = str(episode.get("episode_id") or "")
        all_episode_ids.add(episode_id)
        bucket, reason = classify_episode_collect_candidate(episode)
        bucket_counts[bucket] += 1
        reason_counts[reason] += 1
        if include_episode_ids and episode_id not in include_episode_ids:
            skipped_by_include += 1
            continue
        if candidate_policy == "auto-collect" and bucket != "auto_collect":
            continue
        classified.append((episode, bucket, reason))

    missing_include_episode_ids = sorted(include_episode_ids - all_episode_ids)
    auto_items = [
        (episode, reason)
        for episode, bucket, reason in classified
        if bucket == "auto_collect"
    ]
    sample_records = _sample_auto_collect_candidates(
        auto_items,
        sample_size=max(0, int(sample_auto)),
        sample_seed=sample_seed,
    )

    selected_with_strata: list[tuple[dict[str, Any], str, str, str]]
    if int(sample_auto) > 0:
        selected_with_strata = [
            (episode, "auto_collect", reason, stratum)
            for episode, reason, stratum in sample_records
        ]
    else:
        selected_with_strata = [
            (episode, bucket, reason, "")
            for episode, bucket, reason in classified
        ]
        if int(episode_limit) > 0:
            selected_with_strata = selected_with_strata[: int(episode_limit)]

    selected = [
        _episode_with_candidate_metadata(
            episode,
            bucket=bucket,
            reason=reason,
            sample_stratum=sample_stratum,
        )
        for episode, bucket, reason, sample_stratum in selected_with_strata
    ]
    selected_bucket_counts = Counter(bucket for _, bucket, _, _ in selected_with_strata)
    selected_reason_counts = Counter(reason for _, _, reason, _ in selected_with_strata)
    selected_stratum_counts = Counter(stratum for _, _, _, stratum in selected_with_strata if stratum)

    report = {
        "trajectory_unit": EPISODE_TRAJECTORY_UNIT,
        "candidate_policy_version": EPISODE_CANDIDATE_POLICY_VERSION,
        "candidate_policy": candidate_policy,
        "input_sessions": episode_report["input_sessions"],
        "selected_sessions": episode_report["selected_sessions"],
        "raw_turns": episode_report["raw_turns"],
        "task_segments": episode_report["task_segments"],
        "planned_episodes": episode_report["planned_episodes"],
        "include_episode_ids": len(include_episode_ids),
        "skipped_by_include": skipped_by_include,
        "missing_include_episode_ids_preview": missing_include_episode_ids[: max(0, examples)],
        "episode_limit": max(0, int(episode_limit)),
        "selected_episodes": len(selected),
        "candidate_bucket_counts": dict(bucket_counts),
        "candidate_reason_counts": dict(reason_counts),
        "selected_candidate_bucket_counts": dict(selected_bucket_counts),
        "selected_candidate_reason_counts": dict(selected_reason_counts),
        "auto_collect_sample": {
            "requested": max(0, int(sample_auto)),
            "selected": len(sample_records),
            "sample_seed": sample_seed,
            "stratum_counts": dict(selected_stratum_counts),
        },
        "episode_plan_summary": {
            "kept_count": episode_report["kept_count"],
            "merged_count": episode_report["merged_count"],
            "review_count": episode_report["review_count"],
            "filtered_count": episode_report["filtered_count"],
            "low_evidence_ratio_before": episode_report["low_evidence_ratio_before"],
            "low_evidence_ratio_after": episode_report["low_evidence_ratio_after"],
            "low_evidence_ratio_after_non_filtered": episode_report[
                "low_evidence_ratio_after_non_filtered"
            ],
            "episode_turn_count_stats": episode_report["episode_turn_count_stats"],
            "episode_trajectory_char_stats": episode_report["episode_trajectory_char_stats"],
            "episode_token_estimate_stats": episode_report["episode_token_estimate_stats"],
            "episode_segment_count_stats": episode_report["episode_segment_count_stats"],
            "blocked_merge_reason_counts": episode_report["blocked_merge_reason_counts"],
            "corpus_warnings": episode_report["corpus_warnings"],
        },
        "selected_episode_ids_preview": [
            str(episode.get("episode_id") or "") for episode in selected[: max(0, examples)]
        ],
        "selected_examples": [
            _candidate_summary(episode, bucket, reason)
            for episode, bucket, reason, _ in selected_with_strata[: max(0, examples)]
        ],
        "writes_files": False,
        "calls_teacher": False,
        "writes_gold_file": False,
        "writes_candidate_file": False,
    }
    return selected, report
