#!/usr/bin/env python3
"""Shadow-evaluate the GRPO small summarizer on rich Hermes sessions."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolve_server.pipeline.grpo_summarizer import (  # noqa: E402
    _RAW_TRACE_MARKER_RE,
    _count_summary_sentences,
    _has_incomplete_ending,
    _is_small_summary_usable,
)
from evolve_server.pipeline.summarizer import (  # noqa: E402
    SUMMARY_ACCEPTABLE_MAX_SENTENCES,
    SUMMARY_MIN_USABLE_SENTENCES,
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
    build_session_trajectory,
    build_trajectory_summary_messages,
)
from evolve_server.training.quality_scan import scan_summary_format  # noqa: E402


_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TOOL_TRACE_MARKERS = (
    "tool_calls",
    "tool_results",
    "tool_observations",
    "exec_command",
    "apply_patch",
    "write_file",
    "read_file",
    "function_call",
    "tool_call_id",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a non-production shadow evaluation for the GRPO small summarizer. "
            "Outputs are marked not_for_training and never replace production results."
        )
    )
    parser.add_argument("--input-sessions", required=True)
    parser.add_argument("--small-model", required=True)
    parser.add_argument("--strong-model", required=True)
    parser.add_argument("--strong-base-url", required=True)
    parser.add_argument("--strong-api-key-env", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-strong", action="store_true")
    parser.add_argument("--small-max-new-tokens", type=int, default=512)
    parser.add_argument("--small-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--small-no-repeat-ngram-size", type=int, default=0)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.small_max_new_tokens <= 0:
        raise SystemExit("--small-max-new-tokens must be > 0")
    if args.small_repetition_penalty <= 0:
        raise SystemExit("--small-repetition-penalty must be > 0")
    if args.small_no_repeat_ngram_size < 0:
        raise SystemExit("--small-no-repeat-ngram-size must be >= 0")
    if not _ENV_NAME_RE.match(args.strong_api_key_env):
        raise SystemExit("--strong-api-key-env must be an environment variable name, not a raw key")
    output = Path(args.output)
    report = Path(args.report)
    if output.exists():
        raise SystemExit(f"output already exists: {output}")
    if report.exists():
        raise SystemExit(f"report already exists: {report}")
    if not args.dry_run and not args.skip_strong and not os.environ.get(args.strong_api_key_env):
        raise SystemExit(f"required strong API key env var is not set: {args.strong_api_key_env}")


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


def _session_id(session: dict[str, Any], idx: int) -> str:
    return str(session.get("session_id") or session.get("id") or f"idx_{idx}").strip()


def _has_rich_evidence(session: dict[str, Any]) -> bool:
    turns = session.get("turns")
    if not isinstance(turns, list) or not turns:
        return False
    evidence_keys = (
        "tool_results",
        "tool_observations",
        "tool_errors",
        "read_skills",
        "modified_skills",
        "injected_skills",
    )
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        if any(bool(turn.get(key)) for key in evidence_keys):
            return True
    return False


def _estimate_tokens(text: str) -> int:
    # Cheap provider-neutral proxy for reporting only.
    return max(0, (len(str(text or "")) + 3) // 4)


def _fake_summary(session_id: str, *, strong: bool) -> str:
    source = "strong reference" if strong else "small model"
    return (
        f"The {source} shadow summary describes session {session_id} without replacing production output. "
        "It captures the user goal, the main trajectory, and the verification outcome. "
        "It summarizes tool usage at a causal level without copying raw trace syntax. "
        "It avoids markdown, JSON, and command-log formatting. "
        "It includes enough detail for a deployment readiness check. "
        "It preserves the current episode-aware summarizer prompt contract. "
        "It records that this dry run is not training data. "
        "It leaves production behavior unchanged."
    )


def _quality_flags(summary: str) -> dict[str, bool]:
    text = str(summary or "")
    sentence_count = _count_summary_sentences(text)
    format_hits = scan_summary_format(text)
    raw_trace_echo = bool(_RAW_TRACE_MARKER_RE.search(text))
    return {
        "empty": not bool(text.strip()),
        "raw_trace_echo": raw_trace_echo,
        "trajectory_marker_echo": bool(re.search(r"===\s*TRAJECTORY\s*===", text, re.I)),
        "tool_trace_echo": any(marker in text.lower() for marker in _TOOL_TRACE_MARKERS),
        "format_issue": any(format_hits.values()),
        "too_short": bool(text.strip()) and sentence_count < SUMMARY_MIN_USABLE_SENTENCES,
        "too_long": sentence_count > SUMMARY_ACCEPTABLE_MAX_SENTENCES,
    }


def _norm_sentence(sentence: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", sentence.lower())).strip()


def _repetition_stats(summary: str) -> dict[str, Any]:
    sentences = [
        part.strip()
        for part in re.split(r"[.!?]+(?:\s|$)", str(summary or "").strip())
        if part.strip()
    ]
    normalized = [_norm_sentence(sentence) for sentence in sentences]
    sentence_counts = Counter(sentence for sentence in normalized if sentence)
    repeated_sentence_count = sum(count - 1 for count in sentence_counts.values() if count > 1)

    prefixes: list[str] = []
    for sentence in normalized:
        words = sentence.split()
        if len(words) >= 8:
            prefixes.append(" ".join(words[:8]))
    prefix_counts = Counter(prefixes)
    repeated_prefix_count = sum(count - 1 for count in prefix_counts.values() if count > 1)
    return {
        "sentence_count": len(sentences),
        "repeated_sentence_count": repeated_sentence_count,
        "repeated_prefix_count": repeated_prefix_count,
        "has_repeated_sentence": repeated_sentence_count > 0,
        "has_repeated_prefix": repeated_prefix_count > 0,
    }


def _ending_stats(summary: str) -> dict[str, bool]:
    text = str(summary or "").strip()
    lowered = text.lower()
    words = re.findall(r"[a-z0-9_]+", lowered)
    connector_words = {
        "and",
        "or",
        "but",
        "as",
        "because",
        "with",
        "for",
        "to",
        "in",
        "on",
        "by",
        "from",
        "of",
        "while",
        "when",
    }
    ends_with_open_backtick = text.count("`") % 2 == 1
    ends_with_open_quote = (text.count('"') % 2 == 1) or (
        len(re.findall(r"(?<!\w)'|'(?!\w)", text)) % 2 == 1
    )
    ends_with_unmatched_parenthesis = text.count("(") != text.count(")")
    ends_with_connector = bool(words and words[-1] in connector_words)
    ends_with_hanging_punctuation = bool(text and text[-1] in ",:;")
    ends_with_dangling_phrase = bool(
        re.search(r"\b(?:as\s+they|such\s+as|including)\s*$", lowered)
    )
    incomplete_ending = _has_incomplete_ending(text)
    return {
        "ends_with_open_backtick": ends_with_open_backtick,
        "ends_with_open_quote": ends_with_open_quote,
        "ends_with_unmatched_parenthesis": ends_with_unmatched_parenthesis,
        "ends_with_connector": ends_with_connector,
        "ends_with_hanging_punctuation": ends_with_hanging_punctuation,
        "ends_with_dangling_phrase": ends_with_dangling_phrase,
        "incomplete_ending": incomplete_ending,
    }


def _fallback_reason(summary: str, flags: dict[str, bool]) -> str:
    if flags["empty"]:
        return "empty"
    if flags["raw_trace_echo"]:
        return "raw_trace_echo"
    if flags["format_issue"]:
        return "format_issue"
    if flags["too_short"]:
        return "too_short"
    if flags["too_long"]:
        return "too_long"
    if not _is_small_summary_usable(summary):
        return "quality_gate_failed"
    return "none"


def _latency_summary(values: list[int]) -> dict[str, float]:
    if not values:
        return {"avg_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
    return {
        "avg_ms": round(mean(ordered), 2),
        "p95_ms": float(ordered[p95_idx]),
        "max_ms": float(max(ordered)),
    }


def _number_summary(values: list[int]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
    return {
        "avg": round(mean(ordered), 2),
        "p95": float(ordered[p95_idx]),
        "max": float(max(ordered)),
    }


class _SmallModelGenerator:
    def __init__(
        self,
        model_path: str,
        *,
        max_new_tokens: int = 512,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        import torch

        self._tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            local_files_only=True,
        )
        self._max_new_tokens = int(max_new_tokens)
        self._repetition_penalty = float(repetition_penalty)
        self._no_repeat_ngram_size = int(no_repeat_ngram_size)
        self._torch = torch

    def generate(self, messages: list[dict[str, str]]) -> str:
        encoded = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        encoded = {key: value.to(self._model.device) for key, value in encoded.items()}
        output = self._model.generate(
            **encoded,
            max_new_tokens=self._max_new_tokens,
            repetition_penalty=self._repetition_penalty,
            no_repeat_ngram_size=self._no_repeat_ngram_size,
            do_sample=False,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        new_tokens = output[0][encoded["input_ids"].shape[-1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


async def _strong_summary(
    *,
    messages: list[dict[str, str]],
    model: str,
    base_url: str,
    api_key_env: str,
) -> str:
    from evolve_server.core.llm_client import AsyncLLMClient

    client = AsyncLLMClient(
        api_key=os.environ.get(api_key_env, ""),
        base_url=base_url,
        model=model,
        max_tokens=2048,
        temperature=0.2,
    )
    return await client.chat(messages, max_tokens=2048, temperature=0.2)


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    all_sessions = _load_jsonl(args.input_sessions)
    eligible: list[tuple[int, dict[str, Any]]] = [
        (idx, session) for idx, session in enumerate(all_sessions) if _has_rich_evidence(session)
    ]
    if args.limit:
        eligible = eligible[: args.limit]

    output_path = Path(args.output)
    report_path = Path(args.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    small_generator = None if args.dry_run else _SmallModelGenerator(
        args.small_model,
        max_new_tokens=args.small_max_new_tokens,
        repetition_penalty=args.small_repetition_penalty,
        no_repeat_ngram_size=args.small_no_repeat_ngram_size,
    )
    records: list[dict[str, Any]] = []
    manual_review_candidates: list[dict[str, str]] = []
    fallback_reasons: Counter[str] = Counter()
    small_latencies: list[int] = []
    strong_latencies: list[int] = []
    prompt_tokens_total = 0
    small_tokens_total = 0
    strong_tokens_total = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for idx, session in eligible:
            sid = _session_id(session, idx)
            trajectory = build_session_trajectory(session)
            messages = build_trajectory_summary_messages(trajectory)
            prompt_text = "\n\n".join(str(message.get("content", "")) for message in messages)

            small_started = time.perf_counter()
            if args.dry_run:
                small_summary = _fake_summary(sid, strong=False)
            else:
                small_summary = small_generator.generate(messages) if small_generator else ""
            small_ms = int(round((time.perf_counter() - small_started) * 1000))

            flags = _quality_flags(small_summary)
            repetition = _repetition_stats(small_summary)
            ending = _ending_stats(small_summary)
            usable = _is_small_summary_usable(small_summary)
            fallback_reason = _fallback_reason(small_summary, flags)
            gate_decision = "small_accepted" if usable else "fallback_to_strong"
            fallback_reasons[fallback_reason] += 1

            strong_summary = ""
            strong_ms = 0
            strong_skipped = args.skip_strong
            if not args.skip_strong:
                strong_started = time.perf_counter()
                if args.dry_run:
                    strong_summary = _fake_summary(sid, strong=True)
                else:
                    strong_summary = await _strong_summary(
                        messages=messages,
                        model=args.strong_model,
                        base_url=args.strong_base_url,
                        api_key_env=args.strong_api_key_env,
                    )
                strong_ms = int(round((time.perf_counter() - strong_started) * 1000))

            prompt_tokens = _estimate_tokens(prompt_text)
            small_tokens = _estimate_tokens(small_summary)
            strong_tokens = _estimate_tokens(strong_summary)
            prompt_tokens_total += prompt_tokens
            small_tokens_total += small_tokens
            strong_tokens_total += strong_tokens
            small_latencies.append(small_ms)
            if not strong_skipped:
                strong_latencies.append(strong_ms)

            if gate_decision != "small_accepted" or flags["raw_trace_echo"] or flags["format_issue"]:
                manual_review_candidates.append(
                    {
                        "session_id": sid,
                        "fallback_reason": fallback_reason,
                        "gate_decision": gate_decision,
                    }
                )

            record = {
                "run_mode": "dry_run" if args.dry_run else "shadow_eval",
                "session_id": sid,
                "source_index": idx,
                "small_model_path": args.small_model,
                "strong_model": args.strong_model,
                "strong_base_url": args.strong_base_url,
                "strong_api_key_env": args.strong_api_key_env,
                "strong_skipped": strong_skipped,
                "small_decoding": {
                    "max_new_tokens": args.small_max_new_tokens,
                    "repetition_penalty": args.small_repetition_penalty,
                    "no_repeat_ngram_size": args.small_no_repeat_ngram_size,
                },
                "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                "small_summary": small_summary,
                "strong_summary": strong_summary,
                "gate_decision": gate_decision,
                "fallback_reason": fallback_reason,
                "latency": {
                    "small_ms": small_ms,
                    "strong_ms": strong_ms,
                },
                "token_cost_proxy": {
                    "prompt_chars": len(prompt_text),
                    "trajectory_chars": len(trajectory),
                    "small_summary_chars": len(small_summary),
                    "strong_summary_chars": len(strong_summary),
                    "estimated_prompt_tokens": prompt_tokens,
                    "estimated_small_completion_tokens": small_tokens,
                    "estimated_strong_completion_tokens": strong_tokens,
                },
                "quality_flags": flags,
                "repetition": repetition,
                "ending": ending,
                "usable_by_gate": usable,
                "not_for_training": True,
                "production_result_replaced": False,
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    processed = len(records)
    fallback_count = sum(1 for record in records if record["gate_decision"] == "fallback_to_strong")
    accepted_count = processed - fallback_count
    echo_count = sum(1 for record in records if record["quality_flags"]["raw_trace_echo"])
    format_count = sum(1 for record in records if record["quality_flags"]["format_issue"])
    empty_count = sum(1 for record in records if record["quality_flags"]["empty"])
    too_short_count = sum(1 for record in records if record["quality_flags"]["too_short"])
    too_long_count = sum(1 for record in records if record["quality_flags"]["too_long"])
    repeated_sentence_count = sum(1 for record in records if record["repetition"]["has_repeated_sentence"])
    repeated_prefix_count = sum(1 for record in records if record["repetition"]["has_repeated_prefix"])
    too_long_with_repetition_count = sum(
        1
        for record in records
        if record["quality_flags"]["too_long"]
        and (
            record["repetition"]["has_repeated_sentence"]
            or record["repetition"]["has_repeated_prefix"]
        )
    )
    incomplete_ending_count = sum(
        1 for record in records if _has_incomplete_ending(record["small_summary"])
    )
    ends_with_open_backtick_count = sum(
        1 for record in records if record["ending"]["ends_with_open_backtick"]
    )
    ends_with_open_quote_count = sum(
        1 for record in records if record["ending"]["ends_with_open_quote"]
    )
    ends_with_connector_count = sum(
        1 for record in records if record["ending"]["ends_with_connector"]
    )
    report = {
        "input_sessions": args.input_sessions,
        "output": str(output_path),
        "report": str(report_path),
        "small_model_path": args.small_model,
        "strong_model": args.strong_model,
        "strong_base_url": args.strong_base_url,
        "strong_api_key_env": args.strong_api_key_env,
        "dry_run": args.dry_run,
        "skip_strong": args.skip_strong,
        "small_max_new_tokens": args.small_max_new_tokens,
        "small_repetition_penalty": args.small_repetition_penalty,
        "small_no_repeat_ngram_size": args.small_no_repeat_ngram_size,
        "session_count": len(all_sessions),
        "eligible_session_count": processed,
        "skipped_session_count": len(all_sessions) - processed,
        "accepted_count": accepted_count,
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_count / processed, 6) if processed else 0.0,
        "too_short_count": too_short_count,
        "too_long_count": too_long_count,
        "empty_count": empty_count,
        "echo_count": echo_count,
        "format_issue_count": format_count,
        "echo_rate": round(echo_count / processed, 6) if processed else 0.0,
        "format_issue_rate": round(format_count / processed, 6) if processed else 0.0,
        "empty_rate": round(empty_count / processed, 6) if processed else 0.0,
        "repeated_sentence_count": repeated_sentence_count,
        "repeated_sentence_rate": round(repeated_sentence_count / processed, 6) if processed else 0.0,
        "repeated_prefix_count": repeated_prefix_count,
        "repeated_prefix_rate": round(repeated_prefix_count / processed, 6) if processed else 0.0,
        "too_long_with_repetition_count": too_long_with_repetition_count,
        "incomplete_ending_count": incomplete_ending_count,
        "incomplete_ending_rate": round(incomplete_ending_count / processed, 6) if processed else 0.0,
        "ends_with_open_backtick_count": ends_with_open_backtick_count,
        "ends_with_open_quote_count": ends_with_open_quote_count,
        "ends_with_connector_count": ends_with_connector_count,
        "fallback_reason_counts": dict(fallback_reasons),
        "latency_summary": {
            "small": _latency_summary(small_latencies),
            "strong": _latency_summary(strong_latencies),
        },
        "sentence_count_summary": _number_summary(
            [record["repetition"]["sentence_count"] for record in records]
        ),
        "small_summary_token_proxy_summary": _number_summary(
            [
                record["token_cost_proxy"]["estimated_small_completion_tokens"]
                for record in records
            ]
        ),
        "token_cost_proxy_summary": {
            "estimated_prompt_tokens": prompt_tokens_total,
            "estimated_small_completion_tokens": small_tokens_total,
            "estimated_strong_completion_tokens": strong_tokens_total,
            "estimated_total_tokens": prompt_tokens_total + small_tokens_total + strong_tokens_total,
        },
        "manual_review_candidates": manual_review_candidates,
        "not_for_training": True,
        "production_result_replaced": False,
        "prompt_version_changed": False,
        "training_run": False,
        "teacher_collect_run": False,
        "grpo_run": False,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    report = asyncio.run(_run(args))
    print(
        json.dumps(
            {
                "output": report["output"],
                "report": report["report"],
                "session_count": report["session_count"],
                "eligible_session_count": report["eligible_session_count"],
                "skipped_session_count": report["skipped_session_count"],
                "fallback_rate": report["fallback_rate"],
                "echo_rate": report["echo_rate"],
                "format_issue_rate": report["format_issue_rate"],
                "empty_rate": report["empty_rate"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
