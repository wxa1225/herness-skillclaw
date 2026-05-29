#!/usr/bin/env python3
"""Relabel existing gold or candidate episodes with concise grounded summaries.

This script is opt-in for trajectory_summary_v6_concise_grounded and does not
change the default training/collect prompt version.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evolve_server.core.llm_client import AsyncLLMClient
from evolve_server.pipeline.summarizer import (
    CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
    build_session_trajectory,
    build_concise_grounded_summary_messages,
)

LOGGER = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise SystemExit(f"{path}:{line_no}: expected JSON object")
            records.append(value)
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _metadata(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata")
    return dict(metadata) if isinstance(metadata, dict) else {}


def _field(record: dict[str, Any], key: str) -> Any:
    metadata = record.get("metadata")
    if isinstance(metadata, dict) and key in metadata:
        return metadata.get(key)
    return record.get(key)


def _source_id(record: dict[str, Any]) -> str:
    return _clean_text(record.get("episode_id") or record.get("session_id") or record.get("id"))


def _normalize_input_record(record: dict[str, Any]) -> dict[str, Any]:
    metadata = _metadata(record)
    trajectory = _clean_text(record.get("trajectory") or record.get("_trajectory"))
    if not trajectory and isinstance(record.get("turns"), list):
        trajectory = _clean_text(build_session_trajectory(record))
    session_id = _clean_text(record.get("session_id") or record.get("id"))
    if not trajectory:
        raise ValueError(f"missing trajectory for {_source_id(record) or '(unknown)'}")
    if not session_id:
        session_id = _source_id(record)

    normalized = {
        **record,
        "session_id": session_id,
        "trajectory": trajectory,
        "metadata": metadata,
    }
    return normalized


async def _collect_one(
    llm: AsyncLLMClient,
    record: dict[str, Any],
    *,
    teacher_model: str,
    prompt_version: str,
) -> dict[str, Any]:
    normalized = _normalize_input_record(record)
    source_metadata = _metadata(normalized)
    collected_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    summary = await llm.chat(
        build_concise_grounded_summary_messages(normalized["trajectory"]),
        max_tokens=768,
        temperature=0.1,
    )
    summary = _clean_text(summary)
    metadata = {
        **source_metadata,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "teacher_model": teacher_model,
        "summarizer_prompt_version": prompt_version,
        "collected_at": collected_at,
        "concise_relabel_source_prompt_version": _clean_text(
            normalized.get("summarizer_prompt_version")
            or source_metadata.get("summarizer_prompt_version")
        ),
        "concise_relabel_source_teacher_model": _clean_text(
            normalized.get("teacher_model") or source_metadata.get("teacher_model")
        ),
    }

    output = {
        **normalized,
        "gold_summary": summary,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "teacher_model": teacher_model,
        "summarizer_prompt_version": prompt_version,
        "collected_at": collected_at,
        "metadata": metadata,
    }
    for key in (
        "source_session_id",
        "episode_id",
        "episode_index",
        "episode_count",
        "segment_ids",
        "segment_indices",
        "episode_merge_reason",
        "source_segment_unit",
        "evidence_flags",
        "candidate_policy_version",
        "candidate_bucket",
        "candidate_reason",
        "task_id",
        "stratum",
    ):
        value = normalized.get(key, source_metadata.get(key))
        if value not in (None, "", [], {}):
            output[key] = value
            metadata[key] = value
    return output


async def _collect_all(args: argparse.Namespace, inputs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    llm = AsyncLLMClient(api_key=args.api_key, base_url=args.base_url, model=args.model)
    collected: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for offset in range(0, len(inputs), args.batch_size):
        batch = inputs[offset : offset + args.batch_size]
        results = await asyncio.gather(
            *[
                _collect_one(
                    llm,
                    record,
                    teacher_model=args.model,
                    prompt_version=args.prompt_version,
                )
                for record in batch
            ],
            return_exceptions=True,
        )
        for record, result in zip(batch, results):
            if isinstance(result, BaseException):
                failures.append(
                    {
                        "session_id": _clean_text(record.get("session_id") or record.get("id")),
                        "episode_id": _clean_text(record.get("episode_id") or _field(record, "episode_id")),
                        "error": str(result),
                    }
                )
                LOGGER.warning("Relabel failed for %s: %s", _source_id(record), result)
                continue
            if _clean_text(result.get("gold_summary")):
                collected.append(result)
        LOGGER.info("Collected %d/%d concise relabels", len(collected), len(inputs))
    return collected, failures


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-gold", help="Existing gold JSONL to relabel.")
    source.add_argument("--input-sessions", help="Candidate/session JSONL to label with concise gold.")
    parser.add_argument("--output-gold", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--prompt-version", default=CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION)
    parser.add_argument("--expect-input-count", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Maximum records to relabel; 0 means all.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )
    if args.prompt_version != CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION:
        raise SystemExit(
            f"unsupported prompt version for this script: {args.prompt_version!r}; "
            f"expected {CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION!r}"
        )
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if not _clean_text(args.api_key):
        raise SystemExit("--api-key is required and must be non-empty")

    source_path = Path(args.input_gold or args.input_sessions)
    output_path = Path(args.output_gold)
    report_path = Path(args.report)
    if output_path.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {output_path}")
    if report_path.exists():
        raise SystemExit(f"report exists, refusing to overwrite: {report_path}")
    if not source_path.exists():
        raise SystemExit(f"input does not exist: {source_path}")

    records = _read_jsonl(source_path)
    input_count = len(records)
    if args.expect_input_count and input_count != args.expect_input_count:
        raise SystemExit(
            f"input count mismatch for {source_path}: expected {args.expect_input_count}, got {input_count}"
        )
    selected = records[: args.limit] if args.limit and args.limit > 0 else records
    selected_count = len(selected)
    collected, failures = asyncio.run(_collect_all(args, selected))
    _write_jsonl(output_path, collected)
    report = {
        "input_path": str(source_path),
        "output_gold": str(output_path),
        "input_mode": "gold" if args.input_gold else "sessions",
        "input_count": input_count,
        "limit": max(0, int(args.limit)),
        "selected_count": selected_count,
        "collected_count": len(collected),
        "failure_count": len(failures),
        "failures": failures,
        "teacher_model": args.model,
        "base_url": args.base_url,
        "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "summarizer_prompt_version": args.prompt_version,
        "writes_gold": True,
        "teacher_collect_topup_run": False,
        "training_run": False,
        "grpo_run": False,
        "prompt_version_changed_from_default": True,
    }
    _write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
