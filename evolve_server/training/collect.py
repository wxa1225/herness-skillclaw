"""CLI: Collect gold summaries for GRPO training.

Usage:
    python -m evolve_server.training.collect \
        --model gpt-4o \
        --base-url https://api.openai.com/v1 \
        --api-key $OPENAI_API_KEY \
        --input-sessions sessions.jsonl \
        --output data/grpo_gold_summaries.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from .data_collector import collect_gold_summaries_batch, save_gold_data
from .episodes import EPISODE_CANDIDATE_POLICY_VERSION, plan_episode_collect_inputs
from .segments import plan_task_segments
from ..core.llm_client import AsyncLLMClient

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect gold summaries for GRPO training")
    parser.add_argument("--model", required=True, help="Strong model for gold generation")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--input-sessions", required=True, help="JSONL file of session data")
    parser.add_argument("--output", default="data/grpo_gold_summaries.jsonl")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="Maximum sessions to collect; 0 means all")
    parser.add_argument(
        "--exclude-session-ids-from",
        action="append",
        default=[],
        help="JSONL file(s) whose session_id/id values are excluded before --limit is applied",
    )
    parser.add_argument(
        "--include-session-id",
        action="append",
        default=[],
        help="Collect only the given session_id value(s), preserving input order. Repeatable.",
    )
    parser.add_argument(
        "--segment-mode",
        choices=["none", "user-task"],
        default="none",
        help="Optionally collect user-task segments instead of raw sessions.",
    )
    parser.add_argument(
        "--include-segment-id",
        action="append",
        default=[],
        help="With --segment-mode user-task, collect only the given segment_id value(s). Repeatable.",
    )
    parser.add_argument(
        "--segment-limit",
        type=int,
        default=0,
        help="With --segment-mode user-task, maximum segments to collect after session filtering; 0 means all.",
    )
    parser.add_argument(
        "--episode-mode",
        choices=["none", "task-episode"],
        default="none",
        help="Optionally plan task_episode_v1 units instead of raw sessions or user-task segments.",
    )
    parser.add_argument(
        "--candidate-policy",
        choices=["none", "auto-collect"],
        default="none",
        help="With --episode-mode task-episode, select collect candidates by policy.",
    )
    parser.add_argument(
        "--include-episode-id",
        action="append",
        default=[],
        help="With --episode-mode task-episode, collect only the given episode_id value(s). Repeatable.",
    )
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=0,
        help="With --episode-mode task-episode, maximum selected episodes after policy filtering; 0 means all.",
    )
    parser.add_argument(
        "--sample-auto",
        type=int,
        default=0,
        help="With --candidate-policy auto-collect, deterministic sample size for auto collect candidates.",
    )
    parser.add_argument("--sample-seed", default=EPISODE_CANDIDATE_POLICY_VERSION)
    parser.add_argument("--examples", type=int, default=5, help="Maximum dry-run examples to include")
    parser.add_argument("--min-review-chars", type=int, default=600)
    parser.add_argument("--min-filter-chars", type=int, default=420)
    parser.add_argument("--max-episode-turns", type=int, default=4)
    parser.add_argument("--max-episode-chars", type=int, default=2500)
    parser.add_argument("--max-episode-tokens", type=int, default=650)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the filtered collection plan without calling the teacher or writing output",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing output JSONL. By default, existing outputs are rejected.",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def load_sessions(path: str) -> list[dict]:
    sessions: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sessions.append(json.loads(line))
    return sessions


def _record_session_id(record: dict[str, Any]) -> str:
    return str(record.get("session_id") or record.get("id") or "").strip()


def _clean_session_ids(values: list[str]) -> set[str]:
    return {str(value or "").strip() for value in values if str(value or "").strip()}


def load_excluded_session_ids(paths: list[str]) -> tuple[set[str], dict[str, Any]]:
    """Load session ids from JSONL files used as exclusion sources."""
    excluded: set[str] = set()
    sources: list[dict[str, Any]] = []
    for path in paths:
        p = Path(path)
        source = {
            "path": str(p),
            "exists": p.exists(),
            "session_ids": 0,
            "invalid_lines": 0,
        }
        if not p.exists():
            sources.append(source)
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    source["invalid_lines"] += 1
                    continue
                if not isinstance(record, dict):
                    source["invalid_lines"] += 1
                    continue
                session_id = _record_session_id(record)
                if session_id:
                    excluded.add(session_id)
                    source["session_ids"] += 1
        sources.append(source)
    return excluded, {"total_excluded_session_ids": len(excluded), "sources": sources}


def plan_collect_sessions(
    sessions: list[dict[str, Any]],
    *,
    include_session_ids: set[str] | None = None,
    exclude_session_ids: set[str] | None = None,
    limit: int = 0,
    preview: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter sessions for collection and return a read-only plan report."""
    include_session_ids = include_session_ids or set()
    exclude_session_ids = exclude_session_ids or set()
    available: list[dict[str, Any]] = []
    included_seen: set[str] = set()
    excluded_ids: list[str] = []
    skipped_by_include_count = 0
    missing_session_id_count = 0
    seen_ids: set[str] = set()
    duplicate_input_session_ids: set[str] = set()

    for session in sessions:
        session_id = _record_session_id(session)
        if not session_id:
            missing_session_id_count += 1
        elif session_id in seen_ids:
            duplicate_input_session_ids.add(session_id)
        elif session_id:
            seen_ids.add(session_id)

        if include_session_ids and session_id not in include_session_ids:
            skipped_by_include_count += 1
            continue

        if session_id and session_id in exclude_session_ids:
            excluded_ids.append(session_id)
            continue
        if session_id:
            included_seen.add(session_id)
        available.append(session)

    missing_include_session_ids = sorted(include_session_ids - included_seen - exclude_session_ids)
    include_excluded_session_ids = sorted(include_session_ids & exclude_session_ids)
    selected = available[: int(limit)] if int(limit) > 0 else available
    report = {
        "input_sessions": len(sessions),
        "include_session_ids": len(include_session_ids),
        "skipped_by_include": skipped_by_include_count,
        "exclude_session_ids": len(exclude_session_ids),
        "excluded_by_session_id": len(excluded_ids),
        "included_but_excluded": len(include_excluded_session_ids),
        "available_after_exclusions": len(available),
        "limit": max(0, int(limit)),
        "selected_sessions": len(selected),
        "missing_session_id_count": missing_session_id_count,
        "duplicate_input_session_ids": sorted(duplicate_input_session_ids)[: max(0, preview)],
        "missing_include_session_ids_preview": missing_include_session_ids[: max(0, preview)],
        "include_excluded_session_ids_preview": include_excluded_session_ids[: max(0, preview)],
        "excluded_session_ids_preview": excluded_ids[: max(0, preview)],
        "selected_session_ids_preview": [_record_session_id(session) for session in selected[: max(0, preview)]],
        "writes_files": False,
        "calls_teacher": False,
    }
    return selected, report


async def main():
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )

    sessions = load_sessions(args.input_sessions)
    included_ids = _clean_session_ids(args.include_session_id)
    included_segment_ids = _clean_session_ids(args.include_segment_id)
    included_episode_ids = _clean_session_ids(args.include_episode_id)
    excluded_ids, exclude_report = load_excluded_session_ids(args.exclude_session_ids_from)
    if args.segment_mode != "none" and args.episode_mode != "none":
        logger.error("--segment-mode and --episode-mode are mutually exclusive")
        raise SystemExit(1)
    if args.candidate_policy != "none" and args.episode_mode != "task-episode":
        logger.error("--candidate-policy requires --episode-mode task-episode")
        raise SystemExit(1)
    if included_episode_ids and args.episode_mode != "task-episode":
        logger.error("--include-episode-id requires --episode-mode task-episode")
        raise SystemExit(1)
    if args.sample_auto and args.candidate_policy != "auto-collect":
        logger.error("--sample-auto requires --candidate-policy auto-collect")
        raise SystemExit(1)
    sessions, collect_plan = plan_collect_sessions(
        sessions,
        include_session_ids=included_ids,
        exclude_session_ids=excluded_ids,
        limit=args.limit,
        preview=args.examples,
    )
    collect_inputs = sessions
    if args.episode_mode == "task-episode":
        collect_inputs, episode_plan = plan_episode_collect_inputs(
            sessions,
            candidate_policy=args.candidate_policy,
            include_episode_ids=included_episode_ids,
            episode_limit=args.episode_limit,
            examples=args.examples,
            min_review_chars=args.min_review_chars,
            min_filter_chars=args.min_filter_chars,
            max_episode_turns=args.max_episode_turns,
            max_episode_chars=args.max_episode_chars,
            max_episode_tokens=args.max_episode_tokens,
            sample_auto=args.sample_auto,
            sample_seed=args.sample_seed,
        )
        collect_plan["episode_plan"] = episode_plan
    elif args.segment_mode == "user-task":
        collect_inputs, segment_plan = plan_task_segments(
            sessions,
            include_segment_ids=included_segment_ids,
            limit=args.segment_limit,
            preview=args.examples,
        )
        collect_plan["segment_plan"] = segment_plan
    collect_plan.update(
        {
            "input_sessions_path": args.input_sessions,
            "output_path": args.output,
            "segment_mode": args.segment_mode,
            "episode_mode": args.episode_mode,
            "candidate_policy": args.candidate_policy,
            "append": args.append,
            "dry_run": args.dry_run,
            "exclude_report": exclude_report,
        }
    )
    logger.info(
        "Loaded %d candidate sessions from %s; selected %d collect input(s) after planning",
        collect_plan["input_sessions"],
        args.input_sessions,
        len(collect_inputs),
    )
    if args.dry_run:
        print(json.dumps(collect_plan, indent=2, ensure_ascii=False))
        return
    if args.episode_mode == "task-episode" and args.candidate_policy == "none" and not included_episode_ids:
        logger.error(
            "Episode collect without a candidate policy is unsafe. "
            "Use --candidate-policy auto-collect or target explicit --include-episode-id values."
        )
        raise SystemExit(1)

    output_path = Path(args.output)
    if output_path.exists() and not args.append:
        logger.error(
            "Output file already exists: %s. Use a new --output path, or pass --append explicitly.",
            output_path,
        )
        raise SystemExit(1)

    llm = AsyncLLMClient(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
    )

    all_records: list[dict] = []
    for i in range(0, len(collect_inputs), args.batch_size):
        batch = collect_inputs[i : i + args.batch_size]
        records = await collect_gold_summaries_batch(llm, batch, teacher_model=args.model)
        save_gold_data(records, args.output)
        all_records.extend(records)
        logger.info("Collected %d/%d gold summaries", len(all_records), len(collect_inputs))

    logger.info("Done. Total gold summaries: %d", len(all_records))


if __name__ == "__main__":
    asyncio.run(main())
