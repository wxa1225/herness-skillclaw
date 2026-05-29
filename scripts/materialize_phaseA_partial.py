#!/usr/bin/env python3
"""Materialize partial Phase A raw/candidate artifacts from a blocked checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolve_server.training.episodes import plan_episode_collect_inputs
from scripts.run_realpilot_phaseA import (
    TASK_STATUS_CANDIDATE_ELIGIBLE,
    add_candidate_source_metadata,
    enriched_session,
    filter_candidate_policy_eligible,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _task_id(value: dict[str, Any]) -> str:
    return str(value.get("task_id") or "").strip()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-output", required=True, type=Path)
    parser.add_argument("--candidate-output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    for path in (args.checkpoint, args.manifest):
        if not path.exists():
            raise SystemExit(f"required input does not exist: {path}")
    for path in (args.raw_output, args.candidate_output, args.report):
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing output: {path}")

    checkpoint = _read_json(args.checkpoint)
    manifest = _read_jsonl(args.manifest)
    tasks_by_id = {_task_id(task): task for task in manifest}
    completed = checkpoint.get("completed")
    if not isinstance(completed, list):
        raise SystemExit("checkpoint missing completed list")

    status_counts = Counter(str(item.get("task_collection_status") or "") for item in completed if isinstance(item, dict))
    selected_items: list[dict[str, Any]] = []
    skipped_missing_task: list[str] = []
    for item in completed:
        if not isinstance(item, dict):
            continue
        if str(item.get("task_collection_status") or "") != TASK_STATUS_CANDIDATE_ELIGIBLE:
            continue
        session_json = str(item.get("session_json") or "").strip()
        if not session_json:
            continue
        task_id = _task_id(item)
        task = tasks_by_id.get(task_id)
        if task is None:
            skipped_missing_task.append(task_id)
            continue
        selected_items.append({**item, "task": task})

    raw_sessions = [enriched_session(item, args.raw_output) for item in selected_items]
    _write_jsonl(args.raw_output, raw_sessions)

    selected_candidates, collect_plan = plan_episode_collect_inputs(
        raw_sessions,
        candidate_policy="auto-collect",
        examples=10,
    )
    before_task_status_filter = len(selected_candidates)
    selected_candidates = filter_candidate_policy_eligible(selected_candidates, raw_sessions)
    collect_plan["timeout_policy_filtered_candidates"] = before_task_status_filter - len(selected_candidates)
    collect_plan["task_collection_status_filtered_candidates"] = before_task_status_filter - len(selected_candidates)

    paths = {
        "raw_out": args.raw_output,
        "candidate_plan": args.report,
    }
    selected_candidates = add_candidate_source_metadata(selected_candidates, raw_sessions, paths)
    _write_jsonl(args.candidate_output, selected_candidates)

    materialized_strata = Counter(
        str(session.get("stratum") or (session.get("metadata") or {}).get("stratum") or "")
        for session in raw_sessions
    )
    candidate_strata = Counter(str(candidate.get("stratum") or "") for candidate in selected_candidates)
    report = {
        "run_id": args.run_id,
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "raw_output": str(args.raw_output),
        "candidate_output": str(args.candidate_output),
        "source_completed_count": len(completed),
        "source_status_counts": dict(sorted(status_counts.items())),
        "materialized_raw_count": len(raw_sessions),
        "materialized_candidate_count": len(selected_candidates),
        "materialized_stratum_counts": dict(sorted(materialized_strata.items())),
        "candidate_stratum_counts": dict(sorted(candidate_strata.items())),
        "skipped_missing_task_ids": skipped_missing_task,
        "collect_plan": collect_plan,
        "selection_policy": "completed session_json present and task_collection_status=candidate_policy_eligible only",
        "teacher_collect_run": False,
        "training_run": False,
        "grpo_run": False,
    }
    _write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
