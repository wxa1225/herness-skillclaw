#!/usr/bin/env python3
"""Probe GRPO reward-v2 components on saved summaries without model calls."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolve_server.training.rewards import compute_grpo_reward_components  # noqa: E402
from evolve_server.pipeline.summarizer import build_session_trajectory  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only GRPO reward-v2 probe for saved summary JSONL.")
    parser.add_argument("--spotcheck-jsonl", required=True)
    parser.add_argument("--gold-data", required=True)
    parser.add_argument("--segment-data", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-field", default="small_summary")
    parser.add_argument("--comparison-field", default="strong_summary")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reward-dense-weight", type=float, default=0.20)
    parser.add_argument("--reward-reference-weight", type=float, default=0.60)
    parser.add_argument("--reward-structure-weight", type=float, default=0.20)
    parser.add_argument("--reward-quality-penalty-weight", type=float, default=0.25)
    return parser.parse_args()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(record, dict):
                rows.append(record)
    return rows


def _index_gold(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for record in records:
        for key in ("episode_id", "session_id", "source_session_id"):
            value = str(record.get(key) or "").strip()
            if value and value not in index:
                index[value] = record
    return index


def _find_gold(record: dict[str, Any], gold_index: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    for key in ("episode_id", "session_id", "source_session_id"):
        value = str(record.get(key) or "").strip()
        if value in gold_index:
            return gold_index[value]
    return None


def _find_record(record: dict[str, Any], index: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    for key in ("episode_id", "session_id", "source_session_id"):
        value = str(record.get(key) or "").strip()
        if value in index:
            return index[value]
    return None


def _avg(values: list[float]) -> float:
    return round(mean(values), 6) if values else 0.0


def _component_scores(
    *,
    summary: str,
    trajectory: str,
    gold_summary: str,
    weights: dict[str, float],
    quality_penalty_weight: float,
) -> dict[str, Any]:
    return compute_grpo_reward_components(
        summary,
        trajectory,
        gold_summary,
        weights=weights,
        quality_penalty_weight=quality_penalty_weight,
    )


def _penalty_hit_counts(rows: list[dict[str, Any]], label: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        penalties = row[label]["quality_penalties"]
        for name, payload in penalties.items():
            if payload.get("flag"):
                counts[name] += 1
    return dict(counts)


def main() -> int:
    args = _parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"output already exists: {output}")

    spotcheck_rows = _load_jsonl(Path(args.spotcheck_jsonl))
    if args.limit > 0:
        spotcheck_rows = spotcheck_rows[: args.limit]
    gold_index = _index_gold(_load_jsonl(Path(args.gold_data)))
    segment_index = _index_gold(_load_jsonl(Path(args.segment_data))) if args.segment_data else {}
    weights = {
        "dense_proxy": args.reward_dense_weight,
        "reference": args.reward_reference_weight,
        "structure": args.reward_structure_weight,
    }

    probed: list[dict[str, Any]] = []
    missing_gold: list[str] = []
    for record in spotcheck_rows:
        gold = _find_gold(record, gold_index)
        small_summary = str(record.get(args.summary_field) or "")
        comparison_summary = str(record.get(args.comparison_field) or "")
        gold_like_source = "gold_data"
        if gold is None:
            segment = _find_record(record, segment_index)
            if segment is None or not comparison_summary.strip():
                missing_gold.append(str(record.get("episode_id") or record.get("session_id")))
                continue
            trajectory = build_session_trajectory(segment)
            gold_summary = comparison_summary
            gold_like_source = "comparison_summary_fallback"
        else:
            trajectory = str(gold.get("trajectory") or "")
            gold_summary = str(gold.get("gold_summary") or "")

        small = _component_scores(
            summary=small_summary,
            trajectory=trajectory,
            gold_summary=gold_summary,
            weights=weights,
            quality_penalty_weight=args.reward_quality_penalty_weight,
        )
        comparison = _component_scores(
            summary=comparison_summary,
            trajectory=trajectory,
            gold_summary=gold_summary,
            weights=weights,
            quality_penalty_weight=args.reward_quality_penalty_weight,
        )
        gold_like = _component_scores(
            summary=gold_summary,
            trajectory=trajectory,
            gold_summary=gold_summary,
            weights=weights,
            quality_penalty_weight=args.reward_quality_penalty_weight,
        )
        probed.append(
            {
                "episode_id": record.get("episode_id") or (gold or {}).get("episode_id"),
                "session_id": record.get("session_id") or (gold or {}).get("session_id"),
                "source_session_id": record.get("source_session_id") or (gold or {}).get("source_session_id"),
                "task_id": record.get("task_id") or (gold or {}).get("task_id"),
                "stratum": record.get("stratum") or ((gold or {}).get("metadata") or {}).get("stratum"),
                "gold_like_source": gold_like_source,
                "small": small,
                "comparison": comparison,
                "gold_like": gold_like,
                "comparison_field": args.comparison_field,
                "small_vs_comparison_delta": round(small["final_reward"] - comparison["final_reward"], 6),
                "small_vs_gold_like_delta": round(small["final_reward"] - gold_like["final_reward"], 6),
            }
        )

    if missing_gold:
        raise SystemExit(f"missing gold records for: {missing_gold}")

    small_rewards = [row["small"]["final_reward"] for row in probed]
    comparison_rewards = [row["comparison"]["final_reward"] for row in probed]
    gold_rewards = [row["gold_like"]["final_reward"] for row in probed]
    summary = {
        "spotcheck_jsonl": args.spotcheck_jsonl,
        "gold_data": args.gold_data,
        "summary_field": args.summary_field,
        "comparison_field": args.comparison_field,
        "reward_weights": weights,
        "reward_quality_penalty_weight": args.reward_quality_penalty_weight,
        "record_count": len(probed),
        "small_avg_final_reward": _avg(small_rewards),
        "comparison_avg_final_reward": _avg(comparison_rewards),
        "gold_like_avg_final_reward": _avg(gold_rewards),
        "comparison_beats_small_count": sum(
            1 for row in probed if row["comparison"]["final_reward"] > row["small"]["final_reward"]
        ),
        "gold_like_beats_small_count": sum(
            1 for row in probed if row["gold_like"]["final_reward"] > row["small"]["final_reward"]
        ),
        "small_penalty_hit_counts": _penalty_hit_counts(probed, "small"),
        "comparison_penalty_hit_counts": _penalty_hit_counts(probed, "comparison"),
        "gold_like_penalty_hit_counts": _penalty_hit_counts(probed, "gold_like"),
        "provider_called": False,
        "training_run": False,
        "teacher_collect_run": False,
        "grpo_run": False,
        "prompt_version_changed": False,
    }
    report = {"summary": summary, "records": probed}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
