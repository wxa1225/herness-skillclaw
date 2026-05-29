#!/usr/bin/env python3
"""Offline replay for deterministic summary postprocessing.

This script intentionally does not call any model or provider. It rewrites only
the replay output rows, preserving the original prediction in
``original_summary``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolve_server.pipeline.summary_postprocess import JUNK_MARKER_RE, postprocess_summary  # noqa: E402
from evolve_server.training.rewards import compute_grpo_reward_components  # noqa: E402
from scripts.scan_concise_gold_quality import scan_summary  # noqa: E402


INCOMPLETE_ISSUES = {
    "open_backtick",
    "ends_with_connector",
    "hanging_punctuation",
    "incomplete_clause",
    "unmatched_quote",
    "unmatched_parenthesis",
}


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
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _token_proxy(text: str) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[index])


def _avg(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _load_eval_gold(path: Path) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = _read_jsonl(path)
    by_idx = {idx: row for idx, row in enumerate(rows)}
    by_episode = {str(row.get("episode_id") or ""): row for row in rows if row.get("episode_id")}
    return by_idx, by_episode


def _gold_for_prediction(
    row: dict[str, Any],
    by_idx: dict[int, dict[str, Any]],
    by_episode: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    idx = row.get("idx")
    if isinstance(idx, int) and idx in by_idx:
        return by_idx[idx]
    episode_id = str(row.get("episode_id") or "")
    if episode_id and episode_id in by_episode:
        return by_episode[episode_id]
    return {}


def _reward_for_summary(summary: str, row: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    trajectory = str(gold.get("trajectory") or row.get("trajectory") or "")
    gold_summary = str(gold.get("gold_summary") or row.get("gold_summary") or "")
    return compute_grpo_reward_components(
        summary,
        trajectory,
        gold_summary,
        quality_penalty_weight=0.25,
    )


def _quality_from_scan(summary: str, scan: dict[str, Any]) -> dict[str, Any]:
    hard = set(scan.get("hard_issues") or [])
    return {
        "empty": not bool(str(summary or "").strip()),
        "sentence_count": scan.get("sentence_count", 0),
        "repeated_sentence_count": scan.get("repeated_sentence_count", 0),
        "repeated_prefix_count": scan.get("repeated_prefix_count", 0),
        "max_high_signal_phrase_count": scan.get("max_high_signal_phrase_count", 0),
        "repeated_sentence": "repeated_sentence" in hard,
        "repeated_prefix": "repeated_prefix" in hard,
        "repeated_high_signal_phrase": "repeated_high_signal_phrase" in hard,
        "incomplete_ending": bool(hard & INCOMPLETE_ISSUES),
        "open_backtick": "open_backtick" in hard,
        "ends_with_connector": "ends_with_connector" in hard,
        "hanging_punctuation": "hanging_punctuation" in hard,
        "incomplete_clause": "incomplete_clause" in hard,
        "unsupported_skill_claim": "unsupported_skill_claim" in hard,
        "missing_concrete_evidence": "missing_concrete_evidence" in hard,
        "generic_template_phrase": "generic_template_phrase" in hard,
        "summary_token_proxy": _token_proxy(summary),
        "summary_chars": len(str(summary or "")),
    }


def _summarize(rows: list[dict[str, Any]], scans: list[dict[str, Any]], rewards: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    hard_issue_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    token_proxies: list[float] = []
    references: list[float] = []
    final_rewards: list[float] = []
    for row, scan, reward in zip(rows, scans, rewards, strict=True):
        hard_issue_counts.update(scan.get("hard_issues") or [])
        warning_counts.update(scan.get("warnings") or [])
        token_proxies.append(float(_token_proxy(str(row.get("summary") or ""))))
        references.append(float(reward.get("reference", 0.0)))
        final_rewards.append(float(reward.get("final_reward", 0.0)))
    rejected = sum(1 for scan in scans if scan.get("hard_issues"))
    return {
        "evaluated_count": total,
        "clean_count": total - rejected,
        "rejected_count": rejected,
        "hard_issue_counts": dict(sorted(hard_issue_counts.items())),
        "warning_counts": dict(sorted(warning_counts.items())),
        "repeated_sentence_count": hard_issue_counts.get("repeated_sentence", 0),
        "repeated_prefix_count": hard_issue_counts.get("repeated_prefix", 0),
        "repeated_high_signal_phrase_count": hard_issue_counts.get("repeated_high_signal_phrase", 0),
        "incomplete_ending_count": sum(
            1 for scan in scans if set(scan.get("hard_issues") or []) & INCOMPLETE_ISSUES
        ),
        "open_backtick_count": hard_issue_counts.get("open_backtick", 0),
        "ends_with_connector_count": hard_issue_counts.get("ends_with_connector", 0),
        "hanging_punctuation_count": hard_issue_counts.get("hanging_punctuation", 0),
        "token_proxy_avg": round(_avg(token_proxies), 6),
        "token_proxy_p95": round(_p95(token_proxies), 6),
        "reference_score_avg": round(_avg(references), 6),
        "reward_proxy_avg": round(_avg(final_rewards), 6),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-predictions", required=True)
    parser.add_argument("--eval-gold-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    input_path = Path(args.input_predictions)
    eval_gold_path = Path(args.eval_gold_data)
    output_path = Path(args.output)
    report_path = Path(args.report)
    if not input_path.exists():
        raise SystemExit(f"missing input predictions: {input_path}")
    if not eval_gold_path.exists():
        raise SystemExit(f"missing eval gold data: {eval_gold_path}")

    rows = _read_jsonl(input_path)
    by_idx, by_episode = _load_eval_gold(eval_gold_path)

    before_rows: list[dict[str, Any]] = []
    before_scans: list[dict[str, Any]] = []
    before_rewards: list[dict[str, Any]] = []
    after_rows: list[dict[str, Any]] = []
    after_scans: list[dict[str, Any]] = []
    after_rewards: list[dict[str, Any]] = []
    changed_episode_ids: list[str] = []
    changes: list[dict[str, Any]] = []

    for row in rows:
        gold = _gold_for_prediction(row, by_idx, by_episode)
        original_summary = str(row.get("summary") or "")
        before_scan = scan_summary(original_summary)
        before_reward = _reward_for_summary(original_summary, row, gold)
        before_rows.append(row)
        before_scans.append(before_scan)
        before_rewards.append(before_reward)

        postprocessed, metadata = postprocess_summary(original_summary)
        after_scan = scan_summary(postprocessed)
        after_reward = _reward_for_summary(postprocessed, row, gold)

        out = dict(row)
        out["original_summary"] = original_summary
        out["summary"] = postprocessed
        out["postprocess"] = metadata
        out["concise_scan"] = after_scan
        out["reward"] = after_reward
        out["quality"] = _quality_from_scan(postprocessed, after_scan)
        after_rows.append(out)
        after_scans.append(after_scan)
        after_rewards.append(after_reward)

        if metadata["changed"]:
            episode_id = str(row.get("episode_id") or "")
            changed_episode_ids.append(episode_id)
            changes.append(
                {
                    "idx": row.get("idx"),
                    "episode_id": episode_id,
                    "task_id": row.get("task_id"),
                    "stratum": row.get("stratum"),
                    "before_hard_issues": before_scan.get("hard_issues") or [],
                    "after_hard_issues": after_scan.get("hard_issues") or [],
                    "postprocess": metadata,
                    "before_token_proxy": _token_proxy(original_summary),
                    "after_token_proxy": _token_proxy(postprocessed),
                    "reference_delta": round(
                        float(after_reward.get("reference", 0.0)) - float(before_reward.get("reference", 0.0)),
                        6,
                    ),
                    "reward_delta": round(
                        float(after_reward.get("final_reward", 0.0)) - float(before_reward.get("final_reward", 0.0)),
                        6,
                    ),
                }
            )

    before_summary = _summarize(before_rows, before_scans, before_rewards)
    after_summary = _summarize(after_rows, after_scans, after_rewards)
    originally_failed = {
        str(row.get("episode_id") or "")
        for row, scan in zip(before_rows, before_scans, strict=True)
        if scan.get("hard_issues")
    }
    after_failed = {
        str(row.get("episode_id") or "")
        for row, scan in zip(after_rows, after_scans, strict=True)
        if scan.get("hard_issues")
    }
    report = {
        "input_predictions": str(input_path),
        "eval_gold_data": str(eval_gold_path),
        "output": str(output_path),
        "known_junk_marker_pattern": JUNK_MARKER_RE.pattern,
        "before": before_summary,
        "after": after_summary,
        "delta": {
            "clean_count": after_summary["clean_count"] - before_summary["clean_count"],
            "rejected_count": after_summary["rejected_count"] - before_summary["rejected_count"],
            "token_proxy_avg": round(after_summary["token_proxy_avg"] - before_summary["token_proxy_avg"], 6),
            "token_proxy_p95": round(after_summary["token_proxy_p95"] - before_summary["token_proxy_p95"], 6),
            "reference_score_avg": round(after_summary["reference_score_avg"] - before_summary["reference_score_avg"], 6),
            "reward_proxy_avg": round(after_summary["reward_proxy_avg"] - before_summary["reward_proxy_avg"], 6),
        },
        "changed_count": len(changes),
        "changed_episode_ids": changed_episode_ids,
        "originally_failed_episode_ids": sorted(originally_failed),
        "after_failed_episode_ids": sorted(after_failed),
        "all_original_failed_cases_recovered": not bool(originally_failed & after_failed),
        "changes": changes,
    }

    _write_jsonl(output_path, after_rows)
    _write_json(report_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
