#!/usr/bin/env python3
"""Build shadow/canary readiness and cost-estimation reports.

The report is derived from existing offline artifacts only. It does not run
models, change configuration, or claim production deployment.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"{path}: expected JSON object")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _metric_by_label(final_eval: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = final_eval.get("paired_comparison", {}).get("metrics") or []
    return {str(item.get("model_or_setting")): item for item in metrics if isinstance(item, dict)}


def _route_by_name(reliability_eval: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = reliability_eval.get("routing_replay", {}).get("metrics") or []
    return {str(item.get("route")): item for item in metrics if isinstance(item, dict)}


def _factual_by_label(reliability_eval: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = reliability_eval.get("factual_judge", {}).get("metrics") or {}
    return {str(key): value for key, value in metrics.items() if isinstance(value, dict)}


def _estimate_cost(
    final_eval: dict[str, Any],
    reliability_eval: dict[str, Any],
    *,
    strong_cost_multiplier: float,
) -> dict[str, Any]:
    by_label = _metric_by_label(final_eval)
    by_route = _route_by_name(reliability_eval)
    base = by_label.get("base", {})
    post = by_label.get("sft_v31_postprocess", {})
    strict_route = by_route.get("small_first_quality_and_factual_gate", {})

    strong_tokens = float(base.get("avg_total_token_proxy") or 0.0)
    small_tokens = float(post.get("avg_total_token_proxy") or 0.0)
    fallback_rate = float(strict_route.get("fallback_rate") or 0.0)
    strong_only_units = strong_tokens * strong_cost_multiplier
    small_first_units = small_tokens + fallback_rate * strong_tokens * strong_cost_multiplier
    reduction_rate = (strong_only_units - small_first_units) / strong_only_units if strong_only_units else 0.0

    return {
        "assumption": {
            "unit": "relative token-cost unit",
            "strong_model_cost_multiplier": strong_cost_multiplier,
            "note": "Set the multiplier from provider price tables before reporting currency cost.",
        },
        "strong_only_avg_cost_units": round(strong_only_units, 6),
        "small_first_quality_and_factual_gate_avg_cost_units": round(small_first_units, 6),
        "estimated_cost_reduction_rate": round(reduction_rate, 6),
        "fallback_rate": fallback_rate,
        "strong_call_avoidance_rate": float(strict_route.get("strong_call_avoidance_rate") or 0.0),
        "base_avg_total_token_proxy": strong_tokens,
        "small_avg_total_token_proxy": small_tokens,
    }


def _build_readiness(final_eval: dict[str, Any], reliability_eval: dict[str, Any]) -> dict[str, Any]:
    by_label = _metric_by_label(final_eval)
    by_route = _route_by_name(reliability_eval)
    factual = _factual_by_label(reliability_eval)
    post = by_label.get("sft_v31_postprocess", {})
    strict_route = by_route.get("small_first_quality_and_factual_gate", {})
    post_factual = factual.get("sft_v31_postprocess", {})

    gates = [
        {
            "name": "structural_clean_rate",
            "value": float(post.get("clean_rate") or 0.0),
            "threshold": 0.95,
            "pass": float(post.get("clean_rate") or 0.0) >= 0.95,
        },
        {
            "name": "factual_pass_rate",
            "value": float(post_factual.get("pass_rate") or 0.0),
            "threshold": 0.85,
            "pass": float(post_factual.get("pass_rate") or 0.0) >= 0.85,
        },
        {
            "name": "fallback_rate",
            "value": float(strict_route.get("fallback_rate") or 0.0),
            "threshold": 0.20,
            "pass": float(strict_route.get("fallback_rate") or 0.0) <= 0.20,
        },
        {
            "name": "echo_tool_trace_count",
            "value": int(post.get("echo_tool_trace") or 0),
            "threshold": 0,
            "pass": int(post.get("echo_tool_trace") or 0) == 0,
        },
        {
            "name": "missing_concrete_evidence_count",
            "value": int(post.get("missing_concrete_evidence") or 0),
            "threshold": 0,
            "pass": int(post.get("missing_concrete_evidence") or 0) == 0,
        },
    ]
    recommendation = "ready_for_shadow_replay"
    if not all(item["pass"] for item in gates):
        recommendation = "needs_more_offline_review"
    return {
        "recommendation": recommendation,
        "not_production_ready": True,
        "reason": "Offline gates pass for shadow replay, but provider-backed canary and manual factual spot-check are still required before production replacement.",
        "gates": gates,
        "shadow_plan": [
            "Run small summarizer in shadow mode without replacing production output.",
            "Log quality gate, factual judge, postprocess action, fallback decision, latency, and token proxies.",
            "Manually review fallback and low-factual-score samples before canary.",
            "Canary only after shadow metrics match offline acceptance and fallback thresholds.",
        ],
        "key_metrics": {
            "structural_clean_rate": float(post.get("clean_rate") or 0.0),
            "factual_pass_rate": float(post_factual.get("pass_rate") or 0.0),
            "small_accept_rate_with_quality_and_factual_gate": float(strict_route.get("small_accept_rate") or 0.0),
            "fallback_rate_with_quality_and_factual_gate": float(strict_route.get("fallback_rate") or 0.0),
            "avg_latency_ms": float(post.get("avg_latency_ms") or 0.0),
            "p95_latency_ms": float(post.get("p95_latency_ms") or 0.0),
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--final-eval", default="")
    parser.add_argument("--reliability-eval", default="")
    parser.add_argument("--strong-cost-multiplier", type=float, default=10.0)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    final_path = Path(args.final_eval) if args.final_eval else ROOT / f"records/agent_summarizer_final_eval_{args.run_id}.json"
    reliability_path = (
        Path(args.reliability_eval)
        if args.reliability_eval
        else ROOT / f"records/agent_summarizer_reliability_eval_{args.run_id}.json"
    )
    if not final_path.exists():
        raise SystemExit(f"missing final eval: {final_path}")
    if not reliability_path.exists():
        raise SystemExit(f"missing reliability eval: {reliability_path}")

    final_eval = _read_json(final_path)
    reliability_eval = _read_json(reliability_path)
    report = {
        "run_id": args.run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "scope": "shadow_canary_readiness_and_cost_estimation",
        "boundaries": {
            "training_run": False,
            "teacher_collect_run": False,
            "provider_called": False,
            "production_config_changed": False,
            "production_deployment_claimed": False,
        },
        "source_artifacts": {
            "final_eval": str(final_path.relative_to(ROOT)) if final_path.is_relative_to(ROOT) else str(final_path),
            "reliability_eval": str(reliability_path.relative_to(ROOT))
            if reliability_path.is_relative_to(ROOT)
            else str(reliability_path),
        },
        "readiness": _build_readiness(final_eval, reliability_eval),
        "cost_estimation": _estimate_cost(
            final_eval,
            reliability_eval,
            strong_cost_multiplier=max(0.0, float(args.strong_cost_multiplier)),
        ),
    }
    output_path = Path(args.output) if args.output else ROOT / f"records/agent_summarizer_readiness_{args.run_id}.json"
    _write_json(output_path, report)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
