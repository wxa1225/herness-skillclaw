"""CLI: train the summarizer small model.

Target route:
    collect -> SFT cold start -> GRPO -> eval -> deploy

Examples:
    python -m evolve_server.training.train sft \
        --model Qwen/Qwen3-4B \
        --gold-data data/grpo_gold_summaries.jsonl \
        --output-dir output/sft_summarizer

    python -m evolve_server.training.train grpo \
        --model output/sft_summarizer \
        --gold-data data/grpo_gold_summaries.jsonl \
        --output-dir output/grpo_summarizer

Legacy GRPO invocation without the ``grpo`` subcommand is still accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..pipeline.summarizer import (
    CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION,
    SUMMARY_ACCEPTABLE_MAX_SENTENCES,
    SUMMARY_IDEAL_MAX_SENTENCES,
    SUMMARY_IDEAL_MIN_SENTENCES,
    SUMMARY_MIN_USABLE_SENTENCES,
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
)
from .data_collector import load_gold_data
from .dataset_builder import (
    build_grpo_dataset,
    build_sft_dataset,
    gold_record_to_grpo_sample,
    gold_record_to_sft_sample,
    normalize_gold_record,
)
from .episodes import EPISODE_CANDIDATE_POLICY_VERSION, plan_episode_collect_candidates, plan_task_episodes
from .grpo_trainer import GRPOTrainingConfig, build_reward_fn, run_grpo_training
from .inspect_gold import inspect_gold_file
from .quality_scan import count_sentences, scan_gold_file, scan_summary_format
from .session_audit import audit_session_source
from .sft_trainer import SFTTrainingConfig, run_sft_training

logger = logging.getLogger(__name__)

SUPPORTED_SUMMARIZER_PROMPT_VERSIONS = {
    SUMMARIZER_PROMPT_VERSION,
    CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION,
}


class TrainingGoldValidationError(ValueError):
    """Raised when gold records are unsafe for SFT/GRPO training."""


def _add_common_args(
    parser: argparse.ArgumentParser,
    *,
    output_dir: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    grad_accum: int,
    model_help: str = "Base model or previous checkpoint to fine-tune",
) -> None:
    parser.add_argument("--model", required=True, help=model_help)
    parser.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    parser.add_argument("--output-dir", default=output_dir)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=grad_accum)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false", help="Disable bf16 training")
    parser.set_defaults(bf16=True)
    parser.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help=(
            "Bypass prompt/provenance safety checks for explicit research experiments. "
            "Not recommended for normal summarizer SFT/GRPO."
        ),
    )
    parser.add_argument(
        "--allow-quality-issues",
        action="store_true",
        help=(
            "Bypass hard summary quality checks for explicit ablations only. "
            "Normal SFT/GRPO should fix or filter bad gold first."
        ),
    )
    parser.add_argument("--verbose", "-v", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run summarizer SFT/GRPO training")
    subparsers = parser.add_subparsers(dest="stage", required=True)

    inspect_p = subparsers.add_parser("inspect-gold", help="Read-only inspection of gold JSONL schema")
    inspect_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    inspect_p.add_argument("--limit", type=int, default=20, help="Maximum non-empty JSONL records to inspect")
    inspect_p.add_argument("--verbose", "-v", action="store_true")

    quality_p = subparsers.add_parser("quality-scan", help="Read-only quality scan of gold JSONL summaries")
    quality_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    quality_p.add_argument("--limit", type=int, default=100, help="Maximum non-empty JSONL records to scan")
    quality_p.add_argument("--examples", type=int, default=5, help="Maximum issue examples to include")
    quality_p.add_argument("--verbose", "-v", action="store_true")

    audit_p = subparsers.add_parser(
        "audit-sessions",
        help="Read-only audit of raw session JSONL before teacher collect",
    )
    audit_p.add_argument("--input-sessions", required=True, help="Raw session JSONL to audit")
    audit_p.add_argument(
        "--exclude-session-ids-from",
        action="append",
        default=[],
        help="JSONL file(s) whose session_id/id values are excluded before --limit is applied",
    )
    audit_p.add_argument("--limit", type=int, default=0, help="Maximum selected sessions after exclusions; 0 means all")
    audit_p.add_argument("--examples", type=int, default=5, help="Maximum issue examples to include")
    audit_p.add_argument(
        "--min-trajectory-chars",
        type=int,
        default=120,
        help="Review threshold for very short generated trajectory text",
    )
    audit_p.add_argument(
        "--max-trajectory-chars",
        type=int,
        default=12000,
        help="Review threshold for very long generated trajectory text",
    )
    audit_p.add_argument("--verbose", "-v", action="store_true")

    episode_p = subparsers.add_parser(
        "plan-episodes",
        help="Read-only dry-run planner for task_episode_v1 units",
    )
    episode_p.add_argument("--input-sessions", required=True, help="Raw session JSONL to segment and plan")
    episode_p.add_argument(
        "--exclude-session-ids-from",
        action="append",
        default=[],
        help="JSONL file(s) whose session_id/id values are excluded before --limit is applied",
    )
    episode_p.add_argument(
        "--include-session-id",
        action="append",
        default=[],
        help="Plan only the given raw session_id value(s), preserving input order. Repeatable.",
    )
    episode_p.add_argument("--limit", type=int, default=0, help="Maximum selected raw sessions; 0 means all")
    episode_p.add_argument("--examples", type=int, default=5, help="Maximum plan examples to include")
    episode_p.add_argument(
        "--min-review-chars",
        type=int,
        default=600,
        help="Episode char threshold below which evidence is marked for review",
    )
    episode_p.add_argument(
        "--min-filter-chars",
        type=int,
        default=420,
        help="Episode char threshold below which evidence is marked as a filter candidate",
    )
    episode_p.add_argument("--max-episode-turns", type=int, default=4)
    episode_p.add_argument("--max-episode-chars", type=int, default=2500)
    episode_p.add_argument("--max-episode-tokens", type=int, default=650)
    episode_p.add_argument("--verbose", "-v", action="store_true")

    candidate_p = subparsers.add_parser(
        "plan-episode-candidates",
        help="Read-only dry-run collect candidate policy for task_episode_v1 units",
    )
    candidate_p.add_argument("--input-sessions", required=True, help="Raw session JSONL to segment and plan")
    candidate_p.add_argument(
        "--exclude-session-ids-from",
        action="append",
        default=[],
        help="JSONL file(s) whose session_id/id values are excluded before --limit is applied",
    )
    candidate_p.add_argument(
        "--include-session-id",
        action="append",
        default=[],
        help="Plan only the given raw session_id value(s), preserving input order. Repeatable.",
    )
    candidate_p.add_argument("--limit", type=int, default=0, help="Maximum selected raw sessions; 0 means all")
    candidate_p.add_argument("--examples", type=int, default=5, help="Maximum examples per candidate bucket")
    candidate_p.add_argument("--min-review-chars", type=int, default=600)
    candidate_p.add_argument("--min-filter-chars", type=int, default=420)
    candidate_p.add_argument("--max-episode-turns", type=int, default=4)
    candidate_p.add_argument("--max-episode-chars", type=int, default=2500)
    candidate_p.add_argument("--max-episode-tokens", type=int, default=650)
    candidate_p.add_argument(
        "--sample-auto",
        type=int,
        default=0,
        help="Deterministically sample this many auto_collect candidates for review; 0 disables sampling",
    )
    candidate_p.add_argument("--sample-seed", default=EPISODE_CANDIDATE_POLICY_VERSION)
    candidate_p.add_argument("--verbose", "-v", action="store_true")

    preview_p = subparsers.add_parser(
        "preview-dataset",
        help="Read-only preview of SFT/GRPO samples without importing Trainer stacks",
    )
    preview_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    preview_p.add_argument("--limit", type=int, default=3, help="Maximum records to include in preview examples")
    preview_p.add_argument(
        "--dataset-format",
        choices=["conversational", "text"],
        default="conversational",
        help="Preview SFT prompt-completion format",
    )
    preview_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help=(
            "Bypass prompt/provenance safety checks for explicit research experiments. "
            "Not recommended for normal summarizer SFT/GRPO."
        ),
    )
    preview_p.add_argument("--verbose", "-v", action="store_true")

    label_p = subparsers.add_parser(
        "sft-label-preflight",
        help="Read-only tokenized SFT label visibility preflight",
    )
    label_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    label_p.add_argument("--model", required=True, help="Tokenizer source used for SFT")
    label_p.add_argument("--max-length", type=int, default=4096, help="SFT max_length; <=0 disables truncation")
    label_p.add_argument(
        "--truncation-mode",
        choices=["keep_start", "keep_end"],
        default="keep_start",
        help="TRL collator truncation mode to simulate",
    )
    label_p.add_argument(
        "--min-target-retention",
        type=float,
        default=1.0,
        help="Minimum retained completion-token ratio required per sample",
    )
    label_p.add_argument("--examples", type=int, default=5, help="Maximum issue examples to include")
    label_p.add_argument(
        "--dataset-format",
        choices=["conversational", "text"],
        default="conversational",
        help="SFT prompt-completion format to inspect",
    )
    label_p.add_argument("--local-files-only", action="store_true", help="Load tokenizer from local cache only")
    label_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help=(
            "Bypass prompt/provenance safety checks for explicit research experiments. "
            "Not recommended for normal summarizer SFT/GRPO."
        ),
    )
    label_p.add_argument("--verbose", "-v", action="store_true")

    plan_p = subparsers.add_parser(
        "plan-splits",
        help="Read-only deterministic train/eval split plan for current gold data",
    )
    plan_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    plan_p.add_argument("--eval-ratio", type=float, default=0.2, help="Held-out eval ratio in [0, 1)")
    plan_p.add_argument("--seed", default=SUMMARIZER_PROMPT_VERSION, help="Stable split seed")
    plan_p.add_argument("--examples", type=int, default=5, help="Maximum issue/session examples to include")
    plan_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help=(
            "Bypass prompt/provenance safety checks for explicit research experiments. "
            "Not recommended for normal summarizer SFT/GRPO."
        ),
    )
    plan_p.add_argument("--verbose", "-v", action="store_true")

    eval_p = subparsers.add_parser(
        "eval-summaries",
        help="Read-only offline evaluation of predicted summaries against gold data",
    )
    eval_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    eval_p.add_argument(
        "--predictions",
        default="",
        help="Optional JSONL with session_id and summary/prediction/generated_summary fields",
    )
    eval_p.add_argument(
        "--use-gold-as-predictions",
        action="store_true",
        help="Evaluate gold summaries as a self-baseline smoke test",
    )
    eval_p.add_argument("--limit", type=int, default=0, help="Maximum gold records to evaluate; 0 means all")
    eval_p.add_argument("--examples", type=int, default=5, help="Maximum issue examples to include")
    eval_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help=(
            "Bypass prompt/provenance safety checks for explicit research experiments. "
            "Not recommended for normal summarizer SFT/GRPO."
        ),
    )
    eval_p.add_argument("--verbose", "-v", action="store_true")

    readiness_p = subparsers.add_parser(
        "sft-readiness",
        help="Read-only readiness report for deciding whether SFT should start",
    )
    readiness_p.add_argument("--gold-data", required=True, help="Path to collected gold summaries JSONL")
    readiness_p.add_argument("--eval-ratio", type=float, default=0.2, help="Held-out eval ratio in [0, 1)")
    readiness_p.add_argument("--min-smoke-records", type=int, default=15)
    readiness_p.add_argument("--min-cold-start-records", type=int, default=50)
    readiness_p.add_argument("--min-meaningful-records", type=int, default=200)
    readiness_p.add_argument("--examples", type=int, default=5)
    readiness_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help=(
            "Bypass prompt/provenance safety checks for explicit research experiments. "
            "Not recommended for normal summarizer SFT/GRPO."
        ),
    )
    readiness_p.add_argument("--verbose", "-v", action="store_true")

    sft_p = subparsers.add_parser("sft", help="Run SFT cold start on gold summaries")
    _add_common_args(
        sft_p,
        output_dir="output/sft_summarizer",
        batch_size=2,
        epochs=1,
        learning_rate=2e-5,
        grad_accum=8,
    )
    sft_p.add_argument("--max-length", type=int, default=4096, help="Maximum SFT sequence length")
    sft_p.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override epoch-based SFT with a fixed number of optimizer steps; -1 keeps the trainer default",
    )
    sft_p.add_argument(
        "--save-strategy",
        choices=["steps", "epoch", "no"],
        default="steps",
        help="Checkpoint save strategy. Use 'no' for smoke runs that should only save the final model.",
    )
    sft_p.add_argument("--save-steps", type=int, default=100, help="Checkpoint every N steps when save strategy is steps")
    sft_p.add_argument("--save-total-limit", type=int, default=3, help="Maximum checkpoints to keep")
    sft_p.add_argument(
        "--save-only-model",
        action="store_true",
        help="When checkpointing, save only model weights and skip optimizer/scheduler/RNG state",
    )
    sft_p.add_argument(
        "--report-to",
        default="tensorboard",
        help="Trainer reporting backend. Use 'none' for smoke runs without tracker output.",
    )
    sft_p.add_argument(
        "--dataset-format",
        choices=["conversational", "text"],
        default="conversational",
        help="Use TRL conversational prompt-completion format, or plain text fallback",
    )

    grpo_p = subparsers.add_parser("grpo", help="Run GRPO training on gold summaries")
    _add_common_args(
        grpo_p,
        output_dir="output/grpo_summarizer",
        batch_size=4,
        epochs=3,
        learning_rate=5e-7,
        grad_accum=4,
        model_help="Local SFT checkpoint directory to continue from",
    )
    grpo_p.add_argument("--num-samples", type=int, default=8, help="GRPO generations per prompt")
    grpo_p.add_argument("--max-prompt-length", type=int, default=4096)
    grpo_p.add_argument("--max-length", type=int, default=2048, help="Maximum GRPO completion length")
    grpo_p.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override epoch-based GRPO with a fixed number of optimizer steps; -1 keeps the trainer default",
    )
    grpo_p.add_argument(
        "--save-strategy",
        choices=["steps", "epoch", "no"],
        default="steps",
        help="Checkpoint save strategy. Use 'no' for smoke runs that should only save the final model.",
    )
    grpo_p.add_argument("--save-steps", type=int, default=100, help="Checkpoint every N steps when save strategy is steps")
    grpo_p.add_argument("--save-total-limit", type=int, default=3, help="Maximum checkpoints to keep")
    grpo_p.add_argument(
        "--save-only-model",
        action="store_true",
        help="When checkpointing, save only model weights and skip optimizer/scheduler/RNG state",
    )
    grpo_p.add_argument(
        "--report-to",
        default="tensorboard",
        help="Trainer reporting backend. Use 'none' for smoke runs without tracker output.",
    )
    grpo_p.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    grpo_p.add_argument("--reward-dense-weight", type=float, default=0.20)
    grpo_p.add_argument("--reward-reference-weight", type=float, default=0.60)
    grpo_p.add_argument("--reward-structure-weight", type=float, default=0.20)
    grpo_p.add_argument(
        "--reward-quality-penalty-weight",
        type=float,
        default=0.0,
        help="Optional deterministic quality penalty weight for GRPO summaries; default 0 preserves legacy reward behavior",
    )

    return parser


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    known_stages = {
        "inspect-gold",
        "quality-scan",
        "audit-sessions",
        "plan-episodes",
        "plan-episode-candidates",
        "preview-dataset",
        "sft-label-preflight",
        "plan-splits",
        "eval-summaries",
        "sft-readiness",
        "sft",
        "grpo",
        "-h",
        "--help",
    }
    if raw_args and raw_args[0] not in known_stages:
        raw_args = ["grpo", *raw_args]
    return build_parser().parse_args(raw_args)


def _load_gold_records(path: str) -> list[dict]:
    gold_records = load_gold_data(path)
    if not gold_records:
        logger.error("No gold data found at %s", path)
        raise SystemExit(1)
    logger.info("Loaded %d gold records", len(gold_records))
    return gold_records


def _concise_summary_scan(summary: str) -> dict[str, Any]:
    """Run the v6 concise quality scan without shelling out to the script."""
    from scripts.scan_concise_gold_quality import scan_summary

    return scan_summary(summary)


def _concise_summary_hard_issues(summary: str) -> list[str]:
    return list(_concise_summary_scan(summary).get("hard_issues") or [])


def _record_training_issues(record: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    normalized = normalize_gold_record(record)
    issues: list[str] = []

    for key in ("session_id", "trajectory", "gold_summary"):
        if not normalized[key]:
            issues.append(f"missing_{key}")

    if not normalized["prompt_format"]:
        issues.append("missing_prompt_format")
    elif normalized["prompt_format"] != TRAJECTORY_SUMMARY_PROMPT_FORMAT:
        issues.append("prompt_format_mismatch")

    if not normalized["summarizer_prompt_version"]:
        issues.append("missing_summarizer_prompt_version")
    elif normalized["summarizer_prompt_version"] not in SUPPORTED_SUMMARIZER_PROMPT_VERSIONS:
        issues.append("summarizer_prompt_version_mismatch")
    elif normalized["summarizer_prompt_version"] == CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION:
        for issue in _concise_summary_hard_issues(normalized["gold_summary"]):
            issues.append(f"concise_quality_{issue}")

    if not normalized["teacher_model"]:
        issues.append("missing_teacher_model")
    if not normalized["collected_at"]:
        issues.append("missing_collected_at")

    return normalized, issues


def validate_gold_records_for_training(
    gold_records: list[dict[str, Any]],
    *,
    gold_data_path: str = "",
    allow_legacy_gold: bool = False,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Validate gold records before SFT/GRPO can build a training dataset."""
    issue_counts: dict[str, int] = {}
    issue_examples: list[dict[str, Any]] = []
    valid_training_records = 0

    for idx, record in enumerate(gold_records):
        normalized, issues = _record_training_issues(record)
        if issues:
            for issue in issues:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
            if len(issue_examples) < max(0, max_examples):
                issue_examples.append(
                    {
                        "idx": idx,
                        "session_id": normalized["session_id"] or f"idx_{idx}",
                        "issues": issues,
                        "prompt_format": normalized["prompt_format"] or "(missing)",
                        "summarizer_prompt_version": normalized["summarizer_prompt_version"] or "(missing)",
                        "teacher_model": normalized["teacher_model"] or "(missing)",
                    }
                )
        else:
            valid_training_records += 1

    report = {
        "gold_data_path": gold_data_path,
        "inspected_records": len(gold_records),
        "valid_training_records": valid_training_records,
        "issue_records": len(gold_records) - valid_training_records,
        "issue_counts": issue_counts,
        "issue_examples": issue_examples,
        "expected_prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "expected_summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
        "allowed_summarizer_prompt_versions": sorted(SUPPORTED_SUMMARIZER_PROMPT_VERSIONS),
        "allow_legacy_gold": allow_legacy_gold,
    }

    if report["issue_records"] and not allow_legacy_gold:
        details = "; ".join(
            f"{example['session_id']}={','.join(example['issues'])}"
            for example in issue_examples
        )
        raise TrainingGoldValidationError(
            "Gold data is not safe for training: "
            f"{report['issue_records']}/{report['inspected_records']} record(s) have schema/provenance issues. "
            f"Expected prompt_format={TRAJECTORY_SUMMARY_PROMPT_FORMAT}, "
            f"summarizer_prompt_version in {sorted(SUPPORTED_SUMMARIZER_PROMPT_VERSIONS)}, "
            "plus non-empty teacher_model and collected_at. "
            f"Examples: {details or '(none)'}"
        )

    if report["issue_records"]:
        logger.warning(
            "Bypassing gold safety gate with --allow-legacy-gold: %d/%d record(s) have issues: %s",
            report["issue_records"],
            report["inspected_records"],
            report["issue_counts"],
        )
    else:
        logger.info(
            "Gold safety gate passed: %d/%d records match current prompt/provenance",
            report["valid_training_records"],
            report["inspected_records"],
        )

    return report


def _validate_training_gold_or_exit(args: argparse.Namespace, gold_records: list[dict]) -> None:
    try:
        validate_gold_records_for_training(
            gold_records,
            gold_data_path=args.gold_data,
            allow_legacy_gold=args.allow_legacy_gold,
        )
    except TrainingGoldValidationError as e:
        logger.error("%s", e)
        logger.error(
            "Collect current teacher gold first, or pass --allow-legacy-gold only for an explicit ablation."
        )
        raise SystemExit(1) from e


def validate_gold_quality_for_training(
    gold_records: list[dict[str, Any]],
    *,
    gold_data_path: str = "",
    allow_legacy_gold: bool = False,
    allow_quality_issues: bool = False,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Reject SFT/GRPO inputs with hard summary quality issues by default."""
    report = plan_training_splits(
        gold_records,
        gold_data_path=gold_data_path,
        eval_ratio=0.0,
        examples=max_examples,
        allow_legacy_gold=allow_legacy_gold,
    )
    report["allow_quality_issues"] = allow_quality_issues

    hard_issue_counts = report["hard_issue_counts"]
    if hard_issue_counts and not allow_quality_issues:
        examples = "; ".join(
            f"{example['session_id']}={','.join(example['issues'])}"
            for example in report["excluded_examples"][: max(0, max_examples)]
        )
        raise TrainingGoldValidationError(
            "Gold data is not safe for SFT/GRPO: "
            f"hard summary quality issues found: {hard_issue_counts}. "
            f"Expected summaries to be plain text, {SUMMARY_IDEAL_MIN_SENTENCES}-{SUMMARY_IDEAL_MAX_SENTENCES} "
            f"sentences ideally, {SUMMARY_IDEAL_MAX_SENTENCES + 1}-{SUMMARY_ACCEPTABLE_MAX_SENTENCES} "
            f"only for complex sessions, and never >{SUMMARY_ACCEPTABLE_MAX_SENTENCES}. "
            f"Examples: {examples or '(none)'}. "
            "Run quality-scan/plan-splits, then filter, rewrite, or recollect bad gold before training. "
            "Use --allow-quality-issues only for explicit ablations."
        )

    if hard_issue_counts:
        logger.warning(
            "Bypassing gold quality gate with --allow-quality-issues: hard issues=%s",
            hard_issue_counts,
        )
    else:
        logger.info(
            "Gold quality gate passed: %d/%d records eligible for training; manual_review=%d",
            report["eligible_records"],
            report["inspected_records"],
            report["manual_review_records"],
        )
    return report


def _validate_training_quality_or_exit(args: argparse.Namespace, gold_records: list[dict]) -> None:
    try:
        validate_gold_quality_for_training(
            gold_records,
            gold_data_path=args.gold_data,
            allow_legacy_gold=args.allow_legacy_gold,
            allow_quality_issues=args.allow_quality_issues,
        )
    except TrainingGoldValidationError as e:
        logger.error("%s", e)
        logger.error(
            "Training blocked by gold quality gate. Fix/filter/recollect hard quality issues first, "
            "or pass --allow-quality-issues only for an explicit ablation."
        )
        raise SystemExit(1) from e


def _message_roles(prompt: Any) -> list[str]:
    if isinstance(prompt, list):
        return [str(item.get("role", "")) for item in prompt if isinstance(item, dict)]
    return []


def _prompt_has_trajectory_marker(prompt: Any) -> bool:
    if isinstance(prompt, str):
        return "=== TRAJECTORY ===" in prompt
    if isinstance(prompt, dict):
        return _prompt_has_trajectory_marker(prompt.get("content", ""))
    if isinstance(prompt, list):
        return any(_prompt_has_trajectory_marker(item) for item in prompt)
    return False


def _preview_text(value: Any, limit: int = 220) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for item in completion:
            if isinstance(item, dict):
                parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item or ""))
        return "\n".join(part for part in parts if part)
    return str(completion or "")


def _prediction_summary(record: dict[str, Any]) -> str:
    return str(
        record.get("summary")
        or record.get("prediction")
        or record.get("generated_summary")
        or record.get("_summary")
        or ""
    ).strip()


def _clean_session_ids(values: list[str]) -> set[str]:
    return {str(value or "").strip() for value in values if str(value or "").strip()}


def preview_training_dataset(
    gold_records: list[dict[str, Any]],
    *,
    gold_data_path: str = "",
    limit: int = 3,
    dataset_format: str = "conversational",
    allow_legacy_gold: bool = False,
) -> dict[str, Any]:
    """Build a read-only SFT/GRPO sample preview without importing Trainer stacks."""
    safety_report = validate_gold_records_for_training(
        gold_records,
        gold_data_path=gold_data_path,
        allow_legacy_gold=allow_legacy_gold,
    )

    preview_records = gold_records[: max(0, int(limit))]
    conversational = dataset_format == "conversational"
    examples: list[dict[str, Any]] = []
    sft_columns: list[str] = []
    grpo_columns: list[str] = []
    prompt_alignment_ok = True
    completion_alignment_ok = True
    reward_columns_ok = True

    for record in preview_records:
        sft_sample = gold_record_to_sft_sample(record, conversational=conversational)
        grpo_sample = gold_record_to_grpo_sample(record)
        if not sft_columns:
            sft_columns = list(sft_sample.keys())
        if not grpo_columns:
            grpo_columns = list(grpo_sample.keys())

        sft_prompt = sft_sample["prompt"]
        sft_completion = sft_sample["completion"]
        grpo_prompt = grpo_sample["prompt"]
        required_reward_columns = ("trajectory", "gold_summary", "session_id")
        sample_reward_columns_ok = all(bool(str(grpo_sample.get(key, "")).strip()) for key in required_reward_columns)
        sample_prompt_ok = _prompt_has_trajectory_marker(sft_prompt) and _prompt_has_trajectory_marker(grpo_prompt)
        sample_completion_ok = bool(_completion_text(sft_completion).strip())
        prompt_alignment_ok = prompt_alignment_ok and sample_prompt_ok
        completion_alignment_ok = completion_alignment_ok and sample_completion_ok
        reward_columns_ok = reward_columns_ok and sample_reward_columns_ok

        examples.append(
            {
                "session_id": sft_sample["session_id"],
                "sft_prompt_type": type(sft_prompt).__name__,
                "sft_prompt_roles": _message_roles(sft_prompt),
                "sft_prompt_has_trajectory_marker": _prompt_has_trajectory_marker(sft_prompt),
                "sft_completion_type": type(sft_completion).__name__,
                "sft_completion_non_empty": sample_completion_ok,
                "grpo_prompt_type": type(grpo_prompt).__name__,
                "grpo_prompt_roles": _message_roles(grpo_prompt),
                "grpo_prompt_has_trajectory_marker": _prompt_has_trajectory_marker(grpo_prompt),
                "grpo_reward_columns_present": sample_reward_columns_ok,
                "prompt_format": sft_sample["prompt_format"],
                "summarizer_prompt_version": sft_sample["summarizer_prompt_version"],
                "teacher_model": sft_sample["teacher_model"],
                "trajectory_preview": _preview_text(sft_sample["trajectory"]),
                "completion_preview": _preview_text(_completion_text(sft_completion)),
            }
        )

    return {
        "gold_data_path": gold_data_path,
        "inspected_records": len(gold_records),
        "preview_records": len(preview_records),
        "dataset_format": dataset_format,
        "safety_gate": safety_report,
        "sft_columns": sft_columns,
        "grpo_columns": grpo_columns,
        "expected_reward_columns": ["trajectory", "gold_summary", "session_id"],
        "prompt_alignment_ok": prompt_alignment_ok,
        "completion_alignment_ok": completion_alignment_ok,
        "reward_columns_ok": reward_columns_ok,
        "examples": examples,
    }


def _flat_token_ids(tokenized: Any) -> list[int]:
    if isinstance(tokenized, Mapping):
        tokenized = tokenized["input_ids"]
    if hasattr(tokenized, "tolist"):
        tokenized = tokenized.tolist()
    if tokenized and isinstance(tokenized[0], list):
        tokenized = tokenized[0]
    return [int(token) for token in tokenized]


def _tokenize_sft_value(
    tokenizer: Any,
    value: Any,
    *,
    add_generation_prompt: bool = False,
) -> list[int]:
    if isinstance(value, list):
        tokenized = tokenizer.apply_chat_template(
            value,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=add_generation_prompt,
        )
        return _flat_token_ids(tokenized)
    return _flat_token_ids(tokenizer(str(value or "")))


def assess_sft_label_token_visibility(
    gold_records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    gold_data_path: str = "",
    max_length: int | None = 4096,
    truncation_mode: str = "keep_start",
    min_target_retention: float = 1.0,
    dataset_format: str = "conversational",
    allow_legacy_gold: bool = False,
    examples: int = 5,
) -> dict[str, Any]:
    """Preview tokenized SFT completion labels before running Trainer."""
    if truncation_mode not in {"keep_start", "keep_end"}:
        raise ValueError("truncation_mode must be 'keep_start' or 'keep_end'")
    if not 0.0 <= min_target_retention <= 1.0:
        raise ValueError("min_target_retention must be in [0, 1]")

    safety_report = validate_gold_records_for_training(
        gold_records,
        gold_data_path=gold_data_path,
        allow_legacy_gold=allow_legacy_gold,
    )

    conversational = dataset_format == "conversational"
    rows: list[dict[str, Any]] = []
    issue_examples: list[dict[str, Any]] = []
    zero_unmasked_count = 0
    below_retention_count = 0
    target_marker_count = 0
    prefix_mismatch_count = 0
    truncated_target_count = 0

    for idx, record in enumerate(gold_records):
        sample = gold_record_to_sft_sample(record, conversational=conversational)
        prompt = sample["prompt"]
        completion = sample["completion"]
        prompt_ids = _tokenize_sft_value(tokenizer, prompt, add_generation_prompt=True)
        prompt_completion_ids = _tokenize_sft_value(tokenizer, prompt + completion)
        target_ids = prompt_completion_ids[len(prompt_ids) :]
        prefix_match = prompt_completion_ids[: len(prompt_ids)] == prompt_ids
        completion_mask = [0] * len(prompt_ids) + [1] * max(0, len(prompt_completion_ids) - len(prompt_ids))

        retained_mask = completion_mask
        if max_length is not None and len(prompt_completion_ids) > max_length:
            if truncation_mode == "keep_start":
                retained_mask = completion_mask[:max_length]
            else:
                retained_mask = completion_mask[-max_length:]

        unmasked_label_tokens = sum(1 for value in retained_mask if value)
        completion_tokens = len(target_ids)
        target_retention = unmasked_label_tokens / completion_tokens if completion_tokens else 0.0
        target_text = tokenizer.decode(target_ids, skip_special_tokens=False) if completion_tokens else ""
        target_has_trajectory_marker = "=== TRAJECTORY ===" in target_text
        issues: list[str] = []

        if not prefix_match:
            prefix_mismatch_count += 1
            issues.append("prompt_prefix_mismatch")
        if unmasked_label_tokens == 0:
            zero_unmasked_count += 1
            issues.append("zero_unmasked_label_tokens")
        if target_retention < min_target_retention:
            below_retention_count += 1
            issues.append("target_retention_below_threshold")
        if target_retention < 1.0:
            truncated_target_count += 1
        if target_has_trajectory_marker:
            target_marker_count += 1
            issues.append("target_contains_trajectory_marker")

        row = {
            "idx": idx,
            "session_id": sample["session_id"] or f"idx_{idx}",
            "prompt_tokens": len(prompt_ids),
            "prompt_plus_completion_tokens": len(prompt_completion_ids),
            "completion_tokens": completion_tokens,
            "unmasked_label_tokens": unmasked_label_tokens,
            "target_retention": round(target_retention, 6),
            "target_truncated": target_retention < 1.0,
            "prefix_match": prefix_match,
            "target_contains_trajectory_marker": target_has_trajectory_marker,
            "issues": issues,
        }
        rows.append(row)
        if issues and len(issue_examples) < max(0, examples):
            issue_examples.append(row)

    passed = (
        zero_unmasked_count == 0
        and below_retention_count == 0
        and target_marker_count == 0
        and prefix_mismatch_count == 0
    )
    return {
        "gold_data_path": gold_data_path,
        "inspected_records": len(gold_records),
        "dataset_format": dataset_format,
        "max_length": max_length,
        "truncation_mode": truncation_mode,
        "min_target_retention": min_target_retention,
        "pass": passed,
        "all_samples_have_unmasked_labels": zero_unmasked_count == 0,
        "all_samples_meet_target_retention": below_retention_count == 0,
        "zero_unmasked_count": zero_unmasked_count,
        "below_retention_count": below_retention_count,
        "truncated_target_count": truncated_target_count,
        "target_marker_count": target_marker_count,
        "prefix_mismatch_count": prefix_mismatch_count,
        "min_unmasked_label_tokens": min((row["unmasked_label_tokens"] for row in rows), default=0),
        "max_unmasked_label_tokens": max((row["unmasked_label_tokens"] for row in rows), default=0),
        "min_target_retention_observed": min((row["target_retention"] for row in rows), default=0.0),
        "safety_gate": safety_report,
        "issue_examples": issue_examples,
        "rows": rows,
    }


def _stable_split_key(session_id: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}:{session_id}".encode("utf-8")).hexdigest()


def _split_gold_quality_issues(record: dict[str, Any]) -> tuple[dict[str, Any], list[str], list[str], int]:
    normalized = normalize_gold_record(record)
    summary = normalized["gold_summary"]
    hard_issues: list[str] = []
    review_issues: list[str] = []

    for key in ("session_id", "trajectory", "gold_summary"):
        if not normalized[key]:
            hard_issues.append(f"missing_{key}")

    sentence_count = count_sentences(summary)
    if summary and normalized["summarizer_prompt_version"] == CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION:
        scan = _concise_summary_scan(summary)
        for issue in scan["hard_issues"]:
            hard_issues.append(f"concise_quality_{issue}")
        for warning in scan["warnings"]:
            review_issues.append(f"concise_warning_{warning}")
    elif summary:
        if sentence_count < SUMMARY_MIN_USABLE_SENTENCES:
            hard_issues.append("under_informative")
        elif sentence_count < SUMMARY_IDEAL_MIN_SENTENCES:
            review_issues.append("short_but_usable_review")
        elif sentence_count > SUMMARY_ACCEPTABLE_MAX_SENTENCES:
            hard_issues.append("too_long")
        elif sentence_count > SUMMARY_IDEAL_MAX_SENTENCES:
            review_issues.append("acceptable_long_review")

    format_hits = scan_summary_format(summary)
    for name, hit in format_hits.items():
        if hit:
            hard_issues.append(f"format_{name}")

    return normalized, hard_issues, review_issues, sentence_count


def _summary_bucket(summary: str) -> str:
    sentence_count = count_sentences(summary)
    if sentence_count < SUMMARY_MIN_USABLE_SENTENCES:
        return "under_informative"
    if sentence_count < SUMMARY_IDEAL_MIN_SENTENCES:
        return "too_short"
    if sentence_count <= SUMMARY_IDEAL_MAX_SENTENCES:
        return "ideal"
    if sentence_count <= SUMMARY_ACCEPTABLE_MAX_SENTENCES:
        return "acceptable_long"
    return "too_long"


def _summary_is_usable(summary: str) -> bool:
    summary = str(summary or "").strip()
    if not summary:
        return False
    bucket = _summary_bucket(summary)
    if bucket in {"under_informative", "too_long"}:
        return False
    return not any(scan_summary_format(summary).values())


def plan_training_splits(
    gold_records: list[dict[str, Any]],
    *,
    gold_data_path: str = "",
    eval_ratio: float = 0.2,
    seed: str = SUMMARIZER_PROMPT_VERSION,
    examples: int = 5,
    allow_legacy_gold: bool = False,
) -> dict[str, Any]:
    """Plan deterministic train/eval splits without writing split files."""
    if not 0 <= eval_ratio < 1:
        raise ValueError(f"eval_ratio must be in [0, 1), got {eval_ratio}")

    safety_report = validate_gold_records_for_training(
        gold_records,
        gold_data_path=gold_data_path,
        allow_legacy_gold=allow_legacy_gold,
    )

    session_counts: dict[str, int] = {}
    for record in gold_records:
        session_id = normalize_gold_record(record)["session_id"]
        session_counts[session_id] = session_counts.get(session_id, 0) + 1
    duplicate_session_ids = sorted(
        session_id for session_id, count in session_counts.items() if session_id and count > 1
    )

    eligible: list[dict[str, str]] = []
    excluded_examples: list[dict[str, Any]] = []
    review_examples: list[dict[str, Any]] = []
    hard_issue_counts: dict[str, int] = {}
    review_issue_counts: dict[str, int] = {}
    review_record_count = 0

    for idx, record in enumerate(gold_records):
        normalized, hard_issues, review_issues, sentence_count = _split_gold_quality_issues(record)
        session_id = normalized["session_id"] or f"idx_{idx}"
        if normalized["session_id"] in duplicate_session_ids:
            hard_issues.append("duplicate_session_id")

        for issue in hard_issues:
            hard_issue_counts[issue] = hard_issue_counts.get(issue, 0) + 1
        for issue in review_issues:
            review_issue_counts[issue] = review_issue_counts.get(issue, 0) + 1

        if hard_issues:
            if len(excluded_examples) < max(0, examples):
                excluded_examples.append(
                    {
                        "idx": idx,
                        "session_id": session_id,
                        "issues": hard_issues,
                        "sentence_count": sentence_count,
                        "summary_preview": _preview_text(normalized["gold_summary"]),
                    }
                )
            continue

        if review_issues:
            review_record_count += 1
            if len(review_examples) < max(0, examples):
                review_examples.append(
                    {
                        "idx": idx,
                        "session_id": session_id,
                        "issues": review_issues,
                        "sentence_count": sentence_count,
                        "summary_preview": _preview_text(normalized["gold_summary"]),
                    }
                )

        eligible.append(
            {
                "session_id": session_id,
                "split_key": _stable_split_key(session_id, seed),
            }
        )

    eligible_sorted = sorted(eligible, key=lambda item: (item["split_key"], item["session_id"]))
    eval_count = int(round(len(eligible_sorted) * eval_ratio))
    if eval_ratio > 0 and len(eligible_sorted) > 1:
        eval_count = max(1, eval_count)
    eval_count = min(eval_count, max(0, len(eligible_sorted) - 1))
    eval_items = eligible_sorted[:eval_count]
    train_items = eligible_sorted[eval_count:]

    return {
        "gold_data_path": gold_data_path,
        "inspected_records": len(gold_records),
        "seed": seed,
        "eval_ratio": eval_ratio,
        "safety_gate": safety_report,
        "quality_policy": {
            "ideal": f"{SUMMARY_IDEAL_MIN_SENTENCES}-{SUMMARY_IDEAL_MAX_SENTENCES}",
            "acceptable_long": f"{SUMMARY_IDEAL_MAX_SENTENCES + 1}-{SUMMARY_ACCEPTABLE_MAX_SENTENCES}",
            "under_informative": f"<{SUMMARY_MIN_USABLE_SENTENCES}",
            "too_long": f">{SUMMARY_ACCEPTABLE_MAX_SENTENCES}",
            "format_issues_are_excluded": True,
            "duplicate_session_ids_are_excluded": True,
            "short_but_usable_requires_review": True,
        },
        "eligible_records": len(eligible_sorted),
        "excluded_records": len(gold_records) - len(eligible_sorted),
        "manual_review_records": review_record_count,
        "train_records": len(train_items),
        "eval_records": len(eval_items),
        "hard_issue_counts": hard_issue_counts,
        "review_issue_counts": review_issue_counts,
        "duplicate_session_ids": duplicate_session_ids[: max(0, examples)],
        "train_session_ids_preview": [item["session_id"] for item in train_items[: max(0, examples)]],
        "eval_session_ids_preview": [item["session_id"] for item in eval_items[: max(0, examples)]],
        "excluded_examples": excluded_examples,
        "review_examples": review_examples,
        "writes_files": False,
    }


def load_prediction_summaries(path: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Load prediction JSONL keyed by session_id."""
    predictions: dict[str, str] = {}
    duplicate_session_ids: set[str] = set()
    invalid_lines = 0
    missing_session_id = 0
    missing_summary = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                invalid_lines += 1
                continue
            if not isinstance(record, dict):
                invalid_lines += 1
                continue
            session_id = str(record.get("session_id") or record.get("id") or "").strip()
            summary = _prediction_summary(record)
            if not session_id:
                missing_session_id += 1
                continue
            if not summary:
                missing_summary += 1
                continue
            if session_id in predictions:
                duplicate_session_ids.add(session_id)
            predictions[session_id] = summary

    return predictions, {
        "path": path,
        "loaded_predictions": len(predictions),
        "duplicate_session_ids": sorted(duplicate_session_ids),
        "invalid_lines": invalid_lines,
        "missing_session_id": missing_session_id,
        "missing_summary": missing_summary,
    }


def evaluate_summary_predictions(
    gold_records: list[dict[str, Any]],
    *,
    gold_data_path: str = "",
    predictions_path: str = "",
    use_gold_as_predictions: bool = False,
    limit: int = 0,
    examples: int = 5,
    allow_legacy_gold: bool = False,
) -> dict[str, Any]:
    """Evaluate predicted summaries against gold summaries without model calls."""
    if not predictions_path and not use_gold_as_predictions:
        raise ValueError("Provide --predictions or --use-gold-as-predictions")

    selected_records = gold_records[: int(limit)] if int(limit) > 0 else gold_records
    safety_report = validate_gold_records_for_training(
        selected_records,
        gold_data_path=gold_data_path,
        allow_legacy_gold=allow_legacy_gold,
    )

    predictions: dict[str, str] = {}
    prediction_report: dict[str, Any]
    if use_gold_as_predictions:
        prediction_report = {
            "path": "(gold_summary)",
            "loaded_predictions": len(selected_records),
            "duplicate_session_ids": [],
            "invalid_lines": 0,
            "missing_session_id": 0,
            "missing_summary": 0,
        }
    else:
        predictions, prediction_report = load_prediction_summaries(predictions_path)

    from .rewards import (
        compute_dense_proxy_reward,
        compute_grpo_summary_reward,
        compute_reference_reward,
        compute_structural_summary_reward,
        compute_summary_format_reward,
    )

    metric_sums = {
        "dense_proxy": 0.0,
        "reference": 0.0,
        "structure": 0.0,
        "format": 0.0,
        "grpo": 0.0,
    }
    length_bucket_counts = {
        "ideal": 0,
        "acceptable_long": 0,
        "too_short": 0,
        "under_informative": 0,
        "too_long": 0,
    }
    format_hit_counts = {
        "markdown_bold": 0,
        "heading": 0,
        "bullet": 0,
        "numbered_list": 0,
        "code_fence": 0,
        "json_like": 0,
    }
    missing_prediction_examples: list[dict[str, Any]] = []
    issue_examples: list[dict[str, Any]] = []
    missing_prediction_count = 0
    usable_count = 0
    evaluated_count = 0

    for idx, record in enumerate(selected_records):
        normalized = normalize_gold_record(record)
        session_id = normalized["session_id"] or f"idx_{idx}"
        if use_gold_as_predictions:
            prediction = normalized["gold_summary"]
        else:
            prediction = predictions.get(session_id, "")
        if not prediction:
            missing_prediction_count += 1
            if len(missing_prediction_examples) < max(0, examples):
                missing_prediction_examples.append({"idx": idx, "session_id": session_id})
            continue

        dense = compute_dense_proxy_reward(prediction, normalized["trajectory"])
        reference = compute_reference_reward(prediction, normalized["gold_summary"])
        structure = compute_structural_summary_reward(prediction, normalized["trajectory"])
        format_score = compute_summary_format_reward(prediction)
        grpo = compute_grpo_summary_reward(prediction, normalized["trajectory"], normalized["gold_summary"])
        metric_sums["dense_proxy"] += dense
        metric_sums["reference"] += reference
        metric_sums["structure"] += structure
        metric_sums["format"] += format_score
        metric_sums["grpo"] += grpo

        bucket = _summary_bucket(prediction)
        length_bucket_counts[bucket] += 1
        format_hits = scan_summary_format(prediction)
        for name, hit in format_hits.items():
            if hit:
                format_hit_counts[name] += 1
        usable = _summary_is_usable(prediction)
        if usable:
            usable_count += 1

        issues = [f"format_{name}" for name, hit in format_hits.items() if hit]
        if bucket in {"under_informative", "too_short", "too_long"}:
            issues.append(bucket)
        if not usable:
            issues.append("fails_inference_gate")
        if issues and len(issue_examples) < max(0, examples):
            issue_examples.append(
                {
                    "idx": idx,
                    "session_id": session_id,
                    "issues": issues,
                    "sentence_count": count_sentences(prediction),
                    "prediction_preview": _preview_text(prediction),
                    "gold_preview": _preview_text(normalized["gold_summary"]),
                }
            )

        evaluated_count += 1

    averages = {
        key: round(value / evaluated_count, 4) if evaluated_count else 0.0
        for key, value in metric_sums.items()
    }
    return {
        "gold_data_path": gold_data_path,
        "predictions_path": predictions_path or "(gold_summary)",
        "use_gold_as_predictions": use_gold_as_predictions,
        "inspected_gold_records": len(selected_records),
        "evaluated_records": evaluated_count,
        "missing_prediction_count": missing_prediction_count,
        "usable_prediction_count": usable_count,
        "fallback_candidate_count": evaluated_count - usable_count,
        "safety_gate": safety_report,
        "prediction_load_report": prediction_report,
        "average_scores": averages,
        "length_bucket_counts": length_bucket_counts,
        "format_hit_counts": format_hit_counts,
        "missing_prediction_examples": missing_prediction_examples,
        "issue_examples": issue_examples,
        "writes_files": False,
    }


def assess_sft_readiness(
    gold_records: list[dict[str, Any]],
    *,
    gold_data_path: str = "",
    eval_ratio: float = 0.2,
    min_smoke_records: int = 15,
    min_cold_start_records: int = 50,
    min_meaningful_records: int = 200,
    examples: int = 5,
    allow_legacy_gold: bool = False,
) -> dict[str, Any]:
    """Return a read-only SFT readiness report."""
    from .quality_scan import scan_gold_quality

    report: dict[str, Any] = {
        "gold_data_path": gold_data_path,
        "thresholds": {
            "min_smoke_records": min_smoke_records,
            "min_cold_start_records": min_cold_start_records,
            "min_meaningful_records": min_meaningful_records,
            "eval_ratio": eval_ratio,
        },
        "writes_files": False,
    }

    try:
        safety_report = validate_gold_records_for_training(
            gold_records,
            gold_data_path=gold_data_path,
            allow_legacy_gold=allow_legacy_gold,
            max_examples=examples,
        )
    except TrainingGoldValidationError as e:
        return {
            **report,
            "safety_passed": False,
            "sft_smoke_ready": False,
            "sft_cold_start_ready": False,
            "sft_meaningful_ready": False,
            "recommendation": "blocked_by_gold_safety_gate",
            "blocking_reasons": [str(e)],
            "next_steps": [
                f"Collect current {SUMMARIZER_PROMPT_VERSION} teacher gold into a new JSONL file.",
                "Do not mix legacy/v2 gold with current SFT data.",
            ],
        }

    quality_report = scan_gold_quality(gold_records, examples=examples)
    preview_report = preview_training_dataset(
        gold_records,
        gold_data_path=gold_data_path,
        limit=min(max(1, examples), len(gold_records)),
        allow_legacy_gold=allow_legacy_gold,
    )
    split_report = plan_training_splits(
        gold_records,
        gold_data_path=gold_data_path,
        eval_ratio=eval_ratio,
        examples=examples,
        allow_legacy_gold=allow_legacy_gold,
    )
    eval_report = evaluate_summary_predictions(
        gold_records,
        gold_data_path=gold_data_path,
        use_gold_as_predictions=True,
        examples=examples,
        allow_legacy_gold=allow_legacy_gold,
    )

    blocking_reasons: list[str] = []
    warnings: list[str] = []
    inspected = len(gold_records)
    hard_quality_issues = bool(split_report["hard_issue_counts"])
    if inspected < min_smoke_records:
        blocking_reasons.append(f"record_count_below_smoke_min:{inspected}<{min_smoke_records}")
    if hard_quality_issues:
        blocking_reasons.append(f"hard_quality_issues:{split_report['hard_issue_counts']}")
    if not preview_report["prompt_alignment_ok"]:
        blocking_reasons.append("prompt_alignment_failed")
    if not preview_report["completion_alignment_ok"]:
        blocking_reasons.append("completion_alignment_failed")
    if not preview_report["reward_columns_ok"]:
        blocking_reasons.append("reward_columns_missing")
    if split_report["train_records"] <= 0 or split_report["eval_records"] <= 0:
        blocking_reasons.append("train_or_eval_split_empty")
    if eval_report["missing_prediction_count"]:
        blocking_reasons.append("gold_self_baseline_missing_predictions")
    if eval_report["fallback_candidate_count"]:
        warnings.append(f"gold_self_baseline_fallback_candidates:{eval_report['fallback_candidate_count']}")
    if split_report["manual_review_records"]:
        warnings.append(f"manual_review_required:{split_report['manual_review_records']}")
    if inspected < min_cold_start_records:
        warnings.append(f"record_count_below_cold_start_min:{inspected}<{min_cold_start_records}")
    if inspected < min_meaningful_records:
        warnings.append(f"record_count_below_meaningful_min:{inspected}<{min_meaningful_records}")

    smoke_ready = not blocking_reasons
    cold_start_ready = smoke_ready and inspected >= min_cold_start_records
    meaningful_ready = cold_start_ready and inspected >= min_meaningful_records
    if not smoke_ready:
        recommendation = "do_not_start_sft"
    elif not cold_start_ready:
        recommendation = "sft_smoke_only_collect_more_before_formal_sft"
    elif not meaningful_ready:
        recommendation = "small_cold_start_possible_but_collect_more_for_stronger_model"
    else:
        recommendation = "ready_for_meaningful_sft_cold_start"

    return {
        **report,
        "safety_passed": True,
        "sft_smoke_ready": smoke_ready,
        "sft_cold_start_ready": cold_start_ready,
        "sft_meaningful_ready": meaningful_ready,
        "recommendation": recommendation,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
        "safety_gate": safety_report,
        "quality_summary": {
            "inspected_records": quality_report["inspected_records"],
            "ideal_length_count": quality_report["ideal_length_count"],
            "acceptable_long_count": quality_report["acceptable_long_count"],
            "too_short_count": quality_report["too_short_count"],
            "under_informative_count": quality_report["under_informative_count"],
            "too_long_count": quality_report["too_long_count"],
            "records_with_format_issues": quality_report["records_with_format_issues"],
            "format_hit_counts": quality_report["format_hit_counts"],
        },
        "preview_summary": {
            "prompt_alignment_ok": preview_report["prompt_alignment_ok"],
            "completion_alignment_ok": preview_report["completion_alignment_ok"],
            "reward_columns_ok": preview_report["reward_columns_ok"],
            "sft_columns": preview_report["sft_columns"],
            "grpo_columns": preview_report["grpo_columns"],
        },
        "split_summary": {
            "eligible_records": split_report["eligible_records"],
            "excluded_records": split_report["excluded_records"],
            "manual_review_records": split_report["manual_review_records"],
            "train_records": split_report["train_records"],
            "eval_records": split_report["eval_records"],
            "hard_issue_counts": split_report["hard_issue_counts"],
            "review_issue_counts": split_report["review_issue_counts"],
            "review_examples": split_report["review_examples"],
        },
        "eval_self_baseline_summary": {
            "evaluated_records": eval_report["evaluated_records"],
            "usable_prediction_count": eval_report["usable_prediction_count"],
            "fallback_candidate_count": eval_report["fallback_candidate_count"],
            "average_scores": eval_report["average_scores"],
            "length_bucket_counts": eval_report["length_bucket_counts"],
            "format_hit_counts": eval_report["format_hit_counts"],
        },
        "next_steps": [
            "If only sft_smoke_ready is true, run at most a tiny SFT smoke after confirmation.",
            f"For formal SFT cold start, collect at least min_cold_start_records current {SUMMARIZER_PROMPT_VERSION} gold records first.",
            "For stronger summarizer quality, collect toward min_meaningful_records and preserve held-out eval.",
        ],
    }


def _run_sft(args: argparse.Namespace) -> str:
    gold_records = _load_gold_records(args.gold_data)
    _validate_training_gold_or_exit(args, gold_records)
    _validate_training_quality_or_exit(args, gold_records)
    dataset = build_sft_dataset(
        gold_records,
        conversational=args.dataset_format == "conversational",
    )
    if len(dataset) == 0:
        logger.error("No valid SFT samples found in %s", args.gold_data)
        raise SystemExit(1)
    logger.info("SFT dataset: %d samples, columns: %s", len(dataset), dataset.column_names)

    config = SFTTrainingConfig(
        model_name=args.model,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        max_length=args.max_length,
        bf16=args.bf16,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        report_to=args.report_to,
    )
    return run_sft_training(dataset, config)


def _run_grpo(args: argparse.Namespace) -> str:
    if not Path(args.model).exists():
        logger.error(
            "GRPO must start from a local SFT checkpoint, not a base model id. "
            "Run `sft` first and pass its --output-dir as GRPO --model. Got: %s",
            args.model,
        )
        raise SystemExit(1)

    gold_records = _load_gold_records(args.gold_data)
    _validate_training_gold_or_exit(args, gold_records)
    _validate_training_quality_or_exit(args, gold_records)
    dataset = build_grpo_dataset(gold_records)
    if len(dataset) == 0:
        logger.error("No valid GRPO samples found in %s", args.gold_data)
        raise SystemExit(1)
    logger.info("GRPO dataset: %d samples, columns: %s", len(dataset), dataset.column_names)

    config = GRPOTrainingConfig(
        model_name=args.model,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_length,
        beta=args.beta,
        bf16=args.bf16,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        report_to=args.report_to,
        reward_dense_weight=args.reward_dense_weight,
        reward_reference_weight=args.reward_reference_weight,
        reward_structure_weight=args.reward_structure_weight,
        reward_quality_penalty_weight=args.reward_quality_penalty_weight,
    )

    reward_fn = build_reward_fn(config=config)
    return run_grpo_training(dataset, config, reward_fn)


def _run_preview_dataset(args: argparse.Namespace) -> dict[str, Any]:
    gold_records = _load_gold_records(args.gold_data)
    try:
        return preview_training_dataset(
            gold_records,
            gold_data_path=args.gold_data,
            limit=args.limit,
            dataset_format=args.dataset_format,
            allow_legacy_gold=args.allow_legacy_gold,
        )
    except TrainingGoldValidationError as e:
        logger.error("%s", e)
        logger.error(
            "Preview blocked by gold safety gate. Collect current teacher gold first, "
            "or pass --allow-legacy-gold only for an explicit ablation."
        )
        raise SystemExit(1) from e


def _run_sft_label_preflight(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    gold_records = _load_gold_records(args.gold_data)
    max_length = None if args.max_length <= 0 else args.max_length
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        report = assess_sft_label_token_visibility(
            gold_records,
            tokenizer,
            gold_data_path=args.gold_data,
            max_length=max_length,
            truncation_mode=args.truncation_mode,
            min_target_retention=args.min_target_retention,
            dataset_format=args.dataset_format,
            allow_legacy_gold=args.allow_legacy_gold,
            examples=args.examples,
        )
    except TrainingGoldValidationError as e:
        logger.error("%s", e)
        logger.error(
            "SFT label preflight blocked by gold safety gate. Collect current teacher gold first, "
            "or pass --allow-legacy-gold only for an explicit ablation."
        )
        raise SystemExit(1) from e
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e
    if not report["pass"]:
        logger.error(
            "SFT label preflight failed: zero_unmasked=%d below_retention=%d target_marker=%d prefix_mismatch=%d",
            report["zero_unmasked_count"],
            report["below_retention_count"],
            report["target_marker_count"],
            report["prefix_mismatch_count"],
        )
        raise SystemExit(1)
    logger.info(
        "SFT label preflight passed: %d/%d samples have target labels; min_unmasked=%d min_retention=%.3f",
        report["inspected_records"] - report["zero_unmasked_count"],
        report["inspected_records"],
        report["min_unmasked_label_tokens"],
        report["min_target_retention_observed"],
    )
    return report


def _run_plan_splits(args: argparse.Namespace) -> dict[str, Any]:
    gold_records = _load_gold_records(args.gold_data)
    try:
        return plan_training_splits(
            gold_records,
            gold_data_path=args.gold_data,
            eval_ratio=args.eval_ratio,
            seed=args.seed,
            examples=args.examples,
            allow_legacy_gold=args.allow_legacy_gold,
        )
    except TrainingGoldValidationError as e:
        logger.error("%s", e)
        logger.error(
            "Split planning blocked by gold safety gate. Collect current teacher gold first, "
            "or pass --allow-legacy-gold only for an explicit ablation."
        )
        raise SystemExit(1) from e
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e


def _run_eval_summaries(args: argparse.Namespace) -> dict[str, Any]:
    gold_records = _load_gold_records(args.gold_data)
    try:
        return evaluate_summary_predictions(
            gold_records,
            gold_data_path=args.gold_data,
            predictions_path=args.predictions,
            use_gold_as_predictions=args.use_gold_as_predictions,
            limit=args.limit,
            examples=args.examples,
            allow_legacy_gold=args.allow_legacy_gold,
        )
    except TrainingGoldValidationError as e:
        logger.error("%s", e)
        logger.error(
            "Evaluation blocked by gold safety gate. Use current teacher gold, "
            "or pass --allow-legacy-gold only for an explicit ablation."
        )
        raise SystemExit(1) from e
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e


def _run_sft_readiness(args: argparse.Namespace) -> dict[str, Any]:
    gold_records = _load_gold_records(args.gold_data)
    try:
        return assess_sft_readiness(
            gold_records,
            gold_data_path=args.gold_data,
            eval_ratio=args.eval_ratio,
            min_smoke_records=args.min_smoke_records,
            min_cold_start_records=args.min_cold_start_records,
            min_meaningful_records=args.min_meaningful_records,
            examples=args.examples,
            allow_legacy_gold=args.allow_legacy_gold,
        )
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e


def _run_audit_sessions(args: argparse.Namespace) -> dict[str, Any]:
    try:
        return audit_session_source(
            args.input_sessions,
            exclude_session_ids_from=args.exclude_session_ids_from,
            limit=args.limit,
            examples=args.examples,
            min_trajectory_chars=args.min_trajectory_chars,
            max_trajectory_chars=args.max_trajectory_chars,
        )
    except FileNotFoundError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e


def _run_plan_episodes(args: argparse.Namespace) -> dict[str, Any]:
    from .collect import load_excluded_session_ids, load_sessions, plan_collect_sessions

    try:
        sessions = load_sessions(args.input_sessions)
        excluded_ids, exclude_report = load_excluded_session_ids(args.exclude_session_ids_from)
        selected_sessions, selection_plan = plan_collect_sessions(
            sessions,
            include_session_ids=_clean_session_ids(args.include_session_id),
            exclude_session_ids=excluded_ids,
            limit=args.limit,
            preview=args.examples,
        )
        _, episode_plan = plan_task_episodes(
            selected_sessions,
            examples=args.examples,
            min_review_chars=args.min_review_chars,
            min_filter_chars=args.min_filter_chars,
            max_episode_turns=args.max_episode_turns,
            max_episode_chars=args.max_episode_chars,
            max_episode_tokens=args.max_episode_tokens,
        )
    except FileNotFoundError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e

    episode_plan.update(
        {
            "input_sessions_path": args.input_sessions,
            "selection_plan": selection_plan,
            "exclude_report": exclude_report,
            "dry_run": True,
        }
    )
    return episode_plan


def _run_plan_episode_candidates(args: argparse.Namespace) -> dict[str, Any]:
    from .collect import load_excluded_session_ids, load_sessions, plan_collect_sessions

    try:
        sessions = load_sessions(args.input_sessions)
        excluded_ids, exclude_report = load_excluded_session_ids(args.exclude_session_ids_from)
        selected_sessions, selection_plan = plan_collect_sessions(
            sessions,
            include_session_ids=_clean_session_ids(args.include_session_id),
            exclude_session_ids=excluded_ids,
            limit=args.limit,
            preview=args.examples,
        )
        _, candidate_plan = plan_episode_collect_candidates(
            selected_sessions,
            examples=args.examples,
            min_review_chars=args.min_review_chars,
            min_filter_chars=args.min_filter_chars,
            max_episode_turns=args.max_episode_turns,
            max_episode_chars=args.max_episode_chars,
            max_episode_tokens=args.max_episode_tokens,
            sample_auto=args.sample_auto,
            sample_seed=args.sample_seed,
        )
    except FileNotFoundError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e
    except ValueError as e:
        logger.error("%s", e)
        raise SystemExit(1) from e

    candidate_plan.update(
        {
            "input_sessions_path": args.input_sessions,
            "selection_plan": selection_plan,
            "exclude_report": exclude_report,
            "dry_run": True,
        }
    )
    return candidate_plan


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )

    if args.stage == "sft":
        output_path = _run_sft(args)
    elif args.stage == "grpo":
        output_path = _run_grpo(args)
    elif args.stage == "inspect-gold":
        import json

        print(json.dumps(inspect_gold_file(args.gold_data, limit=args.limit), indent=2, ensure_ascii=False))
        return
    elif args.stage == "quality-scan":
        import json

        report = scan_gold_file(args.gold_data, limit=args.limit, examples=args.examples)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    elif args.stage == "audit-sessions":
        import json

        print(json.dumps(_run_audit_sessions(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "plan-episodes":
        import json

        print(json.dumps(_run_plan_episodes(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "plan-episode-candidates":
        import json

        print(json.dumps(_run_plan_episode_candidates(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "preview-dataset":
        import json

        print(json.dumps(_run_preview_dataset(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "sft-label-preflight":
        import json

        print(json.dumps(_run_sft_label_preflight(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "plan-splits":
        import json

        print(json.dumps(_run_plan_splits(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "eval-summaries":
        import json

        print(json.dumps(_run_eval_summaries(args), indent=2, ensure_ascii=False))
        return
    elif args.stage == "sft-readiness":
        import json

        print(json.dumps(_run_sft_readiness(args), indent=2, ensure_ascii=False))
        return
    else:
        raise AssertionError(f"unexpected training stage: {args.stage}")

    logger.info("%s training complete. Model saved to %s", args.stage.upper(), output_path)


if __name__ == "__main__":
    main()
