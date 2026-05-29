"""
CLI entry point — ``python -m evolve_server``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from .core.config import EvolveServerConfig
from .engines.agent import AgentEvolveServer
from .engines.workflow import EvolveServer
from .pipeline.summarizer import SUMMARIZER_PROMPT_VERSION
from .training.episodes import EPISODE_CANDIDATE_POLICY_VERSION

logger = logging.getLogger("evolve_server")


def _build_config_from_args(args: argparse.Namespace) -> EvolveServerConfig:
    """Merge CLI args, environment variables, and optionally skillclaw config."""
    config = EvolveServerConfig.from_env()

    if args.use_skillclaw_config:
        try:
            from skillclaw.config_store import ConfigStore

            sc_config = ConfigStore().to_skillclaw_config()
            config = EvolveServerConfig.from_skillclaw_config(sc_config)
        except Exception as e:
            logger.warning("Could not load skillclaw config: %s — falling back to env", e)

    if args.engine:
        config.engine = args.engine

    if args.storage_backend:
        config.storage_backend = args.storage_backend
    if args.storage_endpoint or args.oss_endpoint:
        config.storage_endpoint = args.storage_endpoint or args.oss_endpoint
        config.oss_endpoint = config.storage_endpoint
    if args.storage_bucket or args.oss_bucket:
        config.storage_bucket = args.storage_bucket or args.oss_bucket
        config.oss_bucket = config.storage_bucket
    if args.storage_region:
        config.storage_region = args.storage_region
    if args.local_root:
        config.local_root = args.local_root
        if not config.storage_backend:
            config.storage_backend = "local"
    if not config.storage_backend:
        if args.oss_endpoint or args.oss_bucket:
            config.storage_backend = "oss"
        elif config.storage_bucket or config.storage_endpoint:
            config.storage_backend = "s3"
    if args.group_id:
        config.group_id = args.group_id
    if args.model:
        config.llm_model = args.model
    if args.llm_api_type:
        config.llm_api_type = args.llm_api_type
    if args.interval:
        config.interval_seconds = args.interval
    if args.port:
        config.http_port = args.port
    if args.publish_mode:
        config.publish_mode = args.publish_mode
    if args.use_skill_verifier is not None:
        config.use_skill_verifier = args.use_skill_verifier
    if args.skill_verifier_min_score is not None:
        config.skill_verifier_min_score = args.skill_verifier_min_score
    if args.validation_required_results is not None:
        config.validation_required_results = args.validation_required_results
    if args.validation_required_approvals is not None:
        config.validation_required_approvals = args.validation_required_approvals
    if args.validation_min_mean_score is not None:
        config.validation_min_mean_score = args.validation_min_mean_score
    if args.validation_max_rejections is not None:
        config.validation_max_rejections = args.validation_max_rejections
    if args.openclaw_bin:
        config.openclaw_bin = args.openclaw_bin
    if args.openclaw_home:
        config.openclaw_home = args.openclaw_home
    if args.agent_timeout:
        config.agent_timeout = args.agent_timeout
    if args.workspace_root:
        config.workspace_root = args.workspace_root
    if args.agents_md:
        config.agents_md_path = args.agents_md
    if args.fresh is not None:
        config.fresh = args.fresh
    config.__post_init__()
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SkillClaw Evolve Server")
    parser.add_argument(
        "--engine",
        choices=["workflow", "agent"],
        default=None,
        help="Evolution engine: fixed workflow or OpenClaw agent.",
    )
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    parser.add_argument(
        "--mock", action="store_true", help="Use local mock/ directory instead of remote object storage"
    )
    parser.add_argument("--mock-root", type=str, default=None, help="Custom root directory for mock mode")
    parser.add_argument("--port", type=int, default=None, help="HTTP trigger port (enables HTTP server)")
    parser.add_argument("--interval", type=int, default=None, help="Periodic interval in seconds")
    parser.add_argument(
        "--publish-mode",
        choices=["direct", "validated"],
        default=None,
        help="Direct publish to skills/ or stage jobs for client-side validation before publish.",
    )
    skill_verifier_group = parser.add_mutually_exclusive_group()
    skill_verifier_group.add_argument(
        "--skill-verifier",
        dest="use_skill_verifier",
        action="store_true",
        default=None,
        help="Enable optional skill verification before upload (workflow engine only).",
    )
    skill_verifier_group.add_argument(
        "--no-skill-verifier",
        dest="use_skill_verifier",
        action="store_false",
        help="Disable optional skill verification before upload.",
    )
    parser.add_argument(
        "--skill-verifier-min-score",
        type=float,
        default=None,
        help="Minimum verifier score in [0, 1] required before a skill is uploaded.",
    )
    parser.add_argument(
        "--validation-required-results",
        type=int,
        default=None,
        help="Minimum client validation results required before a candidate skill is published.",
    )
    parser.add_argument(
        "--validation-required-approvals",
        type=int,
        default=None,
        help="Minimum accepted client validation results required before publish.",
    )
    parser.add_argument(
        "--validation-min-mean-score",
        type=float,
        default=None,
        help="Minimum mean client validation score in [0, 1] required before publish.",
    )
    parser.add_argument(
        "--validation-max-rejections",
        type=int,
        default=None,
        help="Reject the candidate once this many client validation rejections accumulate.",
    )
    parser.add_argument("--model", type=str, default=None, help="LLM model to use")
    parser.add_argument(
        "--llm-api-type",
        type=str,
        default=None,
        choices=["openai-completions", "anthropic-messages", "openai-responses", "google-generative-ai", "ollama"],
        help="LLM provider API type. Primarily used by --engine agent.",
    )
    parser.add_argument("--group-id", type=str, default=None, help="Shared storage group ID")
    parser.add_argument("--storage-backend", type=str, default=None, help="Storage backend: local, s3, or oss")
    parser.add_argument("--storage-endpoint", type=str, default=None)
    parser.add_argument("--storage-bucket", type=str, default=None)
    parser.add_argument("--storage-region", type=str, default=None)
    parser.add_argument("--oss-endpoint", type=str, default=None)
    parser.add_argument("--oss-bucket", type=str, default=None)
    parser.add_argument(
        "--local-root",
        type=str,
        default=None,
        help="Use a local directory as the evolve backend root",
    )
    parser.add_argument(
        "--use-skillclaw-config",
        action="store_true",
        help="Load shared storage and LLM settings from skillclaw's config store",
    )
    parser.add_argument("--openclaw-bin", type=str, default=None, help="Path to openclaw executable for --engine agent")
    parser.add_argument("--openclaw-home", type=str, default=None, help="OPENCLAW_HOME directory for --engine agent")
    fresh_group = parser.add_mutually_exclusive_group()
    fresh_group.add_argument(
        "--fresh",
        dest="fresh",
        action="store_true",
        default=None,
        help="Wipe agent state each cycle (agent engine only)",
    )
    fresh_group.add_argument(
        "--no-fresh", dest="fresh", action="store_false", help="Preserve agent state across cycles (agent engine only)"
    )
    parser.add_argument("--agent-timeout", type=int, default=None, help="Agent execution timeout in seconds")
    parser.add_argument(
        "--workspace-root", type=str, default=None, help="Workspace directory for agent file operations"
    )
    parser.add_argument("--agents-md", type=str, default=None, help="Custom EVOLVE_AGENTS.md path for agent engine")
    parser.add_argument("--verbose", "-v", action="store_true")

    # --- subcommands ---
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Summarizer SFT/GRPO training commands")
    train_sub = train_parser.add_subparsers(dest="train_command")

    collect_p = train_sub.add_parser("collect", help="Collect gold summaries with a strong model")
    collect_p.add_argument("--model", required=True)
    collect_p.add_argument("--base-url", default="https://api.openai.com/v1")
    collect_p.add_argument("--api-key", default="")
    collect_p.add_argument("--input-sessions", required=True)
    collect_p.add_argument("--output", default="data/grpo_gold_summaries.jsonl")
    collect_p.add_argument("--batch-size", type=int, default=10)
    collect_p.add_argument("--limit", type=int, default=0)
    collect_p.add_argument(
        "--exclude-session-ids-from",
        action="append",
        default=[],
        help="JSONL file(s) whose session_id/id values are excluded before --limit is applied",
    )
    collect_p.add_argument(
        "--include-session-id",
        action="append",
        default=[],
        help="Collect only the given session_id value(s), preserving input order. Repeatable.",
    )
    collect_p.add_argument("--segment-mode", choices=["none", "user-task"], default="none")
    collect_p.add_argument("--include-segment-id", action="append", default=[])
    collect_p.add_argument("--segment-limit", type=int, default=0)
    collect_p.add_argument("--episode-mode", choices=["none", "task-episode"], default="none")
    collect_p.add_argument("--candidate-policy", choices=["none", "auto-collect"], default="none")
    collect_p.add_argument("--include-episode-id", action="append", default=[])
    collect_p.add_argument("--episode-limit", type=int, default=0)
    collect_p.add_argument("--sample-auto", type=int, default=0)
    collect_p.add_argument("--sample-seed", default=EPISODE_CANDIDATE_POLICY_VERSION)
    collect_p.add_argument("--examples", type=int, default=5)
    collect_p.add_argument("--min-review-chars", type=int, default=600)
    collect_p.add_argument("--min-filter-chars", type=int, default=420)
    collect_p.add_argument("--max-episode-turns", type=int, default=4)
    collect_p.add_argument("--max-episode-chars", type=int, default=2500)
    collect_p.add_argument("--max-episode-tokens", type=int, default=650)
    collect_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the filtered collection plan without calling the teacher or writing output",
    )
    collect_p.add_argument("--append", action="store_true")
    collect_p.add_argument("--verbose", "-v", action="store_true")

    inspect_p = train_sub.add_parser("inspect-gold", help="Read-only inspection of gold JSONL schema")
    inspect_p.add_argument("--gold-data", required=True)
    inspect_p.add_argument("--limit", type=int, default=20)
    inspect_p.add_argument("--verbose", "-v", action="store_true")

    quality_p = train_sub.add_parser("quality-scan", help="Read-only quality scan of gold JSONL summaries")
    quality_p.add_argument("--gold-data", required=True)
    quality_p.add_argument("--limit", type=int, default=100)
    quality_p.add_argument("--examples", type=int, default=5)
    quality_p.add_argument("--verbose", "-v", action="store_true")

    audit_p = train_sub.add_parser("audit-sessions", help="Read-only audit of raw session JSONL before collect")
    audit_p.add_argument("--input-sessions", required=True)
    audit_p.add_argument("--exclude-session-ids-from", action="append", default=[])
    audit_p.add_argument("--limit", type=int, default=0)
    audit_p.add_argument("--examples", type=int, default=5)
    audit_p.add_argument("--min-trajectory-chars", type=int, default=120)
    audit_p.add_argument("--max-trajectory-chars", type=int, default=12000)
    audit_p.add_argument("--verbose", "-v", action="store_true")

    episode_p = train_sub.add_parser("plan-episodes", help="Read-only dry-run planner for task_episode_v1 units")
    episode_p.add_argument("--input-sessions", required=True)
    episode_p.add_argument("--exclude-session-ids-from", action="append", default=[])
    episode_p.add_argument("--include-session-id", action="append", default=[])
    episode_p.add_argument("--limit", type=int, default=0)
    episode_p.add_argument("--examples", type=int, default=5)
    episode_p.add_argument("--min-review-chars", type=int, default=600)
    episode_p.add_argument("--min-filter-chars", type=int, default=420)
    episode_p.add_argument("--max-episode-turns", type=int, default=4)
    episode_p.add_argument("--max-episode-chars", type=int, default=2500)
    episode_p.add_argument("--max-episode-tokens", type=int, default=650)
    episode_p.add_argument("--verbose", "-v", action="store_true")

    candidate_p = train_sub.add_parser(
        "plan-episode-candidates",
        help="Read-only dry-run collect candidate policy for task_episode_v1 units",
    )
    candidate_p.add_argument("--input-sessions", required=True)
    candidate_p.add_argument("--exclude-session-ids-from", action="append", default=[])
    candidate_p.add_argument("--include-session-id", action="append", default=[])
    candidate_p.add_argument("--limit", type=int, default=0)
    candidate_p.add_argument("--examples", type=int, default=5)
    candidate_p.add_argument("--min-review-chars", type=int, default=600)
    candidate_p.add_argument("--min-filter-chars", type=int, default=420)
    candidate_p.add_argument("--max-episode-turns", type=int, default=4)
    candidate_p.add_argument("--max-episode-chars", type=int, default=2500)
    candidate_p.add_argument("--max-episode-tokens", type=int, default=650)
    candidate_p.add_argument("--sample-auto", type=int, default=0)
    candidate_p.add_argument("--sample-seed", default=EPISODE_CANDIDATE_POLICY_VERSION)
    candidate_p.add_argument("--verbose", "-v", action="store_true")

    preview_p = train_sub.add_parser("preview-dataset", help="Read-only preview of SFT/GRPO samples")
    preview_p.add_argument("--gold-data", required=True)
    preview_p.add_argument("--limit", type=int, default=3)
    preview_p.add_argument("--dataset-format", choices=["conversational", "text"], default="conversational")
    preview_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help="Bypass prompt/provenance safety checks for explicit ablations only",
    )
    preview_p.add_argument("--verbose", "-v", action="store_true")

    plan_p = train_sub.add_parser("plan-splits", help="Read-only deterministic train/eval split plan")
    plan_p.add_argument("--gold-data", required=True)
    plan_p.add_argument("--eval-ratio", type=float, default=0.2)
    plan_p.add_argument("--seed", default=SUMMARIZER_PROMPT_VERSION)
    plan_p.add_argument("--examples", type=int, default=5)
    plan_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help="Bypass prompt/provenance safety checks for explicit ablations only",
    )
    plan_p.add_argument("--verbose", "-v", action="store_true")

    eval_p = train_sub.add_parser("eval-summaries", help="Read-only offline summary evaluation")
    eval_p.add_argument("--gold-data", required=True)
    eval_p.add_argument("--predictions", default="")
    eval_p.add_argument("--use-gold-as-predictions", action="store_true")
    eval_p.add_argument("--limit", type=int, default=0)
    eval_p.add_argument("--examples", type=int, default=5)
    eval_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help="Bypass prompt/provenance safety checks for explicit ablations only",
    )
    eval_p.add_argument("--verbose", "-v", action="store_true")

    readiness_p = train_sub.add_parser("sft-readiness", help="Read-only report for deciding whether SFT should start")
    readiness_p.add_argument("--gold-data", required=True)
    readiness_p.add_argument("--eval-ratio", type=float, default=0.2)
    readiness_p.add_argument("--min-smoke-records", type=int, default=15)
    readiness_p.add_argument("--min-cold-start-records", type=int, default=50)
    readiness_p.add_argument("--min-meaningful-records", type=int, default=200)
    readiness_p.add_argument("--examples", type=int, default=5)
    readiness_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help="Bypass prompt/provenance safety checks for explicit ablations only",
    )
    readiness_p.add_argument("--verbose", "-v", action="store_true")

    sft_p = train_sub.add_parser("sft", help="Run SFT cold start on gold summaries")
    sft_p.add_argument("--model", required=True, help="Base model to fine-tune")
    sft_p.add_argument("--gold-data", required=True)
    sft_p.add_argument("--output-dir", default="output/sft_summarizer")
    sft_p.add_argument("--batch-size", type=int, default=2)
    sft_p.add_argument("--epochs", type=int, default=1)
    sft_p.add_argument("--learning-rate", type=float, default=2e-5)
    sft_p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    sft_p.add_argument("--max-length", type=int, default=4096)
    sft_p.add_argument("--dataset-format", choices=["conversational", "text"], default="conversational")
    sft_p.add_argument("--no-bf16", dest="bf16", action="store_false")
    sft_p.set_defaults(bf16=True)
    sft_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help="Bypass prompt/provenance safety checks for explicit ablations only",
    )
    sft_p.add_argument(
        "--allow-quality-issues",
        action="store_true",
        help="Bypass hard summary quality checks for explicit ablations only",
    )
    sft_p.add_argument("--verbose", "-v", action="store_true")

    grpo_p = train_sub.add_parser("grpo", help="Run GRPO training on gold summaries")
    grpo_p.add_argument("--model", required=True, help="Local SFT checkpoint directory to continue from")
    grpo_p.add_argument("--gold-data", required=True)
    grpo_p.add_argument("--output-dir", default="output/grpo_summarizer")
    grpo_p.add_argument("--num-samples", type=int, default=8)
    grpo_p.add_argument("--batch-size", type=int, default=4)
    grpo_p.add_argument("--epochs", type=int, default=3)
    grpo_p.add_argument("--learning-rate", type=float, default=5e-7)
    grpo_p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    grpo_p.add_argument("--max-prompt-length", type=int, default=4096)
    grpo_p.add_argument("--max-length", type=int, default=2048)
    grpo_p.add_argument("--beta", type=float, default=0.04)
    grpo_p.add_argument("--reward-dense-weight", type=float, default=0.20)
    grpo_p.add_argument("--reward-reference-weight", type=float, default=0.60)
    grpo_p.add_argument("--reward-structure-weight", type=float, default=0.20)
    grpo_p.add_argument("--no-bf16", dest="bf16", action="store_false")
    grpo_p.set_defaults(bf16=True)
    grpo_p.add_argument(
        "--allow-legacy-gold",
        action="store_true",
        help="Bypass prompt/provenance safety checks for explicit ablations only",
    )
    grpo_p.add_argument(
        "--allow-quality-issues",
        action="store_true",
        help="Bypass hard summary quality checks for explicit ablations only",
    )
    grpo_p.add_argument("--verbose", "-v", action="store_true")

    return parser


def _build_server(
    config: EvolveServerConfig,
    *,
    mock: bool = False,
    mock_root: str | None = None,
):
    if config.engine == "agent":
        return AgentEvolveServer(config, mock=mock, mock_root=mock_root)
    return EvolveServer(config, mock=mock, mock_root=mock_root)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )

    # --- train subcommands ---
    if args.command == "train":
        if args.train_command == "collect":
            import sys
            from .training.collect import main as collect_main

            sys.argv = [
                "evolve_server",
                "--model",
                args.model,
                "--base-url",
                args.base_url,
                "--api-key",
                args.api_key,
                "--input-sessions",
                args.input_sessions,
                "--output",
                args.output,
                "--batch-size",
                str(args.batch_size),
                "--limit",
                str(args.limit),
            ]
            for include_id in args.include_session_id:
                sys.argv.extend(["--include-session-id", include_id])
            sys.argv.extend(["--segment-mode", args.segment_mode])
            for include_segment_id in args.include_segment_id:
                sys.argv.extend(["--include-segment-id", include_segment_id])
            sys.argv.extend(["--segment-limit", str(args.segment_limit)])
            sys.argv.extend(["--episode-mode", args.episode_mode])
            sys.argv.extend(["--candidate-policy", args.candidate_policy])
            for include_episode_id in args.include_episode_id:
                sys.argv.extend(["--include-episode-id", include_episode_id])
            sys.argv.extend(["--episode-limit", str(args.episode_limit)])
            sys.argv.extend(["--sample-auto", str(args.sample_auto)])
            sys.argv.extend(["--sample-seed", args.sample_seed])
            sys.argv.extend(["--examples", str(args.examples)])
            sys.argv.extend(["--min-review-chars", str(args.min_review_chars)])
            sys.argv.extend(["--min-filter-chars", str(args.min_filter_chars)])
            sys.argv.extend(["--max-episode-turns", str(args.max_episode_turns)])
            sys.argv.extend(["--max-episode-chars", str(args.max_episode_chars)])
            sys.argv.extend(["--max-episode-tokens", str(args.max_episode_tokens)])
            for exclude_path in args.exclude_session_ids_from:
                sys.argv.extend(["--exclude-session-ids-from", exclude_path])
            if args.dry_run:
                sys.argv.append("--dry-run")
            if args.append:
                sys.argv.append("--append")
            if args.verbose:
                sys.argv.append("-v")
            asyncio.run(collect_main())
            return
        elif args.train_command in {
            "inspect-gold",
            "quality-scan",
            "audit-sessions",
            "plan-episodes",
            "plan-episode-candidates",
            "preview-dataset",
            "plan-splits",
            "eval-summaries",
            "sft-readiness",
            "sft",
            "grpo",
        }:
            import sys
            from .training.train import main as train_main

            train_idx = sys.argv.index("train")
            train_main(sys.argv[train_idx + 1 :])
            return
        else:
            parser.error("train subcommand required")

    config = _build_config_from_args(args)

    if not args.mock:
        backend = (config.storage_backend or "").strip().lower()
        if backend == "local":
            if not config.local_root:
                logger.error("Local storage backend requires --local-root or EVOLVE_STORAGE_LOCAL_ROOT.")
                raise SystemExit(1)
        elif backend == "oss":
            if not config.storage_endpoint or not config.storage_bucket:
                logger.error(
                    "OSS backend requires endpoint and bucket. "
                    "Set EVOLVE_STORAGE_ENDPOINT / EVOLVE_STORAGE_BUCKET, use legacy EVOLVE_OSS_* vars, "
                    "or use --use-skillclaw-config."
                )
                raise SystemExit(1)
        else:
            if not config.storage_bucket:
                logger.error(
                    "Storage bucket is required for remote backends. "
                    "Set EVOLVE_STORAGE_BUCKET, use legacy EVOLVE_OSS_BUCKET, "
                    "use --use-skillclaw-config, use --local-root for local mode, or use --mock."
                )
                raise SystemExit(1)

    server = _build_server(config, mock=args.mock, mock_root=args.mock_root)

    if args.once or args.mock:
        summary = asyncio.run(server.run_once())
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.port is not None:
        import uvicorn

        app = server.create_http_app()

        async def _run_with_http():
            uv_config = uvicorn.Config(
                app,
                host="0.0.0.0",
                port=config.http_port,
                log_level="info",
            )
            uv_server = uvicorn.Server(uv_config)
            await asyncio.gather(server.run_periodic(), uv_server.serve())

        asyncio.run(_run_with_http())
    else:
        asyncio.run(server.run_periodic())


if __name__ == "__main__":
    main()
