"""GRPO training loop for the summarizer small model.

Uses TRL's GRPOTrainer to fine-tune a small model (e.g., Qwen3-4B)
to produce high-quality session summaries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from inspect import signature
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class GRPOTrainingConfig:
    model_name: str = "Qwen/Qwen3-4B"
    output_dir: str = "output/grpo_summarizer"
    num_samples: int = 8
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-7
    num_train_epochs: int = 3
    max_steps: int = -1
    max_prompt_length: int = 4096
    max_completion_length: int = 2048
    beta: float = 0.04
    bf16: bool = True
    gradient_checkpointing: bool = True
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int | None = 3
    save_only_model: bool = False
    report_to: str = "tensorboard"
    reward_dense_weight: float = 0.20
    reward_reference_weight: float = 0.60
    reward_structure_weight: float = 0.20
    reward_quality_penalty_weight: float = 0.0


def _as_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _align_column(values: Any, target_len: int, prompt_len: int) -> list[Any]:
    """Align a dataset column with generated completions.

    TRL versions differ on whether prompt-side columns are already repeated
    per generation. This accepts either shape and repeats rows when needed.
    """
    seq = _as_sequence(values)
    if target_len <= 0:
        return []
    if not seq:
        return [""] * target_len
    if len(seq) == target_len:
        return seq
    if prompt_len > 0 and len(seq) == prompt_len and target_len % prompt_len == 0:
        repeat = target_len // prompt_len
        return [item for item in seq for _ in range(repeat)]
    if len(seq) == 1:
        return seq * target_len
    if len(seq) > target_len:
        return seq[:target_len]
    return seq + [seq[-1]] * (target_len - len(seq))


def _trajectory_from_prompt(prompt: Any) -> str:
    """Best-effort fallback if a reward call omits the trajectory column."""
    if isinstance(prompt, str):
        marker = "=== TRAJECTORY ==="
        return prompt.split(marker, 1)[1].strip() if marker in prompt else prompt.strip()
    if isinstance(prompt, dict):
        return _trajectory_from_prompt(prompt.get("content", ""))
    if isinstance(prompt, list):
        for message in reversed(prompt):
            if isinstance(message, dict) and message.get("role") == "user":
                return _trajectory_from_prompt(message.get("content", ""))
        return "\n".join(_trajectory_from_prompt(item) for item in prompt if item).strip()
    return str(prompt or "").strip()


def _filter_supported_grpo_config_kwargs(
    config_kwargs: dict[str, Any],
    config_cls: type,
) -> tuple[dict[str, Any], list[str]]:
    supported_args = set(signature(config_cls).parameters)
    unsupported_args = sorted(set(config_kwargs) - supported_args)
    return {key: value for key, value in config_kwargs.items() if key in supported_args}, unsupported_args


def build_reward_fn(
    gold_data: dict[str, dict[str, Any]] | GRPOTrainingConfig | None = None,
    config: GRPOTrainingConfig | None = None,
) -> Callable:
    """Build the reward function for GRPO training.

    TRL's GRPOTrainer expects reward functions with a specific signature.
    This function computes:
    - Dense proxy reward (summary-trajectory overlap) — 30%
    - Reference reward (summary-gold_summary overlap) — 70%
    """
    if isinstance(gold_data, GRPOTrainingConfig) and config is None:
        config = gold_data
        gold_data = None
    config = config or GRPOTrainingConfig()
    if gold_data is not None and not isinstance(gold_data, GRPOTrainingConfig):
        logger.warning(
            "[GRPOTrainer] ignoring external gold_data; rewards are aligned from dataset columns only"
        )

    weights = {
        "dense_proxy": config.reward_dense_weight,
        "reference": config.reward_reference_weight,
        "structure": config.reward_structure_weight,
    }

    def reward_fn(prompts, completions, **kwargs):
        from .rewards import compute_grpo_summary_reward, extract_completion_text

        rewards: list[float] = []
        prompt_list = _as_sequence(prompts)
        completion_list = _as_sequence(completions)
        num_completions = len(completion_list)
        prompt_len = len(prompt_list)

        trajectories = _align_column(kwargs.get("trajectory"), num_completions, prompt_len)
        gold_summaries = _align_column(kwargs.get("gold_summary"), num_completions, prompt_len)
        _align_column(kwargs.get("session_id"), num_completions, prompt_len)
        aligned_prompts = _align_column(prompt_list, num_completions, prompt_len)

        for idx, completion in enumerate(completion_list):
            summary = extract_completion_text(completion)
            trajectory = str(trajectories[idx] or "").strip()
            if not trajectory:
                trajectory = _trajectory_from_prompt(aligned_prompts[idx])

            gold_summary = str(gold_summaries[idx] or "").strip()

            rewards.append(
                float(
                    compute_grpo_summary_reward(
                        summary,
                        trajectory,
                        gold_summary,
                        weights=weights,
                        quality_penalty_weight=config.reward_quality_penalty_weight,
                    )
                )
            )

        return rewards

    return reward_fn


def _compute_dense_proxy(summary: str, trajectory: str) -> float:
    """Compute dense proxy reward (summary-trajectory matching)."""
    from .rewards import compute_dense_proxy_reward

    return compute_dense_proxy_reward(summary, trajectory)


def _compute_reference_reward(summary: str, gold_summary: str) -> float:
    """Compute reference-based reward against gold summary using n-gram overlap."""
    from .rewards import compute_reference_reward

    return compute_reference_reward(summary, gold_summary)


def run_grpo_training(
    dataset,
    config: GRPOTrainingConfig,
    reward_fn: Callable,
) -> str:
    """Execute GRPO training using TRL.

    Args:
        dataset: HuggingFace Dataset with 'prompt' column
        config: training configuration
        reward_fn: reward function compatible with TRL GRPOTrainer

    Returns:
        Path to the saved model directory.
    """
    from trl import GRPOConfig, GRPOTrainer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("[GRPOTrainer] loading model %s", config.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype="auto",
        device_map="auto" if config.bf16 else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config_kwargs = {
        "output_dir": config.output_dir,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "max_steps": config.max_steps,
        "max_prompt_length": config.max_prompt_length,
        "max_completion_length": config.max_completion_length,
        "beta": config.beta,
        "bf16": config.bf16,
        "gradient_checkpointing": config.gradient_checkpointing,
        "num_generations": config.num_samples,
        "remove_unused_columns": False,
        "logging_steps": 10,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit,
        "save_only_model": config.save_only_model,
        "report_to": config.report_to,
    }
    filtered_kwargs, unsupported_args = _filter_supported_grpo_config_kwargs(config_kwargs, GRPOConfig)
    if unsupported_args:
        logger.warning(
            "[GRPOTrainer] current TRL GRPOConfig does not support args; skipping: %s",
            unsupported_args,
        )
    training_args = GRPOConfig(**filtered_kwargs)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=training_args,
        train_dataset=dataset,
    )

    logger.info("[GRPOTrainer] starting training")
    trainer.train()

    final_path = config.output_dir
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info("[GRPOTrainer] model saved to %s", final_path)

    return final_path
