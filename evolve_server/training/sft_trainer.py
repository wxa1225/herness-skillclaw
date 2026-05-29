"""SFT cold-start training loop for the summarizer small model."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SFTTrainingConfig:
    model_name: str = "Qwen/Qwen3-4B"
    output_dir: str = "output/sft_summarizer"
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    num_train_epochs: int = 1
    max_steps: int = -1
    max_length: int = 4096
    bf16: bool = True
    gradient_checkpointing: bool = True
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3
    save_only_model: bool = False
    report_to: str = "tensorboard"


def run_sft_training(dataset, config: SFTTrainingConfig) -> str:
    """Execute supervised fine-tuning on gold trajectory summaries."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    logger.info("[SFTTrainer] loading model %s", config.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype="auto",
        device_map="auto" if config.bf16 else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    training_args = SFTConfig(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        max_length=config.max_length,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        completion_only_loss=True,
        remove_unused_columns=False,
        logging_steps=10,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        save_only_model=config.save_only_model,
        report_to=config.report_to,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
    )

    logger.info("[SFTTrainer] starting training")
    trainer.train()

    final_path = config.output_dir
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info("[SFTTrainer] model saved to %s", final_path)

    return final_path
