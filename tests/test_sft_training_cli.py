from types import SimpleNamespace

from evolve_server.training import train as train_cli
from evolve_server.training.grpo_trainer import _filter_supported_grpo_config_kwargs


def _gold_record(*, prompt_version=None, summary=None):
    return {
        "session_id": "s1",
        "trajectory": "The agent edited foo.py, updated parse_env_int, and ran python3 test_foo.py.",
        "gold_summary": summary
        or "The agent updated `foo.py` and the `parse_env_int` function. It ran `python3 test_foo.py`. The verification passed.",
        "prompt_format": train_cli.TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "summarizer_prompt_version": prompt_version or train_cli.SUMMARIZER_PROMPT_VERSION,
        "teacher_model": "teacher",
        "collected_at": "2026-05-25T00:00:00Z",
    }


def test_sft_cli_defaults_preserve_checkpoint_behavior():
    args = train_cli._parse_args(
        [
            "sft",
            "--model",
            "Qwen/Qwen2.5-3B",
            "--gold-data",
            "data/gold.jsonl",
        ]
    )

    assert args.max_steps == -1
    assert args.save_strategy == "steps"
    assert args.save_steps == 100
    assert args.save_total_limit == 3
    assert args.save_only_model is False
    assert args.report_to == "tensorboard"


def test_grpo_cli_defaults_preserve_checkpoint_behavior():
    args = train_cli._parse_args(
        [
            "grpo",
            "--model",
            "output/sft_checkpoint",
            "--gold-data",
            "data/gold.jsonl",
        ]
    )

    assert args.max_steps == -1
    assert args.save_strategy == "steps"
    assert args.save_steps == 100
    assert args.save_total_limit == 3
    assert args.save_only_model is False
    assert args.report_to == "tensorboard"


def test_grpo_config_kwargs_filter_unsupported_trl_args():
    class FakeGRPOConfig:
        def __init__(self, output_dir=None, max_completion_length=None, save_only_model=False):
            pass

    filtered, unsupported = _filter_supported_grpo_config_kwargs(
        {
            "output_dir": "output/grpo",
            "max_prompt_length": 4096,
            "max_completion_length": 512,
            "save_only_model": True,
        },
        FakeGRPOConfig,
    )

    assert filtered == {
        "output_dir": "output/grpo",
        "max_completion_length": 512,
        "save_only_model": True,
    }
    assert unsupported == ["max_prompt_length"]


def test_sft_label_preflight_cli_defaults():
    args = train_cli._parse_args(
        [
            "sft-label-preflight",
            "--model",
            "Qwen/Qwen2.5-3B",
            "--gold-data",
            "data/gold.jsonl",
        ]
    )

    assert args.max_length == 4096
    assert args.truncation_mode == "keep_start"
    assert args.min_target_retention == 1.0
    assert args.dataset_format == "conversational"
    assert args.local_files_only is False


def test_sft_label_visibility_detects_zero_label_truncation():
    class FakeTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def apply_chat_template(self, messages, tokenize=True, return_dict=True, add_generation_prompt=False):
            rendered = "".join(f"<{message['role']}>{message['content']}" for message in messages)
            if add_generation_prompt:
                rendered += "<assistant>"
            return {"input_ids": [ord(char) for char in rendered]}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(token) for token in ids)

    record = {
        "session_id": "s1",
        "trajectory": "x" * 20,
        "gold_summary": "gold summary",
        "prompt_format": train_cli.TRAJECTORY_SUMMARY_PROMPT_FORMAT,
        "summarizer_prompt_version": train_cli.SUMMARIZER_PROMPT_VERSION,
        "teacher_model": "teacher",
        "collected_at": "2026-05-25T00:00:00Z",
    }

    report = train_cli.assess_sft_label_token_visibility(
        [record],
        FakeTokenizer(),
        max_length=10,
        truncation_mode="keep_start",
        min_target_retention=1.0,
    )

    assert report["pass"] is False
    assert report["zero_unmasked_count"] == 1


def test_gold_safety_gate_accepts_v5_gold():
    report = train_cli.validate_gold_records_for_training([_gold_record()])

    assert report["valid_training_records"] == 1
    assert report["issue_records"] == 0


def test_gold_safety_gate_accepts_v6_concise_gold_with_clean_scan():
    record = _gold_record(
        prompt_version=train_cli.CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION,
        summary=(
            "The agent updated `foo.py` and the `parse_env_int` function. "
            "It ran `python3 test_foo.py`. "
            "The verification passed."
        ),
    )

    report = train_cli.validate_gold_records_for_training([record])
    split = train_cli.plan_training_splits([record], eval_ratio=0.0)

    assert report["valid_training_records"] == 1
    assert report["issue_records"] == 0
    assert split["eligible_records"] == 1
    assert split["hard_issue_counts"] == {}
    assert "concise_warning_short_summary_under_4_sentences" in split["review_issue_counts"]


def test_gold_safety_gate_rejects_unknown_prompt_version():
    record = _gold_record(prompt_version="trajectory_summary_v999")

    try:
        train_cli.validate_gold_records_for_training([record])
    except train_cli.TrainingGoldValidationError as exc:
        assert "summarizer_prompt_version_mismatch" in str(exc)
    else:
        raise AssertionError("unknown prompt version should fail the training safety gate")


def test_gold_safety_gate_rejects_v6_concise_hard_issues():
    record = _gold_record(
        prompt_version=train_cli.CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION,
        summary="The session could have been smoother.",
    )

    try:
        train_cli.validate_gold_records_for_training([record])
    except train_cli.TrainingGoldValidationError as exc:
        message = str(exc)
        assert "concise_quality_generic_template_phrase" in message
        assert "concise_quality_missing_concrete_evidence" in message
    else:
        raise AssertionError("v6 concise hard issues should fail the training safety gate")


def test_v6_concise_prompt_is_not_silently_treated_as_v5():
    record = _gold_record(prompt_version=train_cli.CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION)

    sample = train_cli.gold_record_to_sft_sample(record, conversational=True)

    assert sample["summarizer_prompt_version"] == train_cli.CONCISE_GROUNDED_SUMMARIZER_PROMPT_VERSION
    assert "concise grounded summary" in sample["prompt"][0]["content"]
    assert "Preserve the user goal" not in sample["prompt"][0]["content"]


def test_run_sft_passes_smoke_save_options_without_training(monkeypatch):
    captured = {}

    class FakeDataset:
        column_names = ["prompt", "completion"]

        def __len__(self):
            return 1

    def fake_run_sft_training(dataset, config):
        captured["dataset"] = dataset
        captured["config"] = config
        return config.output_dir

    monkeypatch.setattr(train_cli, "_load_gold_records", lambda path: [{"session_id": "s1"}])
    monkeypatch.setattr(train_cli, "_validate_training_gold_or_exit", lambda args, records: None)
    monkeypatch.setattr(train_cli, "_validate_training_quality_or_exit", lambda args, records: None)
    monkeypatch.setattr(train_cli, "build_sft_dataset", lambda records, conversational=True: FakeDataset())
    monkeypatch.setattr(train_cli, "run_sft_training", fake_run_sft_training)

    args = SimpleNamespace(
        gold_data="data/gold.jsonl",
        dataset_format="conversational",
        model="Qwen/Qwen2.5-3B",
        output_dir="output/sft_smoke",
        batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-6,
        epochs=1,
        max_steps=1,
        max_length=1024,
        bf16=True,
        save_strategy="no",
        save_steps=10,
        save_total_limit=1,
        save_only_model=True,
        report_to="none",
    )

    assert train_cli._run_sft(args) == "output/sft_smoke"
    assert len(captured["dataset"]) == 1
    config = captured["config"]
    assert config.max_steps == 1
    assert config.save_strategy == "no"
    assert config.save_steps == 10
    assert config.save_total_limit == 1
    assert config.save_only_model is True
    assert config.report_to == "none"


def test_run_grpo_passes_smoke_save_options_without_training(monkeypatch):
    captured = {}

    class FakeDataset:
        column_names = ["prompt", "trajectory", "gold_summary", "session_id"]

        def __len__(self):
            return 1

    def fake_run_grpo_training(dataset, config, reward_fn):
        captured["dataset"] = dataset
        captured["config"] = config
        captured["reward_fn"] = reward_fn
        return config.output_dir

    monkeypatch.setattr(train_cli.Path, "exists", lambda self: True)
    monkeypatch.setattr(train_cli, "_load_gold_records", lambda path: [{"session_id": "s1"}])
    monkeypatch.setattr(train_cli, "_validate_training_gold_or_exit", lambda args, records: None)
    monkeypatch.setattr(train_cli, "_validate_training_quality_or_exit", lambda args, records: None)
    monkeypatch.setattr(train_cli, "build_grpo_dataset", lambda records: FakeDataset())
    monkeypatch.setattr(train_cli, "run_grpo_training", fake_run_grpo_training)

    args = SimpleNamespace(
        gold_data="data/gold.jsonl",
        model="output/sft_checkpoint",
        output_dir="output/grpo_smoke",
        num_samples=2,
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=5e-7,
        epochs=1,
        max_steps=1,
        max_prompt_length=4096,
        max_length=512,
        beta=0.04,
        bf16=True,
        save_strategy="no",
        save_steps=10,
        save_total_limit=1,
        save_only_model=True,
        report_to="none",
        reward_dense_weight=0.2,
        reward_reference_weight=0.6,
        reward_structure_weight=0.2,
    )

    assert train_cli._run_grpo(args) == "output/grpo_smoke"
    assert len(captured["dataset"]) == 1
    config = captured["config"]
    assert config.num_samples == 2
    assert config.max_steps == 1
    assert config.max_prompt_length == 4096
    assert config.max_completion_length == 512
    assert config.save_strategy == "no"
    assert config.save_steps == 10
    assert config.save_total_limit == 1
    assert config.save_only_model is True
    assert config.report_to == "none"
