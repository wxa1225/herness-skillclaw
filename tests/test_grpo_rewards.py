"""Unit tests for GRPO reward functions."""

import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from evolve_server.pipeline.grpo_summarizer import summarize_sessions_with_grpo
from evolve_server.pipeline.summarizer import (
    SUMMARIZER_PROMPT_VERSION,
    TRAJECTORY_SUMMARY_PROMPT_FORMAT,
    build_session_trajectory,
)
from evolve_server.training.data_collector import collect_gold_summary
from evolve_server.training.collect import load_excluded_session_ids, plan_collect_sessions
from evolve_server.training.dataset_builder import (
    build_trajectory_summary_messages,
    gold_record_to_grpo_sample,
    gold_record_to_sft_sample,
)
from evolve_server.training.episodes import (
    EPISODE_CANDIDATE_POLICY_VERSION,
    EPISODE_TRAJECTORY_UNIT,
    plan_episode_collect_candidates,
    plan_episode_collect_inputs,
    plan_task_episodes,
)
from evolve_server.training.grpo_trainer import GRPOTrainingConfig, build_reward_fn
from evolve_server.training.inspect_gold import inspect_gold_records
from evolve_server.training.quality_scan import scan_gold_quality
from evolve_server.training.session_audit import audit_session_source
from evolve_server.training.segments import (
    SEGMENT_TRAJECTORY_UNIT,
    plan_task_segments,
    split_session_by_user_task,
)
from evolve_server.training.train import (
    TrainingGoldValidationError,
    assess_sft_readiness,
    evaluate_summary_predictions,
    plan_training_splits,
    preview_training_dataset,
    validate_gold_records_for_training,
    validate_gold_quality_for_training,
)
from evolve_server.training.rewards import (
    compute_combined_reward,
    compute_dense_proxy_reward,
    compute_grpo_reward_components,
    compute_grpo_summary_reward,
    compute_quality_penalties,
    compute_reference_reward,
    compute_session_judge_reward,
    compute_skill_verifier_reward,
    compute_structural_summary_reward,
    compute_summary_format_reward,
    extract_completion_text,
)


class TestCollectGoldSummary:
    def test_trajectory_builder_supports_hermes_instruction_response_schema(self):
        trajectory = build_session_trajectory(
            {
                "session_id": "hermes-schema",
                "turns": [
                    {
                        "instruction": "Create a script that counts cyclomatic complexity.",
                        "response": "I will install radon and write a Python script.",
                    }
                ],
            }
        )

        assert "Create a script that counts cyclomatic complexity." in trajectory
        assert "I will install radon and write a Python script." in trajectory

    def test_trajectory_builder_omits_duplicate_tool_call_json_response(self):
        trajectory = build_session_trajectory(
            {
                "session_id": "hermes-tool-call-response",
                "turns": [
                    {
                        "instruction": "Write a script.",
                        "response": (
                            '[{"id": "call-1", "type": "function", '
                            '"function": {"name": "write_file", "arguments": "{\\"path\\": \\"x.py\\"}"}}]'
                        ),
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "write_file",
                                    "arguments": '{"path": "x.py"}',
                                },
                            }
                        ],
                    }
                ],
            }
        )

        assert 'Agent: [{"id": "call-1"' not in trajectory
        assert "write_file" in trajectory

    def test_trajectory_builder_shows_changed_user_prompts(self):
        trajectory = build_session_trajectory(
            {
                "session_id": "multi-prompt-session",
                "turns": [
                    {
                        "instruction": "Create a script that finds large files.",
                        "response": "Created find_large_files.sh.",
                    },
                    {
                        "instruction": "Create a script that checks SSL certificates.",
                        "response": "Created check_ssl_certificate.py.",
                    },
                    {
                        "instruction": "Create a script that checks SSL certificates.",
                        "response": "Ran the SSL checker again.",
                    },
                ],
            }
        )

        assert "User: Create a script that finds large files." in trajectory
        assert "User: Create a script that checks SSL certificates." in trajectory
        assert trajectory.count("User: Create a script that checks SSL certificates.") == 1

    def test_collect_record_has_prompt_metadata(self):
        class FakeLLM:
            model = "Qwen-72B-Instruct"

            async def chat(self, messages, max_tokens=None, temperature=None):
                assert messages[0]["role"] == "system"
                assert messages[1]["role"] == "user"
                assert "=== TRAJECTORY ===" in messages[1]["content"]
                assert max_tokens == 2048
                assert temperature == 0.2
                return "gold summary"

        async def run():
            session = {
                "session_id": "s1",
                "turns": [
                    {
                        "prompt_text": "fix rewards",
                        "response_text": "edited rewards.py",
                    }
                ],
            }
            return await collect_gold_summary(FakeLLM(), session, teacher_model="Qwen-72B-Instruct")

        record = asyncio.run(run())
        metadata = record["metadata"]
        assert record["prompt_format"] == TRAJECTORY_SUMMARY_PROMPT_FORMAT
        assert record["teacher_model"] == "Qwen-72B-Instruct"
        assert record["summarizer_prompt_version"] == SUMMARIZER_PROMPT_VERSION
        assert record["collected_at"].endswith("Z")
        assert metadata["prompt_format"] == TRAJECTORY_SUMMARY_PROMPT_FORMAT
        assert metadata["teacher_model"] == "Qwen-72B-Instruct"
        assert metadata["summarizer_prompt_version"] == SUMMARIZER_PROMPT_VERSION
        assert metadata["collected_at"].endswith("Z")

    def test_collect_record_preserves_segment_metadata(self):
        class FakeLLM:
            model = "Qwen-72B-Instruct"

            async def chat(self, messages, max_tokens=None, temperature=None):
                return "segment gold summary"

        async def run():
            segments = split_session_by_user_task(
                {
                    "session_id": "raw-session",
                    "turns": [
                        {"instruction": "Task A", "response": "Did task A."},
                        {"instruction": "Task B", "response": "Did task B."},
                    ],
                }
            )
            return await collect_gold_summary(FakeLLM(), segments[1], teacher_model="Qwen-72B-Instruct")

        record = asyncio.run(run())
        assert record["session_id"] == "raw-session::seg002"
        assert record["trajectory_unit"] == SEGMENT_TRAJECTORY_UNIT
        assert record["source_session_id"] == "raw-session"
        assert record["segment_id"] == "raw-session::seg002"
        assert record["segment_index"] == 2
        assert record["metadata"]["trajectory_unit"] == SEGMENT_TRAJECTORY_UNIT
        assert record["metadata"]["source_session_id"] == "raw-session"
        assert record["metadata"]["segment_count"] == 2

    def test_collect_record_preserves_episode_metadata(self):
        class FakeLLM:
            model = "Qwen-72B-Instruct"

            async def chat(self, messages, max_tokens=None, temperature=None):
                return "episode gold summary"

        async def run():
            episodes, _ = plan_episode_collect_inputs(
                [
                    {
                        "session_id": "raw-session",
                        "turns": [
                            {
                                "instruction": "Create a Python script that parses CSV files.",
                                "response": "Wrote the first version and explained how it runs.",
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {"path": "parser.py", "content": "print('parse')"}
                                            ),
                                        },
                                    }
                                ],
                            },
                            {
                                "instruction": "Add validation for missing input files.",
                                "response": (
                                    "Updated the same script with validation. outcome=success. "
                                    "Files changed: parser.py. "
                                    "Verification command: python3 parser.py. "
                                    "Verification output: exit_code=0. Blockers: none. The task is complete."
                                ),
                                "tool_calls": [
                                    {
                                        "id": "call-2",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {"path": "parser.py", "content": "print('validate')"}
                                            ),
                                        },
                                    },
                                    {
                                        "id": "call-3",
                                        "function": {
                                            "name": "terminal",
                                            "arguments": json.dumps({"command": "python3 parser.py"}),
                                        },
                                    },
                                ],
                                "tool_results": [
                                    {
                                        "tool_name": "write_file",
                                        "content": '{"bytes_written": 17, "dirs_created": true}',
                                    },
                                    {
                                        "tool_name": "terminal",
                                        "command": "python3 parser.py",
                                        "content": '{"output": "validate\\n", "exit_code": 0, "error": null}',
                                    },
                                ],
                            },
                        ],
                    }
                ],
                candidate_policy="auto-collect",
                sample_auto=1,
                min_review_chars=20,
                min_filter_chars=10,
            )
            return await collect_gold_summary(FakeLLM(), episodes[0], teacher_model="Qwen-72B-Instruct")

        record = asyncio.run(run())
        assert record["session_id"] == "raw-session::ep001"
        assert record["trajectory_unit"] == EPISODE_TRAJECTORY_UNIT
        assert record["source_session_id"] == "raw-session"
        assert record["episode_id"] == "raw-session::ep001"
        assert record["episode_index"] == 1
        assert record["episode_count"] == 1
        assert record["segment_ids"] == ["raw-session::seg001", "raw-session::seg002"]
        assert record["episode_merge_reason"] == "same_artifact"
        assert record["candidate_policy_version"] == EPISODE_CANDIDATE_POLICY_VERSION
        assert record["candidate_bucket"] == "auto_collect"
        assert record["metadata"]["episode_id"] == "raw-session::ep001"
        assert record["metadata"]["candidate_policy_version"] == EPISODE_CANDIDATE_POLICY_VERSION

    def test_plan_collect_sessions_excludes_before_limit_without_side_effects(self):
        sessions = [
            {"session_id": "heldout-1"},
            {"session_id": "train-1"},
            {"session_id": "heldout-2"},
            {"session_id": "train-2"},
            {"session_id": "train-3"},
        ]

        selected, report = plan_collect_sessions(
            sessions,
            exclude_session_ids={"heldout-1", "heldout-2"},
            limit=2,
        )

        assert [record["session_id"] for record in selected] == ["train-1", "train-2"]
        assert report["input_sessions"] == 5
        assert report["excluded_by_session_id"] == 2
        assert report["available_after_exclusions"] == 3
        assert report["selected_sessions"] == 2
        assert report["writes_files"] is False
        assert report["calls_teacher"] is False

    def test_plan_collect_sessions_can_target_include_ids_for_smoke(self):
        sessions = [
            {"session_id": "a"},
            {"session_id": "problem"},
            {"session_id": "b"},
            {"session_id": "heldout"},
        ]

        selected, report = plan_collect_sessions(
            sessions,
            include_session_ids={"problem", "heldout", "missing"},
            exclude_session_ids={"heldout"},
            limit=0,
        )

        assert [record["session_id"] for record in selected] == ["problem"]
        assert report["include_session_ids"] == 3
        assert report["skipped_by_include"] == 2
        assert report["included_but_excluded"] == 1
        assert report["missing_include_session_ids_preview"] == ["missing"]
        assert report["include_excluded_session_ids_preview"] == ["heldout"]
        assert report["writes_files"] is False
        assert report["calls_teacher"] is False

    def test_task_segmenter_splits_on_changed_user_prompt(self):
        session = {
            "session_id": "raw",
            "turns": [
                {"instruction": "Task A", "response": "Started A."},
                {"instruction": "Task A", "response": "Finished A."},
                {"instruction": "Task B", "response": "Finished B."},
            ],
        }

        segments = split_session_by_user_task(session)

        assert [segment["session_id"] for segment in segments] == ["raw::seg001", "raw::seg002"]
        assert [len(segment["turns"]) for segment in segments] == [2, 1]
        assert segments[0]["metadata"]["segment_user_prompt"] == "Task A"
        assert segments[1]["metadata"]["segment_user_prompt"] == "Task B"
        assert segments[1]["metadata"]["segment_count"] == 2

    def test_plan_task_segments_can_target_segment_ids(self):
        sessions = [
            {
                "session_id": "raw",
                "turns": [
                    {"instruction": "Task A", "response": "Started A."},
                    {"instruction": "Task B", "response": "Finished B."},
                ],
            }
        ]

        selected, report = plan_task_segments(
            sessions,
            include_segment_ids={"raw::seg002", "missing::seg001"},
        )

        assert [segment["session_id"] for segment in selected] == ["raw::seg002"]
        assert report["trajectory_unit"] == SEGMENT_TRAJECTORY_UNIT
        assert report["total_segments"] == 2
        assert report["selected_segments"] == 1
        assert report["missing_include_segment_ids_preview"] == ["missing::seg001"]
        assert report["segment_count_per_session_stats"]["max"] == 2

    def test_episode_planner_keeps_independent_adjacent_segments(self):
        sessions = [
            {
                "session_id": "raw",
                "turns": [
                    {
                        "instruction": "Create a bash script that finds large files.",
                        "response": "Created find_large_files.sh.",
                    },
                    {
                        "instruction": "Write a Python script that extracts links from markdown.",
                        "response": "Created extract_links.py.",
                    },
                ],
            }
        ]

        episodes, report = plan_task_episodes(sessions, min_review_chars=100, min_filter_chars=50)

        assert report["trajectory_unit"] == EPISODE_TRAJECTORY_UNIT
        assert report["task_segments"] == 2
        assert report["planned_episodes"] == 2
        assert report["merged_count"] == 0
        assert [episode["segment_ids"] for episode in episodes] == [["raw::seg001"], ["raw::seg002"]]
        assert episodes[0]["metadata"]["episode_id"] == "raw::ep001"
        assert episodes[0]["metadata"]["segment_ids"] == ["raw::seg001"]
        assert episodes[0]["metadata"]["episode_merge_reason"] == "single_segment"

    def test_episode_planner_merges_adjacent_same_artifact_continuation(self):
        sessions = [
            {
                "session_id": "raw",
                "turns": [
                    {
                        "instruction": "Create a Python script that parses CSV files.",
                        "response": "Wrote the first version.",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "/tmp/parser.py", "content": "print('parse')"}
                                    ),
                                },
                            }
                        ],
                    },
                    {
                        "instruction": "Add error handling for missing input files.",
                        "response": (
                            "Updated the same script with error handling. outcome=success. "
                            "Files changed: /tmp/parser.py. "
                            "Verification command: python3 /tmp/parser.py. "
                            "Verification output: exit_code=0. Blockers: none. The task is complete."
                        ),
                        "tool_calls": [
                            {
                                "id": "call-2",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "/tmp/parser.py", "content": "print('handled')"}
                                    ),
                                },
                            },
                            {
                                "id": "call-3",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": "python3 /tmp/parser.py"}),
                                },
                            },
                        ],
                        "tool_results": [
                            {
                                "tool_name": "write_file",
                                "content": '{"bytes_written": 16, "dirs_created": true}',
                            },
                            {
                                "tool_name": "terminal",
                                "command": "python3 /tmp/parser.py",
                                "content": '{"output": "handled\\n", "exit_code": 0, "error": null}',
                            },
                        ],
                    },
                ],
            }
        ]

        episodes, report = plan_task_episodes(sessions, min_review_chars=100, min_filter_chars=50)

        assert report["task_segments"] == 2
        assert report["planned_episodes"] == 1
        assert report["merged_count"] == 1
        assert report["merge_reason_counts"]["same_artifact"] == 1
        assert episodes[0]["trajectory_unit"] == EPISODE_TRAJECTORY_UNIT
        assert episodes[0]["segment_ids"] == ["raw::seg001", "raw::seg002"]
        assert episodes[0]["metadata"]["episode_merge_reason"] == "same_artifact"
        assert episodes[0]["action"] == "merge"

    def test_episode_planner_marks_very_low_evidence_for_filter(self):
        sessions = [
            {
                "session_id": "raw",
                "turns": [
                    {
                        "instruction": "Create a bash script that prints hello.",
                        "response": (
                            '[{"id": "call-1", "type": "function", '
                            '"function": {"name": "write_file", "arguments": "{\\"path\\": \\"hello.sh\\", '
                            '\\"content\\": \\"echo hello\\"}"}}]'
                        ),
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "hello.sh", "content": "echo hello"}),
                                },
                            }
                        ],
                    }
                ],
            }
        ]

        episodes, report = plan_task_episodes(sessions, min_review_chars=1000, min_filter_chars=1000)

        assert report["filtered_count"] == 1
        assert report["review_count"] == 0
        assert episodes[0]["action"] == "filter"
        assert "very_short_trajectory" in episodes[0]["filter_reason"]
        assert episodes[0]["evidence_flags"]["thin_evidence"] is True
        assert episodes[0]["metadata"]["review_reason"]

    def test_episode_candidate_policy_buckets_collect_review_and_exclude(self):
        long_agent_text = (
            "The agent described the approach, wrote the script, and explained how to run it. "
            "It covered expected inputs, output behavior, and basic limitations. "
            "outcome=success. Files changed: find_broken_links.sh. "
            "Verification command: find . -xtype l. "
            "Verification output: exit_code=0, stdout was empty. Blockers: none. The task is complete. "
        ) * 5
        sessions = [
            {
                "session_id": "short-ok",
                "turns": [
                    {
                        "instruction": "Create a bash script that finds broken symlinks.",
                        "response": long_agent_text,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": "find . -xtype l"}),
                                },
                            }
                        ],
                        "tool_results": [
                            {
                                "tool_name": "terminal",
                                "command": "find . -xtype l",
                                "content": '{"output": "", "exit_code": 0, "error": null}',
                            }
                        ],
                    }
                ],
            },
            {
                "session_id": "manual",
                "turns": [
                    {
                        "instruction": "Write a Python script that extracts links from markdown.",
                        "response": long_agent_text,
                    }
                ],
            },
            {
                "session_id": "exclude",
                "turns": [
                    {
                        "instruction": "Create a bash script that prints hello.",
                        "response": (
                            '[{"id": "call-2", "type": "function", '
                            '"function": {"name": "write_file", "arguments": "{\\"path\\": \\"hello.sh\\", '
                            '\\"content\\": \\"echo hello\\"}"}}]'
                        ),
                        "tool_calls": [
                            {
                                "id": "call-2",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "hello.sh", "content": "echo hello"}),
                                },
                            }
                        ],
                    }
                ],
            },
        ]

        candidates, report = plan_episode_collect_candidates(
            sessions,
            min_review_chars=1000,
            min_filter_chars=420,
            examples=3,
            sample_auto=1,
            sample_seed="unit-test",
        )

        assert report["candidate_policy_version"] == EPISODE_CANDIDATE_POLICY_VERSION
        assert report["candidate_bucket_counts"]["auto_collect"] == 1
        assert report["candidate_bucket_counts"]["manual_review"] == 1
        assert report["candidate_bucket_counts"]["exclude"] == 1
        assert report["candidate_reason_counts"]["short_but_has_agent_and_tool"] == 1
        assert report["candidate_reason_counts"]["agent_only_no_tool_calls"] == 1
        assert report["candidate_reason_counts"]["planner_filter"] == 1
        assert report["writes_files"] is False
        assert report["calls_teacher"] is False
        assert report["writes_candidate_file"] is False
        assert report["auto_collect_sample"]["requested"] == 1
        assert report["auto_collect_sample"]["selected"] == 1
        assert report["auto_collect_sample"]["examples"][0]["candidate_bucket"] == "auto_collect"
        assert {candidate["candidate_bucket"] for candidate in candidates} == {
            "auto_collect",
            "manual_review",
            "exclude",
        }

    def test_episode_collect_inputs_selects_auto_sample_without_side_effects(self):
        long_agent_text = (
            "The agent described the approach, wrote the script, and explained how to run it. "
            "It covered expected inputs, output behavior, and basic limitations. "
            "outcome=success. Files changed: find_broken_links.sh. "
            "Verification command: find . -xtype l. "
            "Verification output: exit_code=0, stdout was empty. Blockers: none. The task is complete. "
        ) * 5
        sessions = [
            {
                "session_id": "auto-a",
                "turns": [
                    {
                        "instruction": "Create a bash script that finds broken symlinks.",
                        "response": long_agent_text,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": "find . -xtype l"}),
                                },
                            }
                        ],
                        "tool_results": [
                            {
                                "tool_name": "terminal",
                                "command": "find . -xtype l",
                                "content": '{"output": "", "exit_code": 0, "error": null}',
                            }
                        ],
                    }
                ],
            },
            {
                "session_id": "manual",
                "turns": [
                    {
                        "instruction": "Write a Python script that extracts links from markdown.",
                        "response": long_agent_text,
                    }
                ],
            },
        ]

        selected, report = plan_episode_collect_inputs(
            sessions,
            candidate_policy="auto-collect",
            sample_auto=1,
            min_review_chars=1000,
            min_filter_chars=420,
        )

        assert len(selected) == 1
        assert selected[0]["trajectory_unit"] == EPISODE_TRAJECTORY_UNIT
        assert selected[0]["candidate_bucket"] == "auto_collect"
        assert selected[0]["metadata"]["candidate_policy_version"] == EPISODE_CANDIDATE_POLICY_VERSION
        assert report["selected_episodes"] == 1
        assert report["candidate_bucket_counts"]["auto_collect"] == 1
        assert report["candidate_bucket_counts"]["manual_review"] == 1
        assert report["auto_collect_sample"]["requested"] == 1
        assert report["writes_files"] is False
        assert report["calls_teacher"] is False
        assert report["writes_gold_file"] is False

    def test_episode_candidate_policy_demotes_rich_unfinished_outcome(self):
        sessions = [
            {
                "session_id": "unfinished",
                "turns": [
                    {
                        "instruction": (
                            "Create file_stats.py, run tests, and finish with outcome plus verification."
                        ),
                        "response": (
                            "I created the test file and ran python3 run_tests.py. "
                            "Next, let's create the markdown fixture and rerun the tests."
                        ),
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "file_stats.py", "content": "def count_extensions(root): return {}"}
                                    ),
                                },
                            },
                            {
                                "id": "call-2",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": "python3 run_tests.py"}),
                                },
                            },
                        ],
                        "tool_results": [
                            {
                                "tool_name": "write_file",
                                "content": '{"bytes_written": 38, "dirs_created": true}',
                            },
                            {
                                "tool_name": "terminal",
                                "command": "python3 run_tests.py",
                                "content": '{"output": "FAILED (failures=1)", "exit_code": 1, "error": null}',
                            },
                        ],
                        "injected_skills": ["test-driven-development"],
                    }
                ],
            }
        ]

        episodes, episode_report = plan_task_episodes(
            sessions,
            min_review_chars=120,
            min_filter_chars=80,
        )
        candidates, candidate_report = plan_episode_collect_candidates(
            sessions,
            min_review_chars=120,
            min_filter_chars=80,
            examples=2,
        )

        assert episode_report["review_count"] == 1
        assert episodes[0]["evidence_band"] == "rich"
        assert episodes[0]["evidence_flags"]["completion_evidence_ready"] is False
        assert episodes[0]["evidence_flags"]["unfinished_final_response"] is True
        assert "missing_final_outcome" in episodes[0]["review_reason"]
        assert "unfinished_final_response" in episodes[0]["review_reason"]
        assert candidate_report["candidate_bucket_counts"]["manual_review"] == 1
        assert candidate_report["candidate_reason_counts"]["missing_final_outcome_schema"] == 1
        assert candidates[0]["candidate_bucket"] == "manual_review"
        assert candidates[0]["candidate_reason"] == "missing_final_outcome_schema"

    def test_episode_candidate_policy_demotes_verified_files_without_outcome_schema(self):
        sessions = [
            {
                "session_id": "verified-no-outcome",
                "turns": [
                    {
                        "instruction": (
                            "Create file_stats.py and test_file_stats.py, run verification, and provide a final report."
                        ),
                        "response": (
                            "Created file_stats.py and test_file_stats.py. "
                            "Files changed: file_stats.py, test_file_stats.py. "
                            "Verification command: python3 test_file_stats.py. "
                            "Verification output: python3 assertion passed. "
                            "Blockers: none. The task is complete."
                        ),
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "file_stats.py", "content": "def count_extensions(root): return {}"}
                                    ),
                                },
                            },
                            {
                                "id": "call-2",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "test_file_stats.py", "content": "assert True"}
                                    ),
                                },
                            },
                            {
                                "id": "call-3",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": "python3 test_file_stats.py"}),
                                },
                            },
                        ],
                        "tool_results": [
                            {
                                "tool_name": "write_file",
                                "content": '{"bytes_written": 38, "dirs_created": true}',
                            },
                            {
                                "tool_name": "write_file",
                                "content": '{"bytes_written": 11, "dirs_created": true}',
                            },
                            {
                                "tool_name": "terminal",
                                "command": "python3 test_file_stats.py",
                                "content": '{"output": "python3 assertion passed\\n", "exit_code": 0, "error": null}',
                            },
                        ],
                        "read_skills": [{"skill_name": "test-driven-development"}],
                    }
                ],
            }
        ]

        episodes, _ = plan_task_episodes(
            sessions,
            min_review_chars=120,
            min_filter_chars=80,
        )
        candidates, candidate_report = plan_episode_collect_candidates(
            sessions,
            min_review_chars=120,
            min_filter_chars=80,
            examples=2,
        )

        assert episodes[0]["evidence_band"] == "rich"
        assert episodes[0]["evidence_flags"]["verification_command_visible"] is True
        assert episodes[0]["evidence_flags"]["verification_output_visible"] is True
        assert episodes[0]["evidence_flags"]["final_outcome_visible"] is False
        assert episodes[0]["evidence_flags"]["final_outcome_schema_visible"] is False
        assert episodes[0]["evidence_flags"]["final_report_complete"] is False
        assert "missing_final_outcome_schema" in episodes[0]["review_reason"]
        assert candidate_report["candidate_bucket_counts"].get("auto_collect", 0) == 0
        assert candidate_report["candidate_bucket_counts"]["manual_review"] == 1
        assert candidate_report["candidate_reason_counts"]["missing_final_outcome_schema"] == 1
        assert candidates[0]["candidate_bucket"] == "manual_review"
        assert candidates[0]["candidate_reason"] == "missing_final_outcome_schema"

    def test_episode_candidate_policy_collects_complete_files_changed_report(self):
        sessions = [
            {
                "session_id": "complete-final-report",
                "turns": [
                    {
                        "instruction": (
                            "Create file_stats.py and test_file_stats.py, run verification, and provide a final report."
                        ),
                        "response": (
                            "outcome=success\n"
                            "files_changed=file_stats.py,test_file_stats.py\n"
                            "verification_commands=python3 test_file_stats.py\n"
                            "verification_stdout_stderr=python3 assertion passed, exit code 0\n"
                            "blockers=none<|im_end|>"
                        ),
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "file_stats.py", "content": "def count_extensions(root): return {}"}
                                    ),
                                },
                            },
                            {
                                "id": "call-2",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "test_file_stats.py", "content": "assert True"}
                                    ),
                                },
                            },
                            {
                                "id": "call-3",
                                "function": {
                                    "name": "terminal",
                                    "arguments": json.dumps({"command": "python3 test_file_stats.py"}),
                                },
                            },
                        ],
                        "tool_results": [
                            {
                                "tool_name": "write_file",
                                "content": '{"bytes_written": 38, "dirs_created": true}',
                            },
                            {
                                "tool_name": "write_file",
                                "content": '{"bytes_written": 11, "dirs_created": true}',
                            },
                            {
                                "tool_name": "terminal",
                                "command": "python3 test_file_stats.py",
                                "content": '{"output": "python3 assertion passed\\n", "exit_code": 0, "error": null}',
                            },
                        ],
                        "read_skills": [{"skill_name": "test-driven-development"}],
                    }
                ],
            }
        ]

        episodes, _ = plan_task_episodes(
            sessions,
            min_review_chars=120,
            min_filter_chars=80,
        )
        candidates, candidate_report = plan_episode_collect_candidates(
            sessions,
            min_review_chars=120,
            min_filter_chars=80,
            examples=2,
        )

        assert episodes[0]["evidence_band"] == "rich"
        assert episodes[0]["evidence_flags"]["final_outcome_schema_visible"] is True
        assert episodes[0]["evidence_flags"]["final_changed_files_visible"] is True
        assert episodes[0]["evidence_flags"]["final_blocker_status_visible"] is True
        assert episodes[0]["evidence_flags"]["verification_command_visible"] is True
        assert episodes[0]["evidence_flags"]["verification_output_visible"] is True
        assert episodes[0]["evidence_flags"]["final_report_complete"] is True
        assert episodes[0]["evidence_flags"]["completion_evidence_ready"] is True
        assert candidate_report["candidate_bucket_counts"]["auto_collect"] == 1
        assert candidate_report["candidate_bucket_counts"].get("manual_review", 0) == 0
        assert candidates[0]["candidate_bucket"] == "auto_collect"
        assert candidates[0]["candidate_reason"] == "ready_episode"

    def test_load_excluded_session_ids_reads_session_id_and_id_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "excluded.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps({"session_id": "eval-1"}),
                        json.dumps({"id": "eval-2"}),
                        "not-json",
                    ]
                ),
                encoding="utf-8",
            )

            excluded, report = load_excluded_session_ids([str(path)])

        assert excluded == {"eval-1", "eval-2"}
        assert report["total_excluded_session_ids"] == 2
        assert report["sources"][0]["exists"] is True
        assert report["sources"][0]["session_ids"] == 2
        assert report["sources"][0]["invalid_lines"] == 1

    def test_audit_session_source_is_read_only_and_reports_collect_eligibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "sessions.jsonl"
            exclude_path = Path(tmpdir) / "heldout.jsonl"
            input_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "session_id": "good",
                                "turns": [
                                    {
                                        "instruction": "Fix the summarizer reward alignment.",
                                        "response": "Inspected rewards.py and used dataset columns.",
                                    }
                                ],
                            }
                        ),
                        json.dumps({"session_id": "bad-empty", "turns": []}),
                        json.dumps(
                            {
                                "session_id": "bad-json-payload",
                                "turns": [
                                    {
                                        "instruction": (
                                            '{"session_id":"old","total_interactions":1,'
                                            '"interactions":[],"tool_calls":[]}'
                                        ),
                                        "response": "This is an old JSON payload prompt.",
                                    }
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "session_id": "heldout",
                                "turns": [
                                    {
                                        "instruction": "Reserved eval task.",
                                        "response": "This should be excluded.",
                                    }
                                ],
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            exclude_path.write_text(json.dumps({"session_id": "heldout"}), encoding="utf-8")

            report = audit_session_source(
                str(input_path),
                exclude_session_ids_from=[str(exclude_path)],
                limit=10,
                examples=10,
                min_trajectory_chars=20,
            )

        assert report["writes_files"] is False
        assert report["calls_teacher"] is False
        assert report["selection_plan"]["excluded_by_session_id"] == 1
        assert report["selected_sessions"] == 3
        assert report["eligible_for_collect"] == 1
        assert report["hard_issue_records"] == 2
        assert report["hard_issue_counts"]["no_turns"] == 1
        assert report["hard_issue_counts"]["json_payload_user_text"] == 1
        assert report["manual_review_records"] == 1
        assert report["review_issue_counts"]["single_turn_review"] == 2
        assert report["unique_user_prompt_count_stats"]["max"] == 1
        assert report["multi_prompt_records"] == 0
        assert report["clean_examples"] == []


class TestInspectGold:
    def test_inspect_gold_records_detects_current_and_legacy_records(self):
        report = inspect_gold_records(
            [
                {
                    "session_id": "new",
                    "trajectory": "new trajectory",
                    "gold_summary": "new summary",
                    "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                    "teacher_model": "Qwen-72B-Instruct",
                    "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                    "collected_at": "2026-05-24T00:00:00Z",
                },
                {
                    "session_id": "old",
                    "trajectory": "old trajectory",
                    "gold_summary": "old summary",
                },
            ]
        )

        assert report["inspected_records"] == 2
        assert report["current_prompt_records"] == 1
        assert report["likely_legacy_or_mismatch_records"] == 1
        assert report["prompt_format_counts"][TRAJECTORY_SUMMARY_PROMPT_FORMAT] == 1
        assert report["prompt_format_counts"]["(missing)"] == 1


class TestQualityScan:
    def test_quality_scan_detects_clean_current_and_legacy_markdown(self):
        good_summary = (
            "The goal was to fix the summarizer training route. "
            "The agent inspected the dataset and reward code. "
            "It aligned the prompt across collect, SFT, GRPO, and inference. "
            "The relevant skill guidance was handled as part of the session trajectory. "
            "A key turning point was finding that old gold lacked prompt provenance. "
            "The tool usage helped verify schema and reward behavior. "
            "The outcome was a safer training pipeline. "
            "The result still needs a small SFT run before GRPO."
        )
        report = scan_gold_quality(
            [
                {
                    "session_id": "new",
                    "trajectory": "Task: fix summarizer training",
                    "gold_summary": good_summary,
                    "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                    "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                },
                {
                    "session_id": "old",
                    "trajectory": "Task: old summary",
                    "gold_summary": "**Goal**: Do something.\n1. First step.",
                },
            ]
        )

        assert report["inspected_records"] == 2
        assert report["current_prompt_records"] == 1
        assert report["likely_legacy_or_mismatch_records"] == 1
        assert report["format_hit_counts"]["markdown_bold"] == 1
        assert report["format_hit_counts"]["numbered_list"] == 1
        assert report["target_length_count"] == 1
        assert report["issue_examples"]

    def test_quality_scan_reports_ideal_acceptable_and_risky_lengths(self):
        def summary_with_sentences(n):
            return " ".join(f"Sentence {i} covers the session." for i in range(1, n + 1))

        report = scan_gold_quality(
            [
                {
                    "session_id": "ideal",
                    "trajectory": "Task: ideal",
                    "gold_summary": summary_with_sentences(8),
                    "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                    "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                },
                {
                    "session_id": "complex",
                    "trajectory": "Task: complex",
                    "gold_summary": summary_with_sentences(13),
                    "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                    "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                },
                {
                    "session_id": "too_long",
                    "trajectory": "Task: too long",
                    "gold_summary": summary_with_sentences(16),
                    "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                    "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                },
                {
                    "session_id": "too_short",
                    "trajectory": "Task: too short",
                    "gold_summary": summary_with_sentences(5),
                    "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
                    "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
                },
            ],
            examples=10,
        )

        assert report["ideal_length_count"] == 1
        assert report["acceptable_long_count"] == 1
        assert report["target_length_count"] == 2
        assert report["too_long_count"] == 1
        assert report["under_informative_count"] == 1


class TestDenseProxyReward:
    def test_identical_text_high_score(self):
        text = "The agent read the python_coding skill and successfully wrote a new file."
        score = compute_dense_proxy_reward(text, text)
        assert score > 0.8

    def test_empty_summary_zero(self):
        trajectory = "The agent used bash and write tools to create a script."
        assert compute_dense_proxy_reward("", trajectory) == 0.0

    def test_no_overlap_low_score(self):
        summary = "The sky is blue today"
        trajectory = "The agent read python_coding and modified file_io"
        score = compute_dense_proxy_reward(summary, trajectory)
        assert score < 0.3

    def test_skill_mention_bonus(self):
        trajectory = "Step 1 | read_skills=['python_coding'] → Agent wrote code"
        summary = "Agent referenced python_coding skill and used it effectively"
        score_with_bonus = compute_dense_proxy_reward(summary, trajectory)
        # Bonus for matching skill names
        summary_no_skill = "Agent used the tools effectively to solve the problem"
        score_without = compute_dense_proxy_reward(summary_no_skill, trajectory)
        assert score_with_bonus >= score_without

    def test_bounded_0_to_1(self):
        for s in ["hello world", "", "a" * 1000]:
            for t in ["hello world", "", "b" * 1000]:
                score = compute_dense_proxy_reward(s, t)
                assert 0.0 <= score <= 1.0


class TestReferenceReward:
    def test_reference_overlap_high_for_matching_summary(self):
        summary = "The agent read python_coding and wrote focused unit tests"
        gold = "The agent read python_coding and wrote focused unit tests"
        assert compute_reference_reward(summary, gold) > 0.8

    def test_grpo_summary_reward_uses_gold_and_trajectory(self):
        trajectory = "Agent read python_coding and wrote pytest tests for rewards"
        gold = "The agent used python_coding guidance and added pytest reward tests"
        good = "The agent used python_coding guidance and added pytest reward tests"
        bad = "The model discussed database migrations and deployment"
        assert compute_grpo_summary_reward(good, trajectory, gold) > compute_grpo_summary_reward(
            bad, trajectory, gold
        )

    def test_extract_completion_text_handles_chat_payloads(self):
        completion = [{"role": "assistant", "content": "summary text"}]
        assert extract_completion_text(completion) == "summary text"

    def test_summary_format_reward_penalizes_json_and_short_text(self):
        good = (
            "The goal was to update reward handling. The agent inspected the training files. "
            "It followed the trajectory from dataset construction to reward computation. "
            "The python_coding skill guidance was relevant. A critical turning point was finding bad alignment. "
            "The tool usage was effective for reading and editing files. The outcome was a safer GRPO path. "
            "The final result still needs real training validation."
        )
        bad = '{"summary": "too short"}'
        assert compute_summary_format_reward(good) > compute_summary_format_reward(bad)

    def test_structural_reward_prefers_required_summary_dimensions(self):
        trajectory = (
            "Task: fix GRPO reward alignment\n"
            "[Step 1] | read_skills=['python_coding']\n"
            "  Tools:\n"
            "    sed(...)\n"
            "  Agent: Found idx_i mismatch and fixed rewards.py"
        )
        good = (
            "The goal was to fix GRPO reward alignment for summarizer training. "
            "The trajectory started with inspecting the training files. "
            "Then the agent found that rewards were aligned by idx_i instead of dataset columns. "
            "The python_coding skill was relevant because it guided safe code edits. "
            "A critical turning point was identifying shuffle and batch mismatch risk. "
            "The sed and edit tools were used effectively to update the files. "
            "The outcome was a safer reward path based on trajectory and gold summary columns. "
            "The final quality still needs validation with SFT and GRPO smoke tests."
        )
        bad = "The model discussed databases."
        assert compute_structural_summary_reward(good, trajectory) > compute_structural_summary_reward(
            bad,
            trajectory,
        )

    def test_quality_penalty_weight_defaults_to_legacy_reward(self):
        trajectory = "The agent fixed env_int.py and ran python3 test_env_int.py."
        gold = "The agent fixed env_int.py and verified it with python3 test_env_int.py."
        summary = "The agent fixed env_int.py and verified it with python3 test_env_int.py."
        assert compute_grpo_summary_reward(summary, trajectory, gold) == compute_grpo_summary_reward(
            summary,
            trajectory,
            gold,
            quality_penalty_weight=0.0,
        )

    def test_quality_penalty_reduces_repeated_summary_reward(self):
        trajectory = "The agent fixed env_int.py and ran python3 test_env_int.py."
        gold = "The agent fixed env_int.py and verified it with python3 test_env_int.py."
        good = (
            "The task was to fix env_int.py. The agent inspected parse_env_int. "
            "It updated the function and ran python3 test_env_int.py. The tests passed. "
            "The final result handled invalid environment values. The fix was complete."
        )
        repeated = good + " The tests passed."
        assert compute_grpo_summary_reward(
            repeated,
            trajectory,
            gold,
            quality_penalty_weight=0.25,
        ) < compute_grpo_summary_reward(good, trajectory, gold, quality_penalty_weight=0.25)

    def test_quality_penalty_flags_incomplete_ending(self):
        trajectory = "The agent fixed loader.py and ran python3 test_loader.py."
        gold = "The agent fixed loader.py and verified test_loader.py."
        summary = (
            "The task was to fix loader.py. The agent inspected load_items. "
            "It patched file handling and ran python3 test_loader.py. The tests passed. "
            "The final result handled missing files and"
        )
        penalties = compute_quality_penalties(summary, trajectory, gold)
        assert penalties["incomplete_ending"]["flag"] is True

    def test_quality_penalty_is_conservative_for_skill_injection_fact(self):
        trajectory = "Step 1 | injected=['dogfood', 'yuanbao']\nAgent fixed ports.py."
        gold = "The agent fixed ports.py and noted dogfood and yuanbao were injected but not directly used."
        summary = (
            "The task was to fix ports.py. The agent created parse_ports and test_ports.py. "
            "The dogfood and yuanbao skills were injected but not directly used. "
            "The tests passed after the implementation. The result was successful. "
            "No unsupported skill usefulness claim was made."
        )
        penalties = compute_quality_penalties(summary, trajectory, gold)
        assert penalties["unsupported_skill_claim"]["flag"] is False

    def test_quality_penalty_flags_unsupported_skill_value_claim(self):
        trajectory = "Step 1 | injected=['dogfood', 'yuanbao']\nAgent fixed ports.py."
        gold = "The agent fixed ports.py and noted dogfood and yuanbao were injected but not directly used."
        summary = (
            "The task was to fix ports.py. The agent created parse_ports and test_ports.py. "
            "The dogfood and yuanbao skills were effective and provided necessary guidance. "
            "The tests passed after the implementation. The result was successful. "
            "The summary otherwise contains concrete task evidence."
        )
        penalties = compute_quality_penalties(summary, trajectory, gold)
        assert penalties["unsupported_skill_claim"]["flag"] is True

    def test_quality_penalty_flags_contradiction(self):
        trajectory = "The initial test failed, then the agent fixed unique.py."
        gold = "The agent fixed unique.py after an initial test failure."
        summary = (
            "The task was to fix unique.py. The agent saw an initial failure in test_unique.py. "
            "There were no issues during the process. The agent patched unique_items. "
            "The final tests passed. The result preserved order while removing duplicates."
        )
        penalties = compute_quality_penalties(summary, trajectory, gold)
        assert penalties["contradiction"]["flag"] is True

    def test_quality_penalty_flags_generic_template_phrase(self):
        trajectory = "The agent fixed rowparse.py and ran python3 test_rowparse.py."
        gold = "The agent fixed rowparse.py and verified test_rowparse.py."
        summary = (
            "The task was to fix rowparse.py. The agent updated parse_row. "
            "The skills provided necessary guidance and adhered to best practices. "
            "The tests passed after python3 test_rowparse.py. The result was successful. "
            "The session could have been smoother with more detailed feedback."
        )
        penalties = compute_quality_penalties(summary, trajectory, gold)
        assert penalties["generic_template"]["flag"] is True

    def test_quality_penalty_flags_missing_concrete_evidence(self):
        trajectory = "The agent fixed metrics.py ratio() and ran python3 test_metrics.py."
        gold = "The agent fixed metrics.py ratio() and verified python3 test_metrics.py."
        summary = (
            "The task was to fix a calculation issue. The agent inspected the implementation. "
            "It updated the logic and ran the tests. The final behavior was successful. "
            "The result handled invalid input. The work completed without blockers."
        )
        penalties = compute_quality_penalties(summary, trajectory, gold)
        assert penalties["missing_concrete_evidence"]["flag"] is True

    def test_grpo_reward_components_are_explainable(self):
        trajectory = "The agent fixed metrics.py ratio() and ran python3 test_metrics.py."
        gold = "The agent fixed metrics.py ratio() and verified python3 test_metrics.py."
        summary = "The agent fixed metrics.py ratio() and verified python3 test_metrics.py."
        components = compute_grpo_reward_components(summary, trajectory, gold, quality_penalty_weight=0.25)
        assert {"dense_proxy", "reference", "structure", "base_reward"} <= set(components)
        assert "quality_penalties" in components
        assert "quality_penalty_score" in components
        assert "final_reward" in components
        assert "final_reward_delta" in components


class TestDatasetAlignment:
    def test_grpo_sample_keeps_reward_columns(self):
        record = {
            "session_id": "s1",
            "trajectory": "Agent read python_coding and edited rewards.py",
            "gold_summary": "The agent used python_coding and fixed rewards.py.",
        }
        sample = gold_record_to_grpo_sample(record)
        assert sample["session_id"] == "s1"
        assert sample["trajectory"] == record["trajectory"]
        assert sample["gold_summary"] == record["gold_summary"]
        assert sample["prompt"][0]["role"] == "system"
        assert sample["prompt"][1]["role"] == "user"
        assert "=== TRAJECTORY ===" in sample["prompt"][1]["content"]

    def test_sft_sample_is_prompt_completion(self):
        record = {
            "session_id": "s1",
            "trajectory": "Agent searched files and edited train.py",
            "gold_summary": "The agent searched files and edited train.py.",
        }
        sample = gold_record_to_sft_sample(record)
        assert sample["prompt"][0]["role"] == "system"
        assert sample["completion"] == [
            {"role": "assistant", "content": record["gold_summary"]},
        ]

    def test_reward_fn_repeats_dataset_columns_for_generations(self):
        reward_fn = build_reward_fn(config=GRPOTrainingConfig())
        prompts = [
            build_trajectory_summary_messages("alpha trajectory with python_coding"),
            build_trajectory_summary_messages("beta trajectory with dataset_builder"),
        ]
        completions = [
            [{"role": "assistant", "content": "alpha python_coding summary"}],
            [{"role": "assistant", "content": "alpha python_coding summary"}],
            [{"role": "assistant", "content": "beta dataset_builder summary"}],
            [{"role": "assistant", "content": "beta dataset_builder summary"}],
        ]
        rewards = reward_fn(
            prompts=prompts,
            completions=completions,
            trajectory=[
                "alpha trajectory with python_coding",
                "beta trajectory with dataset_builder",
            ],
            gold_summary=[
                "alpha python_coding summary",
                "beta dataset_builder summary",
            ],
        )
        assert len(rewards) == 4
        assert rewards[0] > 0.3
        assert rewards[1] > 0.3
        assert rewards[2] > 0.3
        assert rewards[3] > 0.3


class TestTrainingGoldSafetyGate:
    def _current_record(self):
        return {
            "session_id": "current",
            "trajectory": "Task: summarize the current trajectory",
            "gold_summary": "The goal was to test current gold validation.",
            "prompt_format": TRAJECTORY_SUMMARY_PROMPT_FORMAT,
            "teacher_model": "Qwen/Qwen2.5-72B-Instruct",
            "summarizer_prompt_version": SUMMARIZER_PROMPT_VERSION,
            "collected_at": "2026-05-24T00:00:00Z",
        }

    def _current_record_with(self, session_id, summary):
        record = self._current_record()
        record["session_id"] = session_id
        record["gold_summary"] = summary
        return record

    def test_current_gold_records_pass_training_gate(self):
        report = validate_gold_records_for_training(
            [self._current_record()],
            gold_data_path="current.jsonl",
        )

        assert report["valid_training_records"] == 1
        assert report["issue_records"] == 0

    def test_legacy_gold_records_fail_training_gate_by_default(self):
        try:
            validate_gold_records_for_training(
                [
                    {
                        "session_id": "legacy",
                        "trajectory": "Task: old prompt",
                        "gold_summary": "Old summary without provenance.",
                    }
                ],
                gold_data_path="legacy.jsonl",
            )
        except TrainingGoldValidationError as e:
            message = str(e)
        else:
            raise AssertionError("legacy gold should fail the training safety gate")

        assert "missing_prompt_format" in message
        assert SUMMARIZER_PROMPT_VERSION in message

    def test_legacy_gold_can_only_pass_with_explicit_override(self):
        report = validate_gold_records_for_training(
            [
                {
                    "session_id": "legacy",
                    "trajectory": "Task: old prompt",
                    "gold_summary": "Old summary without provenance.",
                }
            ],
            gold_data_path="legacy.jsonl",
            allow_legacy_gold=True,
        )

        assert report["valid_training_records"] == 0
        assert report["issue_records"] == 1
        assert report["issue_counts"]["missing_prompt_format"] == 1

    def test_preview_training_dataset_checks_sft_and_grpo_shapes(self):
        report = preview_training_dataset(
            [self._current_record()],
            gold_data_path="current.jsonl",
            limit=1,
        )

        assert report["safety_gate"]["valid_training_records"] == 1
        assert report["prompt_alignment_ok"] is True
        assert report["completion_alignment_ok"] is True
        assert report["reward_columns_ok"] is True
        assert "prompt" in report["sft_columns"]
        assert "completion" in report["sft_columns"]
        assert "trajectory" in report["grpo_columns"]
        assert "gold_summary" in report["grpo_columns"]
        assert report["examples"][0]["sft_prompt_roles"] == ["system", "user"]
        assert report["examples"][0]["grpo_prompt_roles"] == ["system", "user"]

    def test_plan_training_splits_is_read_only_and_excludes_hard_quality_issues(self):
        def summary_with_sentences(n):
            return " ".join(f"Sentence {i} covers the session." for i in range(1, n + 1))

        records = [
            self._current_record_with("good-1", summary_with_sentences(8)),
            self._current_record_with("good-2", summary_with_sentences(9)),
            self._current_record_with("review-short", summary_with_sentences(7)),
            self._current_record_with("too-long", summary_with_sentences(16)),
        ]
        report = plan_training_splits(
            records,
            gold_data_path="current.jsonl",
            eval_ratio=0.25,
            seed="test-seed",
            examples=10,
        )

        assert report["writes_files"] is False
        assert report["eligible_records"] == 3
        assert report["excluded_records"] == 1
        assert report["manual_review_records"] == 1
        assert report["hard_issue_counts"]["too_long"] == 1
        assert report["review_issue_counts"]["short_but_usable_review"] == 1
        assert report["train_records"] + report["eval_records"] == 3

    def test_training_quality_gate_rejects_hard_issues_by_default(self):
        def summary_with_sentences(n):
            return " ".join(f"Sentence {i} covers the session." for i in range(1, n + 1))

        try:
            validate_gold_quality_for_training(
                [self._current_record_with("too-long", summary_with_sentences(16))],
                gold_data_path="current.jsonl",
            )
        except TrainingGoldValidationError as e:
            message = str(e)
        else:
            raise AssertionError("hard quality issues should fail the training quality gate")

        assert "too_long" in message
        assert "--allow-quality-issues" in message

    def test_training_quality_gate_allows_explicit_ablation_override(self):
        def summary_with_sentences(n):
            return " ".join(f"Sentence {i} covers the session." for i in range(1, n + 1))

        report = validate_gold_quality_for_training(
            [self._current_record_with("too-long", summary_with_sentences(16))],
            gold_data_path="current.jsonl",
            allow_quality_issues=True,
        )

        assert report["allow_quality_issues"] is True
        assert report["hard_issue_counts"]["too_long"] == 1
        assert report["eligible_records"] == 0

    def test_eval_summaries_gold_self_baseline_is_read_only(self):
        summary = (
            "The goal was to test summary evaluation. "
            "The trajectory involved checking the offline evaluator. "
            "The relevant training data stayed read-only. "
            "A key turning point was using gold as the prediction baseline. "
            "The tool pattern was limited to deterministic scoring. "
            "The outcome was an eval smoke path. "
            "The final result should still be checked after SFT. "
            "The evaluation remains aligned with the current prompt."
        )
        report = evaluate_summary_predictions(
            [self._current_record_with("current", summary)],
            gold_data_path="current.jsonl",
            use_gold_as_predictions=True,
        )

        assert report["writes_files"] is False
        assert report["evaluated_records"] == 1
        assert report["missing_prediction_count"] == 0
        assert report["average_scores"]["reference"] == 1.0
        assert report["usable_prediction_count"] == 1

    def test_sft_readiness_distinguishes_smoke_from_cold_start(self):
        def summary_with_sentences(n):
            return " ".join(f"Sentence {i} covers the session." for i in range(1, n + 1))

        records = [
            self._current_record_with(f"session-{idx}", summary_with_sentences(8))
            for idx in range(15)
        ]
        report = assess_sft_readiness(
            records,
            gold_data_path="current.jsonl",
            min_smoke_records=15,
            min_cold_start_records=50,
            min_meaningful_records=200,
        )

        assert report["sft_smoke_ready"] is True
        assert report["sft_cold_start_ready"] is False
        assert report["recommendation"] == "sft_smoke_only_collect_more_before_formal_sft"


class TestGRPOSummarizerInference:
    class FakeLLM:
        def __init__(self, response):
            self.response = response
            self.calls = 0

        async def chat(self, messages, max_tokens=None, temperature=None):
            self.calls += 1
            assert messages[0]["role"] == "system"
            assert "=== TRAJECTORY ===" in messages[1]["content"]
            return self.response

    strong_summary = (
        "The goal was to validate small-model summarizer fallback behavior. "
        "The trajectory began with a short session that needed summarization. "
        "The small model produced an unusable response. "
        "That output was not suitable evidence for skill evolution. "
        "The quality gate identified the weak summary before deployment use. "
        "The strong model fallback then generated a fuller plain-text summary. "
        "The outcome was safer inference behavior for downstream evolution. "
        "The remaining validation is to compare quality on held-out sessions."
    )

    normal_summary = (
        "The task asked the agent to summarize a short session before skill evolution. "
        "The trajectory showed a single user request and a concise assistant response. "
        "The model captured the goal without replaying raw trace markers. "
        "It described the important behavior in plain prose. "
        "The summary avoided markdown, bullets, and tool-log syntax. "
        "The output contained enough detail to pass the online quality gate. "
        "No fallback model was needed for this normal response. "
        "The deployment path can use this summary directly."
    )

    def _run_with_small_response(self, small_response):
        async def run():
            session = {
                "session_id": "fallback-session",
                "turns": [
                    {
                        "prompt_text": "validate fallback",
                        "response_text": "small model summary was checked",
                    }
                ],
            }
            small_llm = self.FakeLLM(small_response)
            strong_llm = self.FakeLLM(self.strong_summary)
            summaries = await summarize_sessions_with_grpo(
                small_llm,
                [session],
                grpo_config=SimpleNamespace(
                    mode="inference",
                    model="small-summarizer",
                    base_url="http://127.0.0.1:8000/v1",
                ),
                strong_llm=strong_llm,
            )
            return summaries, small_llm.calls, strong_llm.calls

        return asyncio.run(run())

    def _assert_falls_back(self, small_response):
        summaries, small_calls, strong_calls = self._run_with_small_response(small_response)
        assert summaries == [self.strong_summary]
        assert small_calls == 1
        assert strong_calls == 1

    def test_empty_output_falls_back_to_strong_model(self):
        self._assert_falls_back("")

    def test_too_short_output_falls_back_to_strong_model(self):
        self._assert_falls_back("This summary is too short.")

    def test_too_long_output_falls_back_to_strong_model(self):
        self._assert_falls_back(
            " ".join(f"Sentence {idx} describes the session." for idx in range(1, 18))
        )

    def test_markdown_format_issue_falls_back_to_strong_model(self):
        self._assert_falls_back(
            "- The first sentence covers the user goal.\n"
            "- The second sentence covers the attempted action.\n"
            "- The third sentence covers the tool usage.\n"
            "- The fourth sentence covers the observed result.\n"
            "- The fifth sentence covers the recovery.\n"
            "- The sixth sentence covers the outcome."
        )

    def test_short_raw_trace_echo_falls_back_to_strong_model(self):
        self._assert_falls_back("=== TRAJECTORY === tool_calls tool_results")

    def test_tool_calls_json_trace_falls_back_to_strong_model(self):
        self._assert_falls_back(
            '{"tool_calls": [{"function": {"name": "write_file", '
            '"arguments": "{\\"path\\": \\"x.py\\", \\"content\\": \\"...\\\"}"}}], '
            '"tool_results": [{"stdout": "ok", "stderr": ""}]}'
        )

    def test_long_raw_trace_echo_falls_back_to_strong_model(self):
        self._assert_falls_back(
            "=== TRAJECTORY === The first step read a file and described the task. "
            "The second step used tool_calls to inspect the module. "
            "The third step received tool_results with command output. "
            "The fourth step edited the implementation. "
            "The fifth step ran verification and saw passing output. "
            "The sixth step explained the final result. "
            "The seventh step included enough prose to pass a length-only gate. "
            "The eighth step should still be rejected because raw trace markers leaked."
        )

    def test_soft_write_file_and_read_file_mentions_do_not_fall_back(self):
        summary = (
            "The task asked the agent to fix a short file processing bug. "
            "The summary can mention that write_file updated the implementation in plain prose. "
            "It can also mention that read_file helped inspect the existing behavior. "
            "The important point is the causal path from inspection to a targeted fix. "
            "The agent verified the updated behavior with the relevant tests. "
            "No copied payloads or command logs are included here. "
            "The output stays concise and avoids markdown formatting. "
            "The result is a normal deployment-safe summary."
        )
        summaries, small_calls, strong_calls = self._run_with_small_response(summary)
        assert summaries == [summary]
        assert small_calls == 1
        assert strong_calls == 0

    def test_soft_exec_command_and_apply_patch_mentions_do_not_fall_back(self):
        summary = (
            "The task asked the agent to repair a parser and confirm the fix. "
            "The summary can mention exec_command as the way verification was run. "
            "It can mention apply_patch as the editing mechanism at a high level. "
            "The model explains that the initial behavior failed on edge cases. "
            "It then describes how the implementation changed to cover those cases. "
            "It reports that the final verification passed without replaying logs. "
            "The prose avoids raw message roles, tool payloads, and markdown. "
            "This should be accepted by the inference quality gate."
        )
        summaries, small_calls, strong_calls = self._run_with_small_response(summary)
        assert summaries == [summary]
        assert small_calls == 1
        assert strong_calls == 0

    def test_soft_tool_names_with_repeated_trace_structure_fall_back(self):
        self._assert_falls_back(
            "The agent used write_file during the repair. "
            "The tool was called with arguments containing a path and content field. "
            "The stdout block showed the command output for the first verification. "
            "The stderr block showed the failing assertion details. "
            "The arguments were then adjusted and apply_patch was invoked again. "
            "The stdout block was copied into the summary after the second run. "
            "The result describes the fix but still resembles a tool trace dump. "
            "The summary is long enough that a length-only gate would not catch it."
        )

    def test_incomplete_ending_falls_back_to_strong_model(self):
        self._assert_falls_back(
            "The task asked the agent to repair a focused parser bug. "
            "The session showed the failing behavior before the implementation changed. "
            "The agent inspected the file and identified the missing edge case. "
            "The implementation was updated with a targeted conditional branch. "
            "The verification command passed after the change. "
            "The final summary begins a dangling connector and"
        )

    def test_open_backtick_ending_falls_back_to_strong_model(self):
        self._assert_falls_back(
            "The task asked the agent to repair a focused parser bug. "
            "The session showed the failing behavior before the implementation changed. "
            "The agent inspected the file and identified the missing edge case. "
            "The implementation was updated with a targeted conditional branch. "
            "The verification command passed after the change. "
            "The final note starts an unfinished `terminal reference."
        )

    def test_repeated_sentence_falls_back_to_strong_model(self):
        repeated = "The agent verified the updated behavior with the relevant tests. "
        self._assert_falls_back(
            "The task asked the agent to repair a focused parser bug. "
            "The session showed the failing behavior before the implementation changed. "
            "The implementation was updated with a targeted conditional branch. "
            + repeated
            + repeated
            + "The final summary otherwise has enough complete prose to pass length checks."
        )

    def test_repeated_prefix_falls_back_to_strong_model(self):
        self._assert_falls_back(
            "The repeated repair phrase explains the parser behavior for failing input and then notes inspection. "
            "The repeated repair phrase explains the parser behavior for passing input and then notes editing. "
            "The repeated repair phrase explains the parser behavior for final verification and then notes success. "
            "The agent still described the user goal and the attempted fix. "
            "The verification command passed after the targeted change. "
            "The summary otherwise avoids markdown and raw trace syntax."
        )

    def test_normal_summary_does_not_fall_back(self):
        summaries, small_calls, strong_calls = self._run_with_small_response(self.normal_summary)
        assert summaries == [self.normal_summary]
        assert small_calls == 1
        assert strong_calls == 0


class TestSessionJudgeReward:
    def test_judge_score_available(self):
        session = {"_judge_scores": {"overall_score": 0.85, "task_completion": 0.9}}
        assert compute_session_judge_reward(session) == 0.85

    def test_judge_score_unavailable_neutral(self):
        session = {"session_id": "abc"}
        assert compute_session_judge_reward(session) == 0.5

    def test_judge_score_missing_key(self):
        session = {"_judge_scores": {"other": 0.5}}
        assert compute_session_judge_reward(session) == 0.5

    def test_clamped_to_range(self):
        session = {"_judge_scores": {"overall_score": 1.5}}
        assert compute_session_judge_reward(session) == 1.0
        session = {"_judge_scores": {"overall_score": -0.2}}
        assert compute_session_judge_reward(session) == 0.0


class TestSkillVerifierReward:
    def test_accepted(self):
        assert compute_skill_verifier_reward({"enabled": True, "accepted": True}) == 1.0

    def test_rejected(self):
        assert compute_skill_verifier_reward({"enabled": True, "accepted": False}) == -0.5

    def test_disabled(self):
        assert compute_skill_verifier_reward({"enabled": False, "accepted": False}) == 0.0

    def test_none(self):
        assert compute_skill_verifier_reward(None) == 0.0

    def test_empty_dict(self):
        assert compute_skill_verifier_reward({}) == 0.0


class TestCombinedReward:
    def test_default_weights(self):
        summary = "The agent read python_coding and wrote a file"
        trajectory = "Step 1 | read_skills=['python_coding'] → Agent wrote code"
        session = {"_judge_scores": {"overall_score": 0.8}}
        verification = {"enabled": True, "accepted": True}

        score = compute_combined_reward(summary, trajectory, session, verification)
        assert 0.0 <= score <= 1.0

    def test_custom_weights(self):
        summary = "Some summary"
        trajectory = "Some trajectory with content"
        session = {"_judge_scores": {"overall_score": 0.5}}
        weights = {"dense_proxy": 1.0, "session_judge": 0.0, "skill_verifier": 0.0}
        score = compute_combined_reward(summary, trajectory, session, weights=weights)
        # Should equal just the dense proxy
        assert score == compute_dense_proxy_reward(summary, trajectory)

    def test_no_judge_no_verifier(self):
        summary = "Agent completed the task"
        trajectory = "Step 1 | Agent used tools"
        session = {}
        score = compute_combined_reward(summary, trajectory, session)
        # Dense proxy + neutral judge (0.5) + no verifier (0.0)
        assert 0.0 <= score <= 1.0
