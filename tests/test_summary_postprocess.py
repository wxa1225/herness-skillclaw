from __future__ import annotations

import asyncio
from types import SimpleNamespace

from evolve_server.pipeline.grpo_summarizer import _is_small_summary_usable, summarize_sessions_with_grpo
from evolve_server.pipeline.summary_postprocess import postprocess_summary


def test_pornost_junk_marker_cut():
    summary, metadata = postprocess_summary(
        "The agent updated `gap_config_05.py` for default groups. "
        "The test `test_gap_config_05.py` covered missing values. "
        "The command `python3 test_gap_config_05.py` passed. "
        "The final behavior returned `default_group` as expected. "
        "pornostep The agent updated `gap_config_05.py` for default groups."
    )

    assert "pornost" not in summary
    assert summary.endswith("as expected.")
    assert metadata["changed"] is True
    assert "cut_junk_marker" in metadata["actions"]
    assert metadata["original_chars"] > metadata["final_chars"]


def test_repeated_full_sentence_cut():
    repeated = "The agent verified the parser fix with `python3 test_parser.py`."
    summary, metadata = postprocess_summary(
        "The agent changed `parser.py` to handle empty input. "
        "The test `test_parser.py` covered the regression. "
        f"{repeated} "
        f"{repeated} "
        "The duplicated tail should not be retained."
    )

    assert summary.count(repeated) == 1
    assert "The duplicated tail" not in summary
    assert "cut_repeated_sentence" in metadata["actions"]


def test_repeated_prefix_cut():
    first = "The repeated repair phrase explains the parser behavior for empty input and records the test."
    second = "The repeated repair phrase explains the parser behavior for invalid input and repeats the template."
    summary, metadata = postprocess_summary(
        f"{first} {second} The final duplicated tail should be removed."
    )

    assert summary == first
    assert "cut_repeated_prefix" in metadata["actions"]


def test_open_backtick_trim():
    summary, metadata = postprocess_summary(
        "The agent updated `parser.py` to normalize tokens. "
        "The test `test_parser.py` checked whitespace. "
        "The command `python3 test_parser.py` passed. "
        "The final behavior matched the requested parser contract. "
        "The trailing sentence starts an unfinished `command reference."
    )

    assert summary.endswith("contract.")
    assert summary.count("`") % 2 == 0
    assert "trim_open_backtick" in metadata["actions"]


def test_connector_ending_trim():
    summary, metadata = postprocess_summary(
        "The agent updated `parser.py` to normalize tokens. "
        "The test `test_parser.py` checked whitespace. "
        "The command `python3 test_parser.py` passed. "
        "The final behavior matched the requested parser contract and"
    )

    assert summary.endswith("passed.")
    assert "trim_connector_ending" in metadata["actions"]


def test_normal_summary_unchanged():
    original = (
        "The agent updated `parser.py` to normalize tokens. "
        "The test `test_parser.py` checked whitespace and empty input. "
        "The command `python3 test_parser.py` passed. "
        "The final behavior matched the requested parser contract."
    )
    summary, metadata = postprocess_summary(original)

    assert summary == original
    assert metadata["changed"] is False
    assert metadata["actions"] == []


def test_postprocessed_bad_summary_still_fails_gate():
    summary, metadata = postprocess_summary(
        "- The agent updated `parser.py` to normalize tokens. "
        "- The test `test_parser.py` checked whitespace. "
        "- The command `python3 test_parser.py` passed. "
        "- The final behavior matched the requested parser contract. "
        "pornost duplicated junk tail."
    )

    assert metadata["changed"] is True
    assert _is_small_summary_usable(summary) is False


class _FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.calls = 0

    async def chat(self, messages, max_tokens=None, temperature=None):
        self.calls += 1
        return self.response


def test_inference_postprocess_is_default_off():
    async def run():
        session = {"session_id": "postprocess-default", "turns": [{"prompt_text": "x", "response_text": "y"}]}
        small = _FakeLLM(
            "The repeated repair phrase explains parser behavior with enough concrete context. "
            "The repeated repair phrase explains parser behavior with enough concrete context. "
            "The command `python3 test_parser.py` passed. "
            "The final behavior matched the requested parser contract."
        )
        strong = _FakeLLM(
            "The strong fallback summarized the parser task. "
            "It described the file and test evidence. "
            "It reported that verification passed. "
            "It avoided the repeated generated tail."
        )
        summaries = await summarize_sessions_with_grpo(
            small,
            [session],
            grpo_config=SimpleNamespace(mode="inference", model="small", base_url="http://localhost"),
            strong_llm=strong,
        )
        return summaries, small.calls, strong.calls, session

    summaries, small_calls, strong_calls, session = asyncio.run(run())
    assert summaries[0].startswith("The strong fallback")
    assert small_calls == 1
    assert strong_calls == 1
    assert "_summary_postprocess" not in session


def test_inference_postprocess_opt_in_runs_before_quality_gate():
    clean_prefix = (
        "The agent updated `parser.py` to normalize tokens. "
        "The test `test_parser.py` checked whitespace and empty input. "
        "The command `python3 test_parser.py` passed. "
        "The implementation kept the parsing scope limited to the requested function. "
        "The verification evidence showed the regression was covered. "
        "The final behavior matched the requested parser contract."
    )

    async def run():
        session = {"session_id": "postprocess-enabled", "turns": [{"prompt_text": "x", "response_text": "y"}]}
        small = _FakeLLM(f"{clean_prefix} pornostep {clean_prefix}")
        strong = _FakeLLM("Strong fallback should not be needed.")
        summaries = await summarize_sessions_with_grpo(
            small,
            [session],
            grpo_config=SimpleNamespace(
                mode="inference",
                model="small",
                base_url="http://localhost",
                summarize_postprocess_enabled=True,
            ),
            strong_llm=strong,
        )
        return summaries, small.calls, strong.calls, session

    summaries, small_calls, strong_calls, session = asyncio.run(run())
    assert summaries == [clean_prefix]
    assert small_calls == 1
    assert strong_calls == 0
    assert session["_summary_postprocess"]["changed"] is True
    assert "cut_junk_marker" in session["_summary_postprocess"]["actions"]
