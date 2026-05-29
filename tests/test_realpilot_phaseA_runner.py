from __future__ import annotations

import importlib.util
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path


def _load_runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_realpilot_phaseA.py"
    spec = importlib.util.spec_from_file_location("run_realpilot_phaseA", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _complete_report() -> str:
    return "\n".join(
        [
            "outcome=success",
            "files_changed=intervals.py,test_intervals.py",
            "verification_commands=python3 test_intervals.py",
            "verification_stdout_stderr=exit status 0",
            "blockers=none",
        ]
    )


class RealpilotPhaseARunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = _load_runner()

    def test_final_report_parser_accepts_stop_token(self):
        self.assertTrue(self.runner.has_final_report_schema(_complete_report() + "<|im_end|>"))

    def test_missing_final_report_is_manual_review_without_enforcement(self):
        status = self.runner.classify_final_report_status(
            initial_final_text="All tests have passed successfully.",
            enforced_final_text=_complete_report(),
            enforcement_attempted=True,
        )

        self.assertEqual(status, self.runner.FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING)

    def test_final_report_enforcement_requires_real_hermes_session_id(self):
        self.assertFalse(self.runner.final_report_enforcement_enabled({"session_id": "proxy-session"}))
        self.assertTrue(
            self.runner.final_report_enforcement_enabled(
                {"metadata": {"hermes_cli_session_id": "hermes-session"}}
            )
        )

    def test_tool_evidence_detection_requires_tool_payloads(self):
        self.assertTrue(
            self.runner.session_has_tool_evidence({"turns": [{"tool_calls": [{"name": "terminal"}]}]})
        )
        self.assertTrue(
            self.runner.session_has_tool_evidence({"turns": [{"tool_results": [{"stdout": "ok"}]}]})
        )
        self.assertFalse(
            self.runner.session_has_tool_evidence({"turns": [{"response_text": _complete_report()}]})
        )

    def test_config_show_parser_accepts_display_group_alias(self):
        self.assertEqual(self.runner.parse_config_show_group("sharing.group:   group-a\n"), "group-a")
        self.assertEqual(self.runner.parse_config_show_group("sharing.group_id: group-b\n"), "group-b")

    def test_provider_error_type_detection(self):
        self.assertEqual(self.runner.detect_provider_error_type("HTTP 403: Forbidden"), "http_403")
        self.assertEqual(self.runner.detect_provider_error_type("HTTP 429: rate limit"), "http_429")
        self.assertEqual(self.runner.detect_provider_error_type("HTTP 502: upstream"), "http_5xx")
        self.assertEqual(self.runner.detect_provider_error_type("API call failed after retries"), "provider_error")
        self.assertEqual(self.runner.detect_provider_error_type("ordinary test failure"), "")

    def test_hermes_provider_error_raises_typed_error(self):
        original_run = self.runner.run

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="API call failed after 3 retries: HTTP 403: Forbidden",
                stderr="",
            )

        self.runner.run = fake_run
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(self.runner.HermesProviderError) as ctx:
                    self.runner.run_hermes_prompt(
                        {"task_id": "phaseA_x"},
                        {"hermes_logs": Path(tmpdir)},
                        prompt="prompt",
                        suffix="initial",
                    )
        finally:
            self.runner.run = original_run

        self.assertEqual(ctx.exception.provider_error_type, "http_403")

    def test_hermes_provider_error_raises_even_with_zero_exit(self):
        original_run = self.runner.run

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="API call failed after 3 retries: HTTP 502: upstream",
                stderr="",
            )

        self.runner.run = fake_run
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(self.runner.HermesProviderError) as ctx:
                    self.runner.run_hermes_prompt(
                        {"task_id": "phaseA_x"},
                        {"hermes_logs": Path(tmpdir)},
                        prompt="prompt",
                        suffix="initial",
                    )
        finally:
            self.runner.run = original_run

        self.assertEqual(ctx.exception.provider_error_type, "http_5xx")

    def test_timeout_without_session_is_not_exported_to_raw(self):
        record = self.runner.task_timeout_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            session_json=None,
            error="timeout",
        )

        self.assertEqual(
            record["task_collection_status"],
            self.runner.TASK_STATUS_FAILED_TIMEOUT_NO_SESSION,
        )
        self.assertEqual(
            record["final_report_status"],
            self.runner.FINAL_REPORT_STATUS_MISSING_DUE_TO_TIMEOUT,
        )
        self.assertFalse(self.runner.include_item_in_raw(record))

    def test_timeout_with_session_is_exported_for_manual_review(self):
        record = self.runner.task_timeout_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            session_json=Path("/tmp/session.json"),
            error="timeout",
        )

        self.assertEqual(
            record["task_collection_status"],
            self.runner.TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION,
        )
        self.assertTrue(self.runner.include_item_in_raw(record))

    def test_timeout_stats_count_no_session_and_partial_session(self):
        task = {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"}
        records = [
            self.runner.task_timeout_record(
                task,
                session_json=None,
                error="timeout",
                cleanup=self.runner.cleanup_fields(
                    hermes_process_cleanup_attempted=True,
                    hermes_process_cleanup_success=True,
                    proxy_stop_verified=True,
                ),
            ),
            self.runner.task_timeout_record(task, session_json=Path("/tmp/session.json"), error="timeout"),
        ]

        stats = self.runner.task_record_stats(records)

        self.assertEqual(stats["timeout_count"], 2)
        self.assertEqual(stats["failed_timeout_no_session_count"], 1)
        self.assertEqual(stats["partial_timeout_session_count"], 1)
        self.assertEqual(stats["hermes_process_cleanup_attempted_count"], 1)
        self.assertEqual(stats["hermes_process_cleanup_success_count"], 1)
        self.assertEqual(stats["proxy_stop_verified_count"], 1)

    def test_provider_error_without_session_is_not_exported_to_raw(self):
        record = self.runner.task_provider_error_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            session_json=None,
            error="HTTP 403: Forbidden",
            provider_error_type="http_403",
        )

        self.assertEqual(
            record["task_collection_status"],
            self.runner.TASK_STATUS_FAILED_PROVIDER_ERROR_NO_SESSION,
        )
        self.assertEqual(
            record["final_report_status"],
            self.runner.FINAL_REPORT_STATUS_MISSING_DUE_TO_PROVIDER_ERROR,
        )
        self.assertEqual(record["provider_error_type"], "http_403")
        self.assertFalse(self.runner.include_item_in_raw(record))

    def test_provider_error_with_session_is_exported_for_manual_review(self):
        record = self.runner.task_provider_error_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            session_json=Path("/tmp/session.json"),
            error="HTTP 502: upstream",
            provider_error_type="http_5xx",
        )

        self.assertEqual(
            record["task_collection_status"],
            self.runner.TASK_STATUS_MANUAL_REVIEW_PROVIDER_ERROR_PARTIAL_SESSION,
        )
        self.assertTrue(self.runner.include_item_in_raw(record))

    def test_provider_error_stats_and_ratio_gate(self):
        task = {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"}
        records = [
            self.runner.task_provider_error_record(
                task,
                session_json=None,
                error="HTTP 403: Forbidden",
                provider_error_type="http_403",
            ),
            self.runner.task_provider_error_record(
                task,
                session_json=Path("/tmp/session.json"),
                error="HTTP 502: upstream",
                provider_error_type="http_5xx",
            ),
        ]

        stats = self.runner.task_record_stats(records)

        self.assertEqual(stats["provider_error_count"], 2)
        self.assertEqual(stats["failed_provider_error_no_session_count"], 1)
        self.assertEqual(stats["partial_provider_error_session_count"], 1)
        self.assertEqual(stats["provider_error_type_counts"], {"http_403": 1, "http_5xx": 1})
        self.assertFalse(
            self.runner.provider_error_ratio_exceeded(records, max_ratio=0.25, min_tasks=8)
        )
        self.assertTrue(
            self.runner.provider_error_ratio_exceeded(records * 4, max_ratio=0.25, min_tasks=8)
        )

    def test_missing_session_after_success_is_not_exported_to_raw(self):
        record = self.runner.task_missing_session_json_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            proxy_log_session_ids=["tui-skillclaw-model-abc123"],
        )

        self.assertEqual(
            record["task_collection_status"],
            self.runner.TASK_STATUS_FAILED_MISSING_SESSION_JSON_AFTER_SUCCESS,
        )
        self.assertEqual(
            record["final_report_status"],
            self.runner.FINAL_REPORT_STATUS_MISSING_SESSION_JSON,
        )
        self.assertEqual(record["proxy_log_session_id"], "tui-skillclaw-model-abc123")
        self.assertFalse(self.runner.include_item_in_raw(record))
        self.assertTrue(record["not_for_training"])

    def test_missing_session_stats_and_ratio_gate(self):
        record = self.runner.task_missing_session_json_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            proxy_log_session_ids=["s1", "s2"],
        )

        stats = self.runner.task_record_stats([record])

        self.assertEqual(stats["missing_session_json_count"], 1)
        self.assertEqual(stats["failed_missing_session_json_after_success_count"], 1)
        self.assertEqual(stats["proxy_log_session_ids_without_file"], ["s1", "s2"])
        self.assertFalse(
            self.runner.missing_session_json_ratio_exceeded([record], max_ratio=0.25, min_tasks=8)
        )
        self.assertTrue(
            self.runner.missing_session_json_ratio_exceeded([record] * 8, max_ratio=0.25, min_tasks=8)
        )

    def test_extract_proxy_log_session_ids_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            proxy_log = Path(tmpdir) / "proxy.log"
            proxy_log.write_text(
                "session=tui-skillclaw-model-abc turn=1\n"
                "MAIN session=tui-skillclaw-model-abc turn=2\n"
                "session=tui-skillclaw-model-def turn=1\n",
                encoding="utf-8",
            )

            self.assertEqual(
                self.runner.extract_proxy_log_session_ids(proxy_log),
                ["tui-skillclaw-model-abc", "tui-skillclaw-model-def"],
            )

    def test_inter_task_sleep_prefers_provider_error_backoff(self):
        provider_record = {"provider_error_type": "http_429"}

        self.assertEqual(
            self.runner.inter_task_sleep_seconds(
                None,
                task_sleep_seconds=20,
                provider_error_sleep_seconds=45,
            ),
            (0.0, ""),
        )
        self.assertEqual(
            self.runner.inter_task_sleep_seconds(
                {"task_collection_status": self.runner.TASK_STATUS_CANDIDATE_ELIGIBLE},
                task_sleep_seconds=20,
                provider_error_sleep_seconds=45,
            ),
            (20.0, "task_spacing"),
        )
        self.assertEqual(
            self.runner.inter_task_sleep_seconds(
                provider_record,
                task_sleep_seconds=20,
                provider_error_sleep_seconds=45,
            ),
            (45.0, "provider_error_backoff"),
        )

    def test_ps_parser_and_descendants(self):
        processes = self.runner.parse_ps_ef(
            "\n".join(
                [
                    "UID PID PPID C STIME TTY TIME CMD",
                    "root 10 1 0 00:00 ? 00:00:00 /opt/hermes/.venv/bin/hermes -z task",
                    "root 11 10 0 00:00 ? 00:00:00 child process",
                    "root 12 11 0 00:00 ? 00:00:00 grandchild process",
                ]
            )
        )

        self.assertEqual(processes[0]["pid"], 10)
        self.assertEqual(self.runner.descendant_pids(processes, {10}), [10, 11, 12])

    def test_hermes_task_process_matching_requires_task_markers(self):
        task = {
            "run_id": "run1",
            "task_id": "phaseA_001",
            "sharing_group_id": "group1",
            "workdir": "/tmp/work1",
        }
        processes = [
            {
                "pid": 10,
                "ppid": 1,
                "cmd": "/opt/hermes/.venv/bin/hermes -z run1 phaseA_001 group1 /tmp/work1",
            },
            {
                "pid": 11,
                "ppid": 1,
                "cmd": "/opt/hermes/.venv/bin/hermes gateway run",
            },
        ]

        matched = self.runner.match_hermes_task_processes(processes, task)

        self.assertEqual([proc["pid"] for proc in matched], [10])

    def test_timeout_cleanup_kills_matching_hermes_process_tree(self):
        original_list = self.runner.list_gateway_processes
        original_kill = self.runner.kill_gateway_processes
        original_wait = self.runner.wait_for_no_gateway_hermes_processes
        killed = []
        task = {
            "run_id": "run1",
            "task_id": "phaseA_001",
            "sharing_group_id": "group1",
            "workdir": "/tmp/work1",
        }

        def fake_list_gateway_processes():
            return [
                {
                    "pid": 10,
                    "ppid": 1,
                    "cmd": "/opt/hermes/.venv/bin/hermes -z run1 phaseA_001 group1 /tmp/work1",
                },
                {"pid": 11, "ppid": 10, "cmd": "child process"},
            ]

        def fake_kill_gateway_processes(pids, sig):
            killed.append((pids, sig))

        def fake_wait(task_arg, *, timeout_s):
            return 0

        self.runner.list_gateway_processes = fake_list_gateway_processes
        self.runner.kill_gateway_processes = fake_kill_gateway_processes
        self.runner.wait_for_no_gateway_hermes_processes = fake_wait
        try:
            cleanup = self.runner.cleanup_timed_out_hermes_processes(task)
        finally:
            self.runner.list_gateway_processes = original_list
            self.runner.kill_gateway_processes = original_kill
            self.runner.wait_for_no_gateway_hermes_processes = original_wait

        self.assertTrue(cleanup["hermes_process_cleanup_attempted"])
        self.assertTrue(cleanup["hermes_process_cleanup_success"])
        self.assertEqual(cleanup["leftover_hermes_process_count"], 0)
        self.assertEqual(killed, [([10, 11], signal.SIGTERM)])

    def test_stop_proxy_kills_residual_listener_when_health_stays_up(self):
        original_run = self.runner.run
        original_healthz_ok = self.runner.healthz_ok
        original_listener_pids = self.runner.listener_pids_for_port
        original_list_local_processes = self.runner.list_local_processes
        original_kill_local_process_tree = self.runner.kill_local_process_tree
        killed = []
        proxy_alive = {"value": True}

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        def fake_healthz_ok(*, timeout=0.5):
            return proxy_alive["value"]

        def fake_listener_pids_for_port(port):
            return [20]

        def fake_list_local_processes():
            return [
                {"pid": 20, "ppid": 1, "cmd": ".venv/bin/python -m skillclaw start"},
                {"pid": 21, "ppid": 20, "cmd": "skillclaw.api_server"},
            ]

        def fake_kill_local_process_tree(pids, sig):
            killed.append((pids, sig))
            proxy_alive["value"] = False

        self.runner.run = fake_run
        self.runner.healthz_ok = fake_healthz_ok
        self.runner.listener_pids_for_port = fake_listener_pids_for_port
        self.runner.list_local_processes = fake_list_local_processes
        self.runner.kill_local_process_tree = fake_kill_local_process_tree
        try:
            result = self.runner.stop_proxy(wait_timeout_s=0, residual_grace_s=0)
        finally:
            self.runner.run = original_run
            self.runner.healthz_ok = original_healthz_ok
            self.runner.listener_pids_for_port = original_listener_pids
            self.runner.list_local_processes = original_list_local_processes
            self.runner.kill_local_process_tree = original_kill_local_process_tree

        self.assertTrue(result["proxy_stop_verified"])
        self.assertTrue(result["proxy_residual_process_killed"])
        self.assertEqual(killed[0], ([20, 21], signal.SIGTERM))

    def test_timeout_partial_session_is_filtered_from_candidate_input(self):
        candidates = [
            {"source_session_id": "s1", "episode_id": "s1::ep001"},
            {"source_session_id": "s2", "episode_id": "s2::ep001"},
            {"source_session_id": "s3", "episode_id": "s3::ep001"},
        ]
        sessions = [
            {"session_id": "s1", "task_collection_status": self.runner.TASK_STATUS_CANDIDATE_ELIGIBLE},
            {
                "session_id": "s2",
                "task_collection_status": self.runner.TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION,
            },
            {
                "session_id": "s3",
                "task_collection_status": self.runner.TASK_STATUS_MANUAL_REVIEW_PROVIDER_ERROR_PARTIAL_SESSION,
            },
        ]

        filtered = self.runner.filter_candidate_policy_eligible(candidates, sessions)

        self.assertEqual(filtered, [candidates[0]])

    def test_multi_session_task_is_diagnostic_only(self):
        record = self.runner.task_multi_session_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            session_jsons=[Path("/tmp/a.json"), Path("/tmp/b.json")],
        )

        self.assertEqual(
            record["task_collection_status"],
            self.runner.TASK_STATUS_MANUAL_REVIEW_MULTI_SESSION_BOUNDARY,
        )
        self.assertEqual(
            record["final_report_status"],
            self.runner.FINAL_REPORT_STATUS_MULTI_SESSION_BOUNDARY,
        )
        self.assertFalse(self.runner.include_item_in_raw(record))
        self.assertTrue(record["not_for_training"])

    def test_multi_session_task_is_not_written_to_raw(self):
        record = self.runner.task_multi_session_record(
            {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"},
            session_jsons=[Path("/tmp/a.json"), Path("/tmp/b.json")],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_out = Path(tmpdir) / "raw.jsonl"
            sessions = self.runner.write_raw_sessions([record], {"raw_out": raw_out})

            self.assertEqual(sessions, [])
            self.assertEqual(raw_out.read_text(encoding="utf-8"), "")

    def test_multi_session_ratio_gate(self):
        task = {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"}
        records = [
            {
                "task": task,
                "session_json": "/tmp/ok.json",
                "include_in_raw": True,
                "task_collection_status": self.runner.TASK_STATUS_CANDIDATE_ELIGIBLE,
                "final_report_status": self.runner.FINAL_REPORT_STATUS_PRESENT_INITIAL,
            }
            for _ in range(7)
        ]
        records.append(
            self.runner.task_multi_session_record(
                task,
                session_jsons=[Path("/tmp/a.json"), Path("/tmp/b.json")],
            )
        )

        self.assertFalse(
            self.runner.multi_session_ratio_exceeded(records, max_ratio=0.25, min_tasks=8)
        )
        self.assertTrue(
            self.runner.multi_session_ratio_exceeded(records, max_ratio=0.10, min_tasks=8)
        )

    def test_pre_files_payload_uses_task_workdir_and_files(self):
        payload = self.runner.pre_files_payload(
            {
                "workdir": "/tmp/task",
                "pre_files": {"a.py": "print('x')\n"},
            }
        )

        self.assertEqual(payload["workdir"], "/tmp/task")
        self.assertEqual(payload["files"], {"a.py": "print('x')\n"})

    def test_prepare_workdir_execs_inside_hermes_container(self):
        captured = {}
        original_run = self.runner.run

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return None

        self.runner.run = fake_run
        try:
            created = self.runner.prepare_workdir_in_container(
                {
                    "workdir": "/tmp/task",
                    "pre_files": {"a.py": "print('x')\n"},
                }
            )
        finally:
            self.runner.run = original_run

        self.assertTrue(created)
        self.assertEqual(captured["cmd"][:6], ["docker", "compose", "-f", str(self.runner.HERMES_COMPOSE), "exec", "-T"])
        self.assertIn("gateway", captured["cmd"])
        self.assertIn("python3", captured["cmd"])


if __name__ == "__main__":
    unittest.main()
