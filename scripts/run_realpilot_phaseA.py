#!/usr/bin/env python3
"""Run realpilot50 Phase A up to the candidate checkpoint.

This runner intentionally stops before teacher collection or training.  It
uses one task-local sharing root plus one sharing group per task and verifies
the active group both through the CLI display and the underlying config file
before every Hermes task.  A missing final report schema is manual-review
evidence; resume enforcement stays disabled unless a true Hermes CLI session id
is available.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from evolve_server.training.episodes import (
    EPISODE_CANDIDATE_POLICY_VERSION,
    plan_episode_collect_inputs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PY = REPO_ROOT / ".venv/bin/python"
CONFIG_PATH = Path.home() / ".skillclaw/config.yaml"
TEMPLATE_TASKS = REPO_ROOT / "records/realpilot50_phaseA.20260525T144057Z.tasks.jsonl"
HERMES_COMPOSE = Path("/home/bupt324/projects/my_hermes_workspace/docker-compose.yml")
PROXY_PORT = 30000
HERMES_TIMEOUT_SECONDS = 900
DEFAULT_MAX_CONSECUTIVE_TIMEOUTS = 2
DEFAULT_MAX_CONSECUTIVE_PROVIDER_ERRORS = 2
DEFAULT_MAX_PROVIDER_ERROR_RATIO = 0.25
DEFAULT_PROVIDER_ERROR_RATIO_MIN_TASKS = 8
DEFAULT_MAX_CONSECUTIVE_MULTI_SESSION = 2
DEFAULT_MAX_MULTI_SESSION_RATIO = 0.25
DEFAULT_MULTI_SESSION_RATIO_MIN_TASKS = 8
DEFAULT_MAX_CONSECUTIVE_MISSING_SESSION_JSON = 2
DEFAULT_MAX_MISSING_SESSION_JSON_RATIO = 0.25
DEFAULT_MISSING_SESSION_JSON_RATIO_MIN_TASKS = 8
DEFAULT_TASK_SLEEP_SECONDS = 0.0
DEFAULT_PROVIDER_ERROR_SLEEP_SECONDS = 0.0
ENFORCEMENT_DISABLED_REASON = "missing_real_hermes_cli_session_id"
SESSION_STABLE_WINDOW_SECONDS = 2.0
SESSION_STABLE_TIMEOUT_SECONDS = 20.0
PROXY_STOP_TIMEOUT_SECONDS = 15.0
PROXY_RESIDUAL_KILL_GRACE_SECONDS = 3.0

FINAL_REPORT_FIELDS = (
    "outcome=",
    "files_changed=",
    "verification_commands=",
    "verification_stdout_stderr=",
    "blockers=",
)
FINAL_STOP_TOKEN_RE = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>|</s>)\s*$", re.I)
FINAL_REPORT_STATUS_PRESENT_INITIAL = "present_initial"
FINAL_REPORT_STATUS_PRESENT_AFTER_ENFORCEMENT = "present_after_enforcement"
FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING = "manual_review_missing_final_report"
FINAL_REPORT_STATUS_MISSING_DUE_TO_TIMEOUT = "missing_due_to_timeout"
FINAL_REPORT_STATUS_MISSING_DUE_TO_PROVIDER_ERROR = "missing_due_to_provider_error"
FINAL_REPORT_STATUS_MULTI_SESSION_BOUNDARY = "multi_session_boundary"
FINAL_REPORT_STATUS_MISSING_SESSION_JSON = "missing_session_json_after_success"
TASK_STATUS_CANDIDATE_ELIGIBLE = "candidate_policy_eligible"
TASK_STATUS_MANUAL_REVIEW = "manual_review"
TASK_STATUS_MANUAL_REVIEW_MISSING_FINAL_REPORT = "manual_review_missing_final_report"
TASK_STATUS_FAILED_TIMEOUT_NO_SESSION = "failed_timeout_no_session"
TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION = "manual_review_timeout_partial_session"
TASK_STATUS_FAILED_PROVIDER_ERROR_NO_SESSION = "failed_provider_error_no_session"
TASK_STATUS_MANUAL_REVIEW_PROVIDER_ERROR_PARTIAL_SESSION = "manual_review_provider_error_partial_session"
TASK_STATUS_MANUAL_REVIEW_MULTI_SESSION_BOUNDARY = "manual_review_multi_session_boundary"
TASK_STATUS_FAILED_MISSING_SESSION_JSON_AFTER_SUCCESS = "failed_missing_session_json_after_success"
HTTP_5XX_RE = re.compile(r"\b(?:HTTP\s*)?(5\d{2})\b", re.I)
PROXY_LOG_SESSION_ID_RE = re.compile(r"\bsession=([A-Za-z0-9_.:-]+)")


class HermesTimeoutError(RuntimeError):
    """A single Hermes CLI invocation exceeded the runner timeout."""

    def __init__(
        self,
        *,
        task_id: str,
        suffix: str,
        timeout_s: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> None:
        super().__init__(
            f"Hermes {suffix} timed out for {task_id} after {timeout_s}s; "
            f"stdout={stdout_path} stderr={stderr_path}"
        )
        self.task_id = task_id
        self.suffix = suffix
        self.timeout_s = timeout_s
        self.stdout_path = stdout_path
        self.stderr_path = stderr_path


class HermesProviderError(RuntimeError):
    """Hermes exited with an upstream/provider/API error."""

    def __init__(
        self,
        *,
        task_id: str,
        suffix: str,
        provider_error_type: str,
        stdout_path: Path,
        stderr_path: Path,
    ) -> None:
        super().__init__(
            f"Hermes {suffix} provider error for {task_id}: {provider_error_type}; "
            f"stdout={stdout_path} stderr={stderr_path}"
        )
        self.task_id = task_id
        self.suffix = suffix
        self.provider_error_type = provider_error_type
        self.stdout_path = stdout_path
        self.stderr_path = stderr_path


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def artifact_paths(run_id: str) -> dict[str, Path]:
    records = REPO_ROOT / "records"
    return {
        "task_manifest": records / f"realpilot50_phaseA.{run_id}.tasks.jsonl",
        "runlog": records / f"realpilot50_phaseA.{run_id}.runlog.jsonl",
        "raw_out": records / f"realpilot50_phaseA.{run_id}.raw.jsonl",
        "audit": records / f"realpilot50_phaseA.{run_id}.audit.json",
        "candidate_plan": records / f"realpilot50_phaseA.{run_id}.candidate_plan.json",
        "candidate_input": records / f"realpilot50_phaseA.{run_id}.candidate_input.auto_collect.jsonl",
        "candidate_checkpoint": records / f"realpilot50_phaseA.{run_id}.candidate_checkpoint.json",
        "blocked_checkpoint": records / f"realpilot50_phaseA.{run_id}.checkpoint.json",
        "config_backup": records / f"realpilot50_phaseA.{run_id}.config.before.yaml",
        "shared_root": records / f"realpilot50_phaseA_{run_id}_shared",
        "local_roots": records / f"realpilot50_phaseA.{run_id}.local_roots",
        "diagnostics": records / f"realpilot50_phaseA.{run_id}.diagnostics.jsonl",
        "proxy_logs": records / f"realpilot50_phaseA.{run_id}.proxy_logs",
        "hermes_logs": records / f"realpilot50_phaseA.{run_id}.hermes_logs",
    }


def run(
    cmd: list[str],
    *,
    timeout: int | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=merged_env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"command failed rc={proc.returncode}: {' '.join(cmd)}\n{detail[-2000:]}")
    return proc


def print_event(event: str, **fields: Any) -> None:
    parts = [f"event={event}"]
    parts.extend(f"{key}={value}" for key, value in fields.items())
    print(" ".join(parts), flush=True)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def derive_tasks(run_id: str, paths: dict[str, Path]) -> list[dict[str, Any]]:
    if paths["task_manifest"].exists():
        return load_jsonl(paths["task_manifest"])
    if not TEMPLATE_TASKS.exists():
        raise FileNotFoundError(f"template task manifest not found: {TEMPLATE_TASKS}")

    tasks: list[dict[str, Any]] = []
    for task in load_jsonl(TEMPLATE_TASKS):
        old_run_id = str(task["run_id"])
        old_workdir = str(task["workdir"])
        new_task = dict(task)
        new_task["run_id"] = run_id
        new_task["sharing_group_id"] = f"realpilot50_phaseA_{run_id}_{task['task_id']}"
        new_task["sharing_local_root"] = str(paths["local_roots"] / str(task["task_id"]))
        new_task["workdir"] = f"/tmp/realpilot50_phaseA_{run_id}_{task['task_id']}_{task['slug']}"
        new_task["verification_command"] = str(task["verification_command"]).replace(
            old_workdir,
            new_task["workdir"],
        )
        new_task["prompt"] = (
            str(task["prompt"])
            .replace(old_run_id, run_id)
            .replace(old_workdir, new_task["workdir"])
        )
        tasks.append(new_task)

    paths["task_manifest"].parent.mkdir(parents=True, exist_ok=True)
    with paths["task_manifest"].open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    return tasks


def backup_config(paths: dict[str, Path]) -> None:
    paths["config_backup"].parent.mkdir(parents=True, exist_ok=True)
    if not paths["config_backup"].exists():
        shutil.copy2(CONFIG_PATH, paths["config_backup"])


def update_sharing_config(group_id: str, shared_root: Path) -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    sharing = cfg.setdefault("sharing", {})
    sharing["enabled"] = True
    sharing["backend"] = "local"
    sharing["local_root"] = str(shared_root)
    sharing["group_id"] = group_id
    sharing["auto_pull_on_start"] = False
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def task_local_root(task: dict[str, Any], paths: dict[str, Path]) -> Path:
    return Path(str(task.get("sharing_local_root") or paths["local_roots"] / str(task["task_id"])))


def healthz_ok(timeout: float = 0.5) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/healthz", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return resp.status == 200 and payload.get("ok") is True
    except Exception:
        return False


def require_models_endpoint() -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/v1/models", timeout=5) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/v1/models returned status {resp.status}")
        payload = json.loads(resp.read().decode("utf-8"))
        if "data" not in payload:
            raise RuntimeError("/v1/models response missing data")


def require_listener() -> None:
    with socket.create_connection(("127.0.0.1", PROXY_PORT), timeout=2):
        return


def cleanup_fields(
    *,
    hermes_process_cleanup_attempted: bool = False,
    hermes_process_cleanup_success: bool = False,
    leftover_hermes_process_count: int = 0,
    proxy_stop_verified: bool = False,
    proxy_residual_process_killed: bool = False,
) -> dict[str, Any]:
    return {
        "hermes_process_cleanup_attempted": hermes_process_cleanup_attempted,
        "hermes_process_cleanup_success": hermes_process_cleanup_success,
        "leftover_hermes_process_count": leftover_hermes_process_count,
        "proxy_stop_verified": proxy_stop_verified,
        "proxy_residual_process_killed": proxy_residual_process_killed,
    }


def parse_ps_ef(output: str) -> list[dict[str, Any]]:
    processes: list[dict[str, Any]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("UID "):
            continue
        parts = line.split(None, 7)
        if len(parts) < 8:
            continue
        _, pid, ppid, *_rest, cmd = parts
        if not pid.isdigit() or not ppid.isdigit():
            continue
        processes.append({"pid": int(pid), "ppid": int(ppid), "cmd": cmd})
    return processes


def list_local_processes() -> list[dict[str, Any]]:
    return parse_ps_ef(run(["ps", "-ef"], timeout=20).stdout)


def list_gateway_processes() -> list[dict[str, Any]]:
    return parse_ps_ef(
        run(
            [
                "docker",
                "compose",
                "-f",
                str(HERMES_COMPOSE),
                "exec",
                "-T",
                "gateway",
                "ps",
                "-ef",
            ],
            timeout=20,
        ).stdout
    )


def descendant_pids(processes: list[dict[str, Any]], root_pids: set[int]) -> list[int]:
    children_by_parent: dict[int, list[int]] = {}
    for proc in processes:
        children_by_parent.setdefault(int(proc["ppid"]), []).append(int(proc["pid"]))
    queue = list(root_pids)
    seen = set(root_pids)
    while queue:
        current = queue.pop(0)
        for child in children_by_parent.get(current, []):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return sorted(seen)


def hermes_task_markers(task: dict[str, Any]) -> list[str]:
    markers = [
        str(task.get("run_id") or "").strip(),
        str(task.get("task_id") or "").strip(),
        str(task.get("sharing_group_id") or "").strip(),
        str(task.get("workdir") or "").strip(),
    ]
    return [marker for marker in markers if marker]


def match_hermes_task_processes(
    processes: list[dict[str, Any]],
    task: dict[str, Any],
) -> list[dict[str, Any]]:
    markers = hermes_task_markers(task)
    if not markers:
        return []
    matched: list[dict[str, Any]] = []
    for proc in processes:
        cmd = str(proc.get("cmd") or "")
        if "/opt/hermes/.venv/bin/hermes" not in cmd:
            continue
        if all(marker in cmd for marker in markers):
            matched.append(proc)
    return matched


def kill_gateway_processes(pids: list[int], sig: signal.Signals) -> None:
    if not pids:
        return
    run(
        [
            "docker",
            "compose",
            "-f",
            str(HERMES_COMPOSE),
            "exec",
            "-T",
            "gateway",
            "kill",
            f"-{sig.name.removeprefix('SIG')}",
            *[str(pid) for pid in pids],
        ],
        timeout=20,
        check=False,
    )


def wait_for_no_gateway_hermes_processes(task: dict[str, Any], *, timeout_s: float = 10.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        leftover = match_hermes_task_processes(list_gateway_processes(), task)
        if not leftover:
            return 0
        time.sleep(0.5)
    return len(match_hermes_task_processes(list_gateway_processes(), task))


def cleanup_timed_out_hermes_processes(task: dict[str, Any]) -> dict[str, Any]:
    processes = list_gateway_processes()
    matched = match_hermes_task_processes(processes, task)
    if not matched:
        return cleanup_fields(
            hermes_process_cleanup_attempted=True,
            hermes_process_cleanup_success=True,
        )

    kill_pids = descendant_pids(processes, {int(proc["pid"]) for proc in matched})
    kill_gateway_processes(kill_pids, signal.SIGTERM)
    leftover_count = wait_for_no_gateway_hermes_processes(task, timeout_s=6.0)
    if leftover_count:
        refreshed = list_gateway_processes()
        refreshed_pids = {
            int(proc["pid"])
            for proc in match_hermes_task_processes(refreshed, task)
        }
        kill_gateway_processes(descendant_pids(refreshed, refreshed_pids), signal.SIGKILL)
        leftover_count = wait_for_no_gateway_hermes_processes(task, timeout_s=4.0)

    return cleanup_fields(
        hermes_process_cleanup_attempted=True,
        hermes_process_cleanup_success=leftover_count == 0,
        leftover_hermes_process_count=leftover_count,
    )


def session_dir_snapshot(shared_root: Path, group_id: str) -> tuple[tuple[str, int, int], ...]:
    snapshot: list[tuple[str, int, int]] = []
    for path in list_session_jsons(shared_root, group_id):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        snapshot.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(snapshot)


def wait_for_session_files_stable(
    shared_root: Path,
    group_id: str,
    *,
    timeout_s: float = SESSION_STABLE_TIMEOUT_SECONDS,
    stable_window_s: float = SESSION_STABLE_WINDOW_SECONDS,
) -> tuple[bool, int]:
    deadline = time.monotonic() + timeout_s
    last_snapshot: tuple[tuple[str, int, int], ...] | None = None
    stable_since: float | None = None
    while time.monotonic() < deadline:
        current = session_dir_snapshot(shared_root, group_id)
        if current == last_snapshot:
            if stable_since is None:
                stable_since = time.monotonic()
            if time.monotonic() - stable_since >= stable_window_s:
                return True, len(current)
        else:
            last_snapshot = current
            stable_since = None
        time.sleep(0.5)
    return False, len(last_snapshot or ())


def listener_pids_for_port(port: int) -> list[int]:
    proc = run(["ss", "-ltnp"], timeout=20, check=False)
    pids: list[int] = []
    for line in proc.stdout.splitlines():
        if not re.search(rf":{port}\b", line):
            continue
        pids.extend(int(pid) for pid in re.findall(r"pid=(\d+)", line))
    return sorted(set(pids))


def proxy_candidate_pids(processes: list[dict[str, Any]]) -> list[int]:
    pids: list[int] = []
    for proc in processes:
        cmd = str(proc.get("cmd") or "")
        if "skillclaw start" in cmd or "skillclaw.api_server" in cmd:
            pids.append(int(proc["pid"]))
    return pids


def kill_local_process_tree(root_pids: list[int], sig: signal.Signals) -> None:
    if not root_pids:
        return
    processes = list_local_processes()
    for pid in reversed(descendant_pids(processes, set(root_pids))):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            continue


def verify_expected_proxy_listener() -> int:
    listener_pids = listener_pids_for_port(PROXY_PORT)
    if not listener_pids:
        raise RuntimeError(f"no listener found on port {PROXY_PORT}")
    processes = {int(proc["pid"]): proc for proc in list_local_processes()}
    for pid in listener_pids:
        cmd = str((processes.get(pid) or {}).get("cmd") or "")
        if "skillclaw start" in cmd or "skillclaw.api_server" in cmd:
            return pid
    raise RuntimeError(f"listener on port {PROXY_PORT} is not SkillClaw proxy: {listener_pids}")


def ensure_task_group_ready_for_hermes(local_root: Path, group_id: str) -> int:
    if not healthz_ok(timeout=2):
        raise RuntimeError("proxy health failed before Hermes task")
    listener_pid = verify_expected_proxy_listener()
    sessions = list_session_jsons(local_root, group_id)
    if sessions:
        raise RuntimeError(f"current group already has session JSON before Hermes: {group_id}")
    return listener_pid


def stop_proxy(
    *,
    wait_timeout_s: float = PROXY_STOP_TIMEOUT_SECONDS,
    residual_grace_s: float = PROXY_RESIDUAL_KILL_GRACE_SECONDS,
) -> dict[str, Any]:
    result = {
        "proxy_stop_verified": False,
        "proxy_residual_process_killed": False,
    }
    run([str(VENV_PY), "-m", "skillclaw", "stop"], check=False, timeout=20)
    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline:
        if not healthz_ok(timeout=0.2):
            result["proxy_stop_verified"] = True
            return result
        time.sleep(0.25)

    root_pids = sorted(set(listener_pids_for_port(PROXY_PORT) + proxy_candidate_pids(list_local_processes())))
    if root_pids:
        result["proxy_residual_process_killed"] = True
        kill_local_process_tree(root_pids, signal.SIGTERM)
        grace_deadline = time.monotonic() + residual_grace_s
        while time.monotonic() < grace_deadline:
            if not healthz_ok(timeout=0.2):
                result["proxy_stop_verified"] = True
                return result
            time.sleep(0.25)
        kill_local_process_tree(root_pids, signal.SIGKILL)

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not healthz_ok(timeout=0.2):
            result["proxy_stop_verified"] = True
            return result
        time.sleep(0.25)
    raise RuntimeError("proxy remained healthy after skillclaw stop")


def start_proxy(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SKILLCLAW_DAEMON_READY_TIMEOUT_S": "60",
    }
    run(
        [
            str(VENV_PY),
            "-m",
            "skillclaw",
            "start",
            "--daemon",
            "--log-file",
            str(log_path),
        ],
        env=env,
        timeout=90,
    )
    if not healthz_ok(timeout=2):
        raise RuntimeError("proxy did not pass /healthz after daemon start")
    require_models_endpoint()
    require_listener()
    verify_expected_proxy_listener()


def parse_config_show_group(output: str) -> str | None:
    for line in output.splitlines():
        match = re.match(r"\s*sharing\.(?:group_id|group):\s*(\S+)\s*$", line)
        if match:
            return match.group(1)
    return None


def verify_active_group(expected_group: str) -> dict[str, str]:
    proc = run([str(VENV_PY), "-m", "skillclaw", "config", "show"], timeout=20)
    show_group = parse_config_show_group(proc.stdout)
    if show_group != expected_group:
        raise RuntimeError(
            f"config show group mismatch: expected={expected_group} actual={show_group}"
        )

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    sharing = cfg.get("sharing") if isinstance(cfg.get("sharing"), dict) else {}
    yaml_group = sharing.get("group_id")
    if yaml_group != expected_group:
        raise RuntimeError(
            f"config yaml sharing.group_id mismatch: expected={expected_group} actual={yaml_group}"
        )
    return {"config_show_group": str(show_group), "config_yaml_group_id": str(yaml_group)}


def task_proxy_log_path(task: dict[str, Any], paths: dict[str, Path], *, log_suffix: str = "") -> Path:
    return paths["proxy_logs"] / f"{task['task_id']}.{task['sharing_group_id']}{log_suffix}.log"


def configure_restart_verify(task: dict[str, Any], paths: dict[str, Path], *, log_suffix: str = "") -> dict[str, str]:
    group_id = str(task["sharing_group_id"])
    update_sharing_config(group_id, task_local_root(task, paths))
    stop_proxy()
    proxy_log = task_proxy_log_path(task, paths, log_suffix=log_suffix)
    start_proxy(proxy_log)
    return verify_active_group(group_id)


def list_session_jsons(shared_root: Path, group_id: str) -> list[Path]:
    session_dir = shared_root / group_id / "sessions"
    if not session_dir.exists():
        return []
    return sorted(session_dir.rglob("*.json"))


def list_all_session_jsons(shared_root: Path) -> set[Path]:
    if not shared_root.exists():
        return set()
    return set(shared_root.rglob("sessions/**/*.json"))


def wait_for_single_session(shared_root: Path, group_id: str, *, timeout_s: int = 90) -> Path:
    deadline = time.monotonic() + timeout_s
    last_count = 0
    while time.monotonic() < deadline:
        sessions = list_session_jsons(shared_root, group_id)
        last_count = len(sessions)
        if len(sessions) == 1:
            return sessions[0]
        if len(sessions) > 1:
            raise RuntimeError(f"session count for {group_id} is {len(sessions)}, expected 1")
        time.sleep(1)
    raise RuntimeError(f"session count for {group_id} is {last_count}, expected 1")


def wait_for_session_jsons(shared_root: Path, group_id: str, *, timeout_s: int = 90) -> list[Path]:
    deadline = time.monotonic() + timeout_s
    last_sessions: list[Path] = []
    while time.monotonic() < deadline:
        sessions = list_session_jsons(shared_root, group_id)
        last_sessions = sessions
        if sessions:
            return sessions
        time.sleep(1)
    return last_sessions


def load_session_json(session_path: Path) -> dict[str, Any]:
    if not session_path.exists():
        raise RuntimeError(f"raw session JSON missing: {session_path}")
    try:
        payload = json.loads(session_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"raw session JSON is not valid JSON: {session_path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"raw session JSON root is not an object: {session_path}")
    turns = payload.get("turns")
    if not isinstance(turns, list) or not turns:
        raise RuntimeError(f"raw session JSON missing turns: {session_path}")
    return payload


def final_response_text(session: dict[str, Any]) -> str:
    turns = session.get("turns") if isinstance(session.get("turns"), list) else []
    for turn in reversed(turns):
        if not isinstance(turn, dict):
            continue
        text = str(turn.get("response_text") or turn.get("content") or "").strip()
        if text:
            return text
    return ""


def has_final_report_schema(text: str) -> bool:
    cleaned = FINAL_STOP_TOKEN_RE.sub("", str(text or "").strip())
    return all(field in cleaned for field in FINAL_REPORT_FIELDS)


def session_has_tool_evidence(session: dict[str, Any]) -> bool:
    turns = session.get("turns") if isinstance(session.get("turns"), list) else []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        for key in ("tool_calls", "tool_results", "tool_observations", "tool_errors"):
            if turn.get(key):
                return True
    return False


def classify_final_report_status(
    *,
    initial_final_text: str,
    enforced_final_text: str | None = None,
    enforcement_attempted: bool = False,
) -> str:
    if has_final_report_schema(initial_final_text):
        return FINAL_REPORT_STATUS_PRESENT_INITIAL
    # Phase A no longer trusts proxy/session ids for resume enforcement; any
    # externally supplied enforced text is ignored unless a future caller wires
    # this to a verified Hermes CLI session id before classification.
    _ = enforced_final_text, enforcement_attempted
    return FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING


def real_hermes_cli_session_id(session: dict[str, Any]) -> str:
    metadata = session.get("metadata") if isinstance(session.get("metadata"), dict) else {}
    for key in ("hermes_cli_session_id", "real_hermes_cli_session_id"):
        value = str(metadata.get(key) or session.get(key) or "").strip()
        if value:
            return value
    return ""


def final_report_enforcement_enabled(session: dict[str, Any]) -> bool:
    return bool(real_hermes_cli_session_id(session))


def detect_provider_error_type(text: str) -> str:
    normalized = str(text or "")
    lowered = normalized.lower()
    if re.search(r"\b(?:http\s*)?403\b", normalized, re.I) or "forbidden" in lowered:
        return "http_403"
    if re.search(r"\b(?:http\s*)?429\b", normalized, re.I) or "rate limit" in lowered:
        return "http_429"
    if HTTP_5XX_RE.search(normalized):
        return "http_5xx"
    provider_markers = (
        "provider error",
        "upstream llm error",
        "api call failed",
        "client error",
        "server error",
        "upstream error",
    )
    if any(marker in lowered for marker in provider_markers):
        return "provider_error"
    return ""


def extract_proxy_log_session_ids(proxy_log: Path) -> list[str]:
    if not proxy_log.exists():
        return []
    text = proxy_log.read_text(encoding="utf-8", errors="replace")
    seen: set[str] = set()
    session_ids: list[str] = []
    for match in PROXY_LOG_SESSION_ID_RE.finditer(text):
        session_id = match.group(1).strip()
        if session_id and session_id not in seen:
            seen.add(session_id)
            session_ids.append(session_id)
    return session_ids


def task_missing_session_json_record(
    task: dict[str, Any],
    *,
    proxy_log_session_ids: list[str] | None = None,
    cleanup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cleanup = {**cleanup_fields(), **(cleanup or {})}
    session_ids = list(proxy_log_session_ids or [])
    return {
        "task": task,
        "session_json": "",
        "include_in_raw": False,
        "hermes_returncode": 0,
        "enforcement_returncode": None,
        "hermes_timed_out": False,
        "timeout_error": "",
        "provider_error": "",
        "provider_error_type": "",
        "proxy_log_session_id": session_ids[0] if session_ids else "",
        "proxy_log_session_ids_without_file": session_ids,
        "tool_evidence_present": False,
        "final_response_chars": 0,
        "final_report_status": FINAL_REPORT_STATUS_MISSING_SESSION_JSON,
        "final_report_enforcement_attempted": False,
        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
        "task_collection_status": TASK_STATUS_FAILED_MISSING_SESSION_JSON_AFTER_SUCCESS,
        "not_for_training": True,
        **cleanup,
    }


def task_timeout_record(
    task: dict[str, Any],
    *,
    session_json: Path | None,
    error: str,
    cleanup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    has_session = session_json is not None
    cleanup = {**cleanup_fields(), **(cleanup or {})}
    return {
        "task": task,
        "session_json": str(session_json) if session_json is not None else "",
        "include_in_raw": has_session,
        "hermes_returncode": None,
        "enforcement_returncode": None,
        "hermes_timed_out": True,
        "timeout_error": error,
        "tool_evidence_present": False,
        "final_response_chars": 0,
        "final_report_status": FINAL_REPORT_STATUS_MISSING_DUE_TO_TIMEOUT,
        "final_report_enforcement_attempted": False,
        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
        "task_collection_status": (
            TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION
            if has_session
            else TASK_STATUS_FAILED_TIMEOUT_NO_SESSION
        ),
        **cleanup,
    }


def task_provider_error_record(
    task: dict[str, Any],
    *,
    session_json: Path | None,
    error: str,
    provider_error_type: str,
) -> dict[str, Any]:
    has_session = session_json is not None
    return {
        "task": task,
        "session_json": str(session_json) if session_json is not None else "",
        "include_in_raw": has_session,
        "hermes_returncode": None,
        "enforcement_returncode": None,
        "hermes_timed_out": False,
        "timeout_error": "",
        "provider_error": error,
        "provider_error_type": provider_error_type,
        "tool_evidence_present": False,
        "final_response_chars": 0,
        "final_report_status": FINAL_REPORT_STATUS_MISSING_DUE_TO_PROVIDER_ERROR,
        "final_report_enforcement_attempted": False,
        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
        "task_collection_status": (
            TASK_STATUS_MANUAL_REVIEW_PROVIDER_ERROR_PARTIAL_SESSION
            if has_session
            else TASK_STATUS_FAILED_PROVIDER_ERROR_NO_SESSION
        ),
        **cleanup_fields(),
    }


def task_multi_session_record(
    task: dict[str, Any],
    *,
    session_jsons: list[Path],
    timeout_error: str = "",
    provider_error: str = "",
    provider_error_type: str = "",
    cleanup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cleanup = {**cleanup_fields(), **(cleanup or {})}
    return {
        "task": task,
        "session_json": "",
        "session_jsons": [str(path) for path in session_jsons],
        "include_in_raw": False,
        "hermes_returncode": None,
        "enforcement_returncode": None,
        "hermes_timed_out": bool(timeout_error),
        "timeout_error": timeout_error,
        "provider_error": provider_error,
        "provider_error_type": provider_error_type,
        "tool_evidence_present": False,
        "final_response_chars": 0,
        "final_report_status": FINAL_REPORT_STATUS_MULTI_SESSION_BOUNDARY,
        "final_report_enforcement_attempted": False,
        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
        "task_collection_status": TASK_STATUS_MANUAL_REVIEW_MULTI_SESSION_BOUNDARY,
        "not_for_training": True,
        **cleanup,
    }


def include_item_in_raw(item: dict[str, Any]) -> bool:
    return bool(item.get("include_in_raw", True) and item.get("session_json"))


def task_record_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(str(item.get("task_collection_status") or "") for item in records)
    final_counts = Counter(str(item.get("final_report_status") or "") for item in records)
    provider_type_counts = Counter(
        str(item.get("provider_error_type") or "")
        for item in records
        if str(item.get("provider_error_type") or "")
    )
    timeout_count = sum(1 for item in records if bool(item.get("hermes_timed_out")))
    provider_error_count = sum(1 for item in records if bool(item.get("provider_error_type")))
    proxy_log_session_ids_without_file: list[str] = []
    for item in records:
        for session_id in item.get("proxy_log_session_ids_without_file") or []:
            if session_id and session_id not in proxy_log_session_ids_without_file:
                proxy_log_session_ids_without_file.append(str(session_id))
    pre_files_created_count = sum(1 for item in records if bool(item.get("pre_files_created_in_container")))
    hermes_cleanup_attempted_count = sum(
        1 for item in records if bool(item.get("hermes_process_cleanup_attempted"))
    )
    hermes_cleanup_success_count = sum(
        1 for item in records if bool(item.get("hermes_process_cleanup_success"))
    )
    leftover_hermes_process_count = sum(
        int(item.get("leftover_hermes_process_count") or 0) for item in records
    )
    proxy_stop_verified_count = sum(1 for item in records if bool(item.get("proxy_stop_verified")))
    proxy_residual_process_killed_count = sum(
        1 for item in records if bool(item.get("proxy_residual_process_killed"))
    )
    return {
        "processed_tasks": len(records),
        "raw_task_sessions": sum(1 for item in records if include_item_in_raw(item)),
        "timeout_count": timeout_count,
        "failed_timeout_no_session_count": status_counts[TASK_STATUS_FAILED_TIMEOUT_NO_SESSION],
        "partial_timeout_session_count": status_counts[
            TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION
        ],
        "provider_error_count": provider_error_count,
        "failed_provider_error_no_session_count": status_counts[
            TASK_STATUS_FAILED_PROVIDER_ERROR_NO_SESSION
        ],
        "partial_provider_error_session_count": status_counts[
            TASK_STATUS_MANUAL_REVIEW_PROVIDER_ERROR_PARTIAL_SESSION
        ],
        "provider_error_type_counts": dict(provider_type_counts),
        "multi_session_task_count": status_counts[TASK_STATUS_MANUAL_REVIEW_MULTI_SESSION_BOUNDARY],
        "missing_session_json_count": status_counts[
            TASK_STATUS_FAILED_MISSING_SESSION_JSON_AFTER_SUCCESS
        ],
        "failed_missing_session_json_after_success_count": status_counts[
            TASK_STATUS_FAILED_MISSING_SESSION_JSON_AFTER_SUCCESS
        ],
        "proxy_log_session_ids_without_file": proxy_log_session_ids_without_file,
        "pre_files_created_in_container": pre_files_created_count,
        "pre_files_created_in_container_count": pre_files_created_count,
        "hermes_process_cleanup_attempted_count": hermes_cleanup_attempted_count,
        "hermes_process_cleanup_success_count": hermes_cleanup_success_count,
        "leftover_hermes_process_count": leftover_hermes_process_count,
        "proxy_stop_verified_count": proxy_stop_verified_count,
        "proxy_residual_process_killed_count": proxy_residual_process_killed_count,
        "task_collection_status_counts": dict(status_counts),
        "final_report_status_counts": dict(final_counts),
    }


def filter_candidate_policy_eligible(
    candidates: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    status_by_source_session_id = {
        str(session.get("session_id") or session.get("id") or ""): str(
            (session.get("metadata") if isinstance(session.get("metadata"), dict) else {}).get(
                "task_collection_status"
            )
            or session.get("task_collection_status")
            or ""
        )
        for session in sessions
    }
    return [
        candidate
        for candidate in candidates
        if status_by_source_session_id.get(str(candidate.get("source_session_id") or ""))
        == TASK_STATUS_CANDIDATE_ELIGIBLE
    ]


def _preview_text(value: Any, limit: int = 360) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def session_diagnostic_summary(session_path: Path) -> dict[str, Any]:
    try:
        session = load_session_json(session_path)
    except Exception as exc:
        return {
            "session_json": str(session_path),
            "parse_error": str(exc),
            "not_for_training": True,
        }
    turns = session.get("turns") if isinstance(session.get("turns"), list) else []
    final_text = final_response_text(session)
    return {
        "session_json": str(session_path),
        "session_id": session.get("session_id"),
        "timestamp": session.get("timestamp"),
        "num_turns": session.get("num_turns"),
        "actual_turns": len(turns),
        "tool_call_turns": sum(1 for turn in turns if isinstance(turn, dict) and turn.get("tool_calls")),
        "tool_result_turns": sum(
            1
            for turn in turns
            if isinstance(turn, dict)
            and (
                turn.get("tool_results")
                or turn.get("tool_results_raw")
                or turn.get("tool_observations")
                or turn.get("tool_errors")
            )
        ),
        "final_schema_present": has_final_report_schema(final_text),
        "final_response_tail": _preview_text(final_text),
        "not_for_training": True,
    }


def write_multi_session_diagnostic(
    paths: dict[str, Path],
    *,
    run_id: str,
    task: dict[str, Any],
    session_jsons: list[Path],
    reason: str,
    timeout_error: str = "",
) -> None:
    append_jsonl(
        paths["diagnostics"],
        {
            "event": "multi_session_task",
            "run_id": run_id,
            "task_id": task["task_id"],
            "stratum": task["stratum"],
            "sharing_group_id": task["sharing_group_id"],
            "task_collection_status": TASK_STATUS_MANUAL_REVIEW_MULTI_SESSION_BOUNDARY,
            "reason": reason,
            "timeout_error": timeout_error,
            "not_for_training": True,
            "metadata": {
                "not_for_training": True,
                "diagnostic_only": True,
                "raw_out_excluded": True,
                "candidate_input_excluded": True,
            },
            "sessions": [session_diagnostic_summary(path) for path in session_jsons],
        },
    )


def multi_session_ratio_exceeded(
    records: list[dict[str, Any]],
    *,
    max_ratio: float,
    min_tasks: int,
) -> bool:
    processed = len(records)
    if processed < max(1, int(min_tasks)):
        return False
    stats = task_record_stats(records)
    ratio = stats["multi_session_task_count"] / processed if processed else 0.0
    return ratio > float(max_ratio)


def provider_error_ratio_exceeded(
    records: list[dict[str, Any]],
    *,
    max_ratio: float,
    min_tasks: int,
) -> bool:
    processed = len(records)
    if processed < max(1, int(min_tasks)):
        return False
    stats = task_record_stats(records)
    ratio = stats["provider_error_count"] / processed if processed else 0.0
    return ratio > float(max_ratio)


def missing_session_json_ratio_exceeded(
    records: list[dict[str, Any]],
    *,
    max_ratio: float,
    min_tasks: int,
) -> bool:
    processed = len(records)
    if processed < max(1, int(min_tasks)):
        return False
    stats = task_record_stats(records)
    ratio = stats["missing_session_json_count"] / processed if processed else 0.0
    return ratio > float(max_ratio)


def inter_task_sleep_seconds(
    previous_record: dict[str, Any] | None,
    *,
    task_sleep_seconds: float,
    provider_error_sleep_seconds: float,
) -> tuple[float, str]:
    if previous_record is None:
        return 0.0, ""
    seconds = max(0.0, float(task_sleep_seconds))
    reason = "task_spacing" if seconds else ""
    if str(previous_record.get("provider_error_type") or ""):
        provider_seconds = max(0.0, float(provider_error_sleep_seconds))
        if provider_seconds > seconds:
            seconds = provider_seconds
            reason = "provider_error_backoff"
    return seconds, reason


def pre_files_payload(task: dict[str, Any]) -> dict[str, Any]:
    pre_files = task.get("pre_files") if isinstance(task.get("pre_files"), dict) else {}
    return {
        "workdir": str(task["workdir"]),
        "files": {str(rel_path): str(content) for rel_path, content in pre_files.items()},
    }


def prepare_workdir_in_container(task: dict[str, Any]) -> bool:
    payload = pre_files_payload(task)
    script = r"""
import json
import pathlib
import sys

payload = json.loads(sys.argv[1])
workdir = pathlib.Path(payload["workdir"])
if workdir.exists() and any(workdir.iterdir()):
    raise SystemExit(f"workdir already exists and is non-empty: {workdir}")
workdir.mkdir(parents=True, exist_ok=True)
for rel_path, content in payload.get("files", {}).items():
    if pathlib.Path(rel_path).is_absolute() or ".." in pathlib.Path(rel_path).parts:
        raise SystemExit(f"unsafe pre_file path: {rel_path}")
    file_path = workdir / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
print(json.dumps({"workdir": str(workdir), "pre_files_created": len(payload.get("files", {}))}))
""".strip()
    run(
        [
            "docker",
            "compose",
            "-f",
            str(HERMES_COMPOSE),
            "exec",
            "-T",
            "gateway",
            "python3",
            "-c",
            script,
            json.dumps(payload, ensure_ascii=False),
        ],
        timeout=60,
    )
    return bool(payload["files"])


def hermes_command(prompt: str, *, resume_session_id: str = "") -> list[str]:
    cmd = [
        "docker",
        "compose",
        "-f",
        str(HERMES_COMPOSE),
        "exec",
        "-T",
        "gateway",
        "/opt/hermes/.venv/bin/hermes",
        "-z",
        prompt,
        "--pass-session-id",
        "--yolo",
    ]
    if resume_session_id:
        cmd.extend(["--resume", resume_session_id])
    return cmd


def run_hermes_prompt(
    task: dict[str, Any],
    paths: dict[str, Path],
    *,
    prompt: str,
    suffix: str,
    resume_session_id: str = "",
) -> subprocess.CompletedProcess[str]:
    stdout_path = paths["hermes_logs"] / f"{task['task_id']}.{suffix}.stdout.txt"
    stderr_path = paths["hermes_logs"] / f"{task['task_id']}.{suffix}.stderr.txt"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = hermes_command(prompt, resume_session_id=resume_session_id)
    try:
        proc = run(cmd, timeout=HERMES_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as exc:
        stdout_payload = exc.output or b""
        stderr_payload = exc.stderr or b""
        if isinstance(stdout_payload, bytes):
            stdout_text = stdout_payload.decode("utf-8", errors="replace")
        else:
            stdout_text = str(stdout_payload or "")
        if isinstance(stderr_payload, bytes):
            stderr_text = stderr_payload.decode("utf-8", errors="replace")
        else:
            stderr_text = str(stderr_payload or "")
        stdout_path.write_text(stdout_text, encoding="utf-8")
        stderr_path.write_text(stderr_text, encoding="utf-8")
        raise HermesTimeoutError(
            task_id=str(task["task_id"]),
            suffix=suffix,
            timeout_s=HERMES_TIMEOUT_SECONDS,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        ) from exc
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")
    stderr_path.write_text(proc.stderr or "", encoding="utf-8")
    provider_error_type = detect_provider_error_type((proc.stdout or "") + "\n" + (proc.stderr or ""))
    if provider_error_type:
        raise HermesProviderError(
            task_id=str(task["task_id"]),
            suffix=suffix,
            provider_error_type=provider_error_type,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Hermes {suffix} failed for {task['task_id']} rc={proc.returncode}; "
            f"stdout={stdout_path} stderr={stderr_path}"
        )
    return proc


def enriched_session(item: dict[str, Any], raw_out: Path) -> dict[str, Any]:
    task = item["task"]
    session_path = Path(str(item["session_json"]))
    session = load_session_json(session_path)
    metadata = session.get("metadata") if isinstance(session.get("metadata"), dict) else {}
    metadata = {
        **metadata,
        "source_session_file": str(session_path),
        "source_raw_file": str(raw_out),
        "pilot_run_id": task["run_id"],
        "phase": "realpilot50_phaseA",
        "task_id": task["task_id"],
        "stratum": task["stratum"],
        "sharing_group_id": task["sharing_group_id"],
        "final_report_status": item.get("final_report_status", ""),
        "final_report_enforcement_attempted": bool(item.get("final_report_enforcement_attempted")),
        "task_collection_status": item.get("task_collection_status", ""),
        "hermes_timed_out": bool(item.get("hermes_timed_out")),
        "timeout_error": item.get("timeout_error", ""),
        "provider_error": item.get("provider_error", ""),
        "provider_error_type": item.get("provider_error_type", ""),
        "tool_evidence_present": bool(item.get("tool_evidence_present", session_has_tool_evidence(session))),
        "enforcement_disabled_reason": item.get("enforcement_disabled_reason", ""),
        "pre_files_created_in_container": bool(item.get("pre_files_created_in_container")),
        "hermes_process_cleanup_attempted": bool(item.get("hermes_process_cleanup_attempted")),
        "hermes_process_cleanup_success": bool(item.get("hermes_process_cleanup_success")),
        "leftover_hermes_process_count": int(item.get("leftover_hermes_process_count") or 0),
        "proxy_stop_verified": bool(item.get("proxy_stop_verified")),
        "proxy_residual_process_killed": bool(item.get("proxy_residual_process_killed")),
    }
    session["metadata"] = metadata
    session["source_session_json"] = str(session_path)
    session["source_raw_file"] = str(raw_out)
    session["task_id"] = task["task_id"]
    session["stratum"] = task["stratum"]
    session["sharing_group_id"] = task["sharing_group_id"]
    session["final_report_status"] = item.get("final_report_status", "")
    session["final_report_enforcement_attempted"] = bool(item.get("final_report_enforcement_attempted"))
    session["task_collection_status"] = item.get("task_collection_status", "")
    session["hermes_timed_out"] = bool(item.get("hermes_timed_out"))
    session["timeout_error"] = item.get("timeout_error", "")
    session["provider_error"] = metadata["provider_error"]
    session["provider_error_type"] = metadata["provider_error_type"]
    session["tool_evidence_present"] = metadata["tool_evidence_present"]
    session["enforcement_disabled_reason"] = metadata["enforcement_disabled_reason"]
    session["pre_files_created_in_container"] = metadata["pre_files_created_in_container"]
    session["hermes_process_cleanup_attempted"] = metadata["hermes_process_cleanup_attempted"]
    session["hermes_process_cleanup_success"] = metadata["hermes_process_cleanup_success"]
    session["leftover_hermes_process_count"] = metadata["leftover_hermes_process_count"]
    session["proxy_stop_verified"] = metadata["proxy_stop_verified"]
    session["proxy_residual_process_killed"] = metadata["proxy_residual_process_killed"]
    return session


def write_raw_sessions(completed: list[dict[str, Any]], paths: dict[str, Path]) -> list[dict[str, Any]]:
    if paths["raw_out"].exists():
        raise RuntimeError(f"raw output already exists: {paths['raw_out']}")
    sessions: list[dict[str, Any]] = []
    with paths["raw_out"].open("w", encoding="utf-8") as fh:
        for item in completed:
            if not include_item_in_raw(item):
                continue
            session = enriched_session(item, paths["raw_out"])
            sessions.append(session)
            fh.write(json.dumps(session, ensure_ascii=False) + "\n")
    return sessions


def run_training_json(stage_args: list[str], output_path: Path) -> dict[str, Any]:
    proc = run([str(VENV_PY), "-m", "evolve_server.training.train", *stage_args], timeout=180)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        output_path.with_suffix(output_path.suffix + ".stdout.txt").write_text(proc.stdout, encoding="utf-8")
        output_path.with_suffix(output_path.suffix + ".stderr.txt").write_text(proc.stderr, encoding="utf-8")
        raise RuntimeError(f"failed to parse JSON from {' '.join(stage_args)}") from exc
    write_json(output_path, payload)
    return payload


def add_candidate_source_metadata(
    candidates: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    paths: dict[str, Path],
) -> list[dict[str, Any]]:
    source_by_session_id = {
        str(session.get("session_id") or session.get("id") or ""): session for session in sessions
    }
    enriched: list[dict[str, Any]] = []
    for candidate in candidates:
        source = source_by_session_id.get(str(candidate.get("source_session_id") or ""))
        source_meta = source.get("metadata") if isinstance(source, dict) else {}
        if not isinstance(source_meta, dict):
            source_meta = {}
        metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), dict) else {}
        metadata = {
            **metadata,
            "source_raw_file": str(paths["raw_out"]),
            "candidate_plan_file": str(paths["candidate_plan"]),
            "source_session_json": str(source.get("source_session_json") or source_meta.get("source_session_file") or ""),
            "source_session_id": str(candidate.get("source_session_id") or ""),
            "source_task_id": str(source.get("task_id") or source_meta.get("task_id") or ""),
            "stratum": str(source.get("stratum") or source_meta.get("stratum") or ""),
            "sharing_group_id": str(source.get("sharing_group_id") or source_meta.get("sharing_group_id") or ""),
        }
        candidate["metadata"] = metadata
        candidate["source_raw_file"] = str(paths["raw_out"])
        candidate["candidate_plan_file"] = str(paths["candidate_plan"])
        candidate["stratum"] = metadata["stratum"]
        enriched.append(candidate)
    return enriched


def write_candidate_input(candidates: list[dict[str, Any]], paths: dict[str, Path]) -> None:
    if paths["candidate_input"].exists():
        raise RuntimeError(f"candidate input already exists: {paths['candidate_input']}")
    with paths["candidate_input"].open("w", encoding="utf-8") as fh:
        for candidate in candidates:
            fh.write(json.dumps(candidate, ensure_ascii=False) + "\n")


def checkpoint_blocked(
    run_id: str,
    paths: dict[str, Path],
    completed: list[dict[str, Any]],
    error: str,
) -> None:
    stats = task_record_stats(completed)
    payload = {
        "run_id": run_id,
        "phase": "A",
        "status": "blocked",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "task_manifest": str(paths["task_manifest"]),
        "runlog": str(paths["runlog"]),
        "raw_out": str(paths["raw_out"]),
        "candidate_plan": str(paths["candidate_plan"]),
        "candidate_input": str(paths["candidate_input"]),
        "diagnostics": str(paths["diagnostics"]),
        "rate_report": str(paths["candidate_checkpoint"]),
        "completed_tasks": stats["raw_task_sessions"],
        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
        **stats,
        "error": error,
        "completed": [
            {
                "task_id": item["task"]["task_id"],
                "stratum": item["task"]["stratum"],
                "sharing_group_id": item["task"]["sharing_group_id"],
                "session_json": item.get("session_json"),
                "session_jsons": item.get("session_jsons", []),
                "final_report_status": item.get("final_report_status"),
                "task_collection_status": item.get("task_collection_status"),
                "include_in_raw": include_item_in_raw(item),
                "hermes_timed_out": bool(item.get("hermes_timed_out")),
                "timeout_error": item.get("timeout_error", ""),
                "provider_error": item.get("provider_error", ""),
                "provider_error_type": item.get("provider_error_type", ""),
                "proxy_log_session_id": item.get("proxy_log_session_id", ""),
                "proxy_log_session_ids_without_file": item.get("proxy_log_session_ids_without_file", []),
                "enforcement_disabled_reason": item.get("enforcement_disabled_reason", ""),
                "pre_files_created_in_container": bool(item.get("pre_files_created_in_container")),
                "hermes_process_cleanup_attempted": bool(item.get("hermes_process_cleanup_attempted")),
                "hermes_process_cleanup_success": bool(item.get("hermes_process_cleanup_success")),
                "leftover_hermes_process_count": int(item.get("leftover_hermes_process_count") or 0),
                "proxy_stop_verified": bool(item.get("proxy_stop_verified")),
                "proxy_residual_process_killed": bool(item.get("proxy_residual_process_killed")),
                "not_for_training": bool(item.get("not_for_training")),
            }
            for item in completed
        ],
    }
    write_json(paths["blocked_checkpoint"], payload)


def build_candidate_checkpoint(
    run_id: str,
    paths: dict[str, Path],
    tasks: list[dict[str, Any]],
    task_records: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    candidate_plan: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    bucket_counts = candidate_plan.get("candidate_bucket_counts") or {}
    reason_counts = candidate_plan.get("candidate_reason_counts") or {}
    planner_auto_count = int(bucket_counts.get("auto_collect") or 0)
    auto_count = len(candidates)
    planned = int(candidate_plan.get("planned_episodes") or 0)
    auto_rate = round(auto_count / planned, 4) if planned else 0.0
    auto_strata = Counter(str(candidate.get("stratum") or "") for candidate in candidates)
    all_strata = Counter(str(task["stratum"]) for task in tasks)
    raw_final_report_status_counts = Counter(
        str(session.get("metadata", {}).get("final_report_status") or session.get("final_report_status") or "")
        for session in sessions
    )
    task_collection_status_counts = Counter(
        str(session.get("metadata", {}).get("task_collection_status") or session.get("task_collection_status") or "")
        for session in sessions
    )
    task_stats = task_record_stats(task_records)
    final_report_status_counts = Counter(task_stats["final_report_status_counts"])
    final_report_status_counts.update(
        {
            key: value
            for key, value in raw_final_report_status_counts.items()
            if key not in final_report_status_counts
        }
    )
    greenfield_share = round(auto_strata["greenfield_simple_scripts"] / auto_count, 4) if auto_count else 0.0
    gate_checks = {
        "auto_collect_count_ge_15": auto_count >= 15,
        "auto_collect_rate_ge_0_60": auto_rate >= 0.60,
        "auto_collect_strata_coverage_ge_5": len([k for k, v in auto_strata.items() if k and v]) >= 5,
        "greenfield_auto_share_le_0_25": greenfield_share <= 0.25,
        "candidate_input_non_empty": len(candidates) > 0,
        "manual_review_not_collected": True,
        "teacher_collect_not_run": True,
        "training_not_run": True,
        "grpo_not_run": True,
    }
    return {
        "run_id": run_id,
        "phase": "A",
        "status": "candidate_checkpoint",
        "gate_passed": all(gate_checks.values()),
        "gate_checks": gate_checks,
        "raw_task_sessions": len(sessions),
        "processed_tasks": task_stats["processed_tasks"],
        "timeout_count": task_stats["timeout_count"],
        "failed_timeout_no_session_count": task_stats["failed_timeout_no_session_count"],
        "partial_timeout_session_count": task_stats["partial_timeout_session_count"],
        "provider_error_count": task_stats["provider_error_count"],
        "failed_provider_error_no_session_count": task_stats["failed_provider_error_no_session_count"],
        "partial_provider_error_session_count": task_stats["partial_provider_error_session_count"],
        "provider_error_type_counts": task_stats["provider_error_type_counts"],
        "multi_session_task_count": task_stats["multi_session_task_count"],
        "missing_session_json_count": task_stats["missing_session_json_count"],
        "failed_missing_session_json_after_success_count": task_stats[
            "failed_missing_session_json_after_success_count"
        ],
        "proxy_log_session_ids_without_file": task_stats["proxy_log_session_ids_without_file"],
        "pre_files_created_in_container": task_stats["pre_files_created_in_container"],
        "pre_files_created_in_container_count": task_stats["pre_files_created_in_container_count"],
        "hermes_process_cleanup_attempted_count": task_stats[
            "hermes_process_cleanup_attempted_count"
        ],
        "hermes_process_cleanup_success_count": task_stats["hermes_process_cleanup_success_count"],
        "leftover_hermes_process_count": task_stats["leftover_hermes_process_count"],
        "proxy_stop_verified_count": task_stats["proxy_stop_verified_count"],
        "proxy_residual_process_killed_count": task_stats["proxy_residual_process_killed_count"],
        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
        "planned_episodes": planned,
        "planner_auto_collect_count": planner_auto_count,
        "auto_collect_count": auto_count,
        "manual_review_count": int(bucket_counts.get("manual_review") or 0),
        "exclude_count": int(bucket_counts.get("exclude") or 0),
        "auto_collect_rate": auto_rate,
        "strata_task_counts": dict(all_strata),
        "auto_collect_strata_counts": dict(auto_strata),
        "greenfield_auto_share": greenfield_share,
        "candidate_reason_counts": reason_counts,
        "missing_final_outcome_schema_count": int(reason_counts.get("missing_final_outcome_schema") or 0),
        "final_report_status_counts": dict(final_report_status_counts),
        "task_collection_status_counts": {
            **dict(task_stats["task_collection_status_counts"]),
            **{
                key: value
                for key, value in dict(task_collection_status_counts).items()
                if key not in task_stats["task_collection_status_counts"]
            },
        },
        "manual_review_missing_final_report_count": final_report_status_counts[
            FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING
        ],
        "enforcement_attempt_count": sum(
            1
            for session in sessions
            if bool(
                session.get("metadata", {}).get("final_report_enforcement_attempted")
                or session.get("final_report_enforcement_attempted")
            )
        ),
        "enforcement_recovered_count": final_report_status_counts[
            FINAL_REPORT_STATUS_PRESENT_AFTER_ENFORCEMENT
        ],
        "too_short_count": int(reason_counts.get("short_but_has_agent_and_tool") or 0),
        "under_informative_count": int(reason_counts.get("under_informative") or 0),
        "candidate_policy_version": EPISODE_CANDIDATE_POLICY_VERSION,
        "task_manifest": str(paths["task_manifest"]),
        "runlog": str(paths["runlog"]),
        "raw_out": str(paths["raw_out"]),
        "audit": str(paths["audit"]),
        "candidate_plan": str(paths["candidate_plan"]),
        "candidate_input": str(paths["candidate_input"]),
        "diagnostics": str(paths["diagnostics"]),
        "config_backup": str(paths["config_backup"]),
    }


def run_dry_config_check(run_id: str) -> None:
    paths = artifact_paths(run_id)
    tasks = derive_tasks(run_id, paths)
    backup_config(paths)
    task = tasks[0]
    print_event("dry_run_config_check_start", run_id=run_id, task_id=task["task_id"], group=task["sharing_group_id"])
    info = configure_restart_verify(task, paths, log_suffix=".dryrun")
    stop_proxy()
    print_event("dry_run_config_check_pass", run_id=run_id, **info)


def run_phase_a(
    run_id: str,
    *,
    max_tasks: int = 0,
    max_consecutive_timeouts: int = DEFAULT_MAX_CONSECUTIVE_TIMEOUTS,
    max_consecutive_provider_errors: int = DEFAULT_MAX_CONSECUTIVE_PROVIDER_ERRORS,
    max_provider_error_ratio: float = DEFAULT_MAX_PROVIDER_ERROR_RATIO,
    provider_error_ratio_min_tasks: int = DEFAULT_PROVIDER_ERROR_RATIO_MIN_TASKS,
    max_consecutive_multi_session: int = DEFAULT_MAX_CONSECUTIVE_MULTI_SESSION,
    max_multi_session_ratio: float = DEFAULT_MAX_MULTI_SESSION_RATIO,
    multi_session_ratio_min_tasks: int = DEFAULT_MULTI_SESSION_RATIO_MIN_TASKS,
    max_consecutive_missing_session_json: int = DEFAULT_MAX_CONSECUTIVE_MISSING_SESSION_JSON,
    max_missing_session_json_ratio: float = DEFAULT_MAX_MISSING_SESSION_JSON_RATIO,
    missing_session_json_ratio_min_tasks: int = DEFAULT_MISSING_SESSION_JSON_RATIO_MIN_TASKS,
    task_sleep_seconds: float = DEFAULT_TASK_SLEEP_SECONDS,
    provider_error_sleep_seconds: float = DEFAULT_PROVIDER_ERROR_SLEEP_SECONDS,
) -> None:
    paths = artifact_paths(run_id)
    tasks = derive_tasks(run_id, paths)
    if max_tasks > 0:
        tasks = tasks[:max_tasks]
    backup_config(paths)
    for key in ("raw_out", "candidate_input", "candidate_checkpoint", "blocked_checkpoint", "diagnostics"):
        if paths[key].exists():
            raise RuntimeError(f"refusing to overwrite existing artifact: {paths[key]}")
    if paths["runlog"].exists():
        raise RuntimeError(f"refusing to append to existing runlog: {paths['runlog']}")

    completed: list[dict[str, Any]] = []
    consecutive_timeouts = 0
    consecutive_provider_errors = 0
    consecutive_multi_sessions = 0
    consecutive_missing_session_json = 0
    print_event("phaseA_start", run_id=run_id, tasks=len(tasks), task_manifest=paths["task_manifest"])
    try:
        for task in tasks:
            sleep_seconds, sleep_reason = inter_task_sleep_seconds(
                completed[-1] if completed else None,
                task_sleep_seconds=task_sleep_seconds,
                provider_error_sleep_seconds=provider_error_sleep_seconds,
            )
            if sleep_seconds:
                print_event(
                    "task_backoff_sleep",
                    run_id=run_id,
                    seconds=sleep_seconds,
                    reason=sleep_reason,
                )
                time.sleep(sleep_seconds)
            group_id = str(task["sharing_group_id"])
            local_root = task_local_root(task, paths)
            print_event("task_start", task_id=task["task_id"], stratum=task["stratum"], group=group_id)
            before_all_sessions = list_all_session_jsons(local_root)
            configure_restart_verify(task, paths)
            listener_pid = ensure_task_group_ready_for_hermes(local_root, group_id)
            pre_files_created = prepare_workdir_in_container(task)
            proc: subprocess.CompletedProcess[str] | None = None
            timeout_error = ""
            provider_error = ""
            provider_error_type = ""
            cleanup_info = cleanup_fields()
            try:
                try:
                    proc = run_hermes_prompt(
                        task,
                        paths,
                        prompt=str(task["prompt"]),
                        suffix="initial",
                    )
                except HermesTimeoutError as exc:
                    timeout_error = str(exc)
                    try:
                        cleanup_info.update(cleanup_timed_out_hermes_processes(task))
                    except Exception as cleanup_exc:
                        timeout_error = f"{timeout_error}; cleanup_error={cleanup_exc}"
                        cleanup_info.update(
                            cleanup_fields(
                                hermes_process_cleanup_attempted=True,
                                hermes_process_cleanup_success=False,
                                leftover_hermes_process_count=1,
                            )
                        )
                except HermesProviderError as exc:
                    provider_error = str(exc)
                    provider_error_type = exc.provider_error_type
            finally:
                cleanup_info.update(stop_proxy())
            if timeout_error:
                stable, stable_session_count = wait_for_session_files_stable(local_root, group_id)
                if not stable:
                    raise RuntimeError(
                        f"session files did not stabilize after timeout: "
                        f"group={group_id} session_count={stable_session_count}"
                    )
            current_sessions = list_session_jsons(local_root, group_id)
            if not timeout_error and not provider_error and proc is not None and not current_sessions:
                current_sessions = wait_for_session_jsons(local_root, group_id)
            after_all_sessions = list_all_session_jsons(local_root)
            new_sessions = after_all_sessions - before_all_sessions
            wrong_sessions = [
                path
                for path in new_sessions
                if not path.is_relative_to(local_root / group_id / "sessions")
            ]
            if wrong_sessions:
                raise RuntimeError(
                    "session JSON written to wrong group: "
                    + ", ".join(str(path) for path in sorted(wrong_sessions))
                )

            current_sessions = list_session_jsons(local_root, group_id)
            if len(current_sessions) > 1:
                consecutive_multi_sessions += 1
                consecutive_timeouts = 0
                consecutive_provider_errors = 0
                consecutive_missing_session_json = 0
                completed_item = task_multi_session_record(
                    task,
                    session_jsons=current_sessions,
                    timeout_error=timeout_error,
                    provider_error=provider_error,
                    provider_error_type=provider_error_type,
                    cleanup=cleanup_info,
                )
                completed_item["pre_files_created_in_container"] = pre_files_created
                completed.append(completed_item)
                write_multi_session_diagnostic(
                    paths,
                    run_id=run_id,
                    task=task,
                    session_jsons=current_sessions,
                    reason="same_task_group_multiple_session_json",
                    timeout_error=timeout_error,
                )
                append_jsonl(
                    paths["runlog"],
                    {
                        "event": "task_multi_session",
                        "run_id": run_id,
                        "task_id": task["task_id"],
                        "stratum": task["stratum"],
                        "sharing_group_id": group_id,
                        "local_root": str(local_root),
                        "session_jsons": [str(path) for path in current_sessions],
                        "final_report_status": completed_item["final_report_status"],
                        "task_collection_status": completed_item["task_collection_status"],
                        "include_in_raw": False,
                        "not_for_training": True,
                        "consecutive_multi_sessions": consecutive_multi_sessions,
                        "multi_session_task_count": task_record_stats(completed)["multi_session_task_count"],
                        "provider_error": provider_error,
                        "provider_error_type": provider_error_type,
                        "pre_files_created_in_container": pre_files_created,
                        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
                        **cleanup_info,
                    },
                )
                print_event(
                    "task_multi_session",
                    task_id=task["task_id"],
                    session_count=len(current_sessions),
                    task_collection_status=completed_item["task_collection_status"],
                    consecutive_multi_sessions=consecutive_multi_sessions,
                )
                if consecutive_multi_sessions >= max(1, int(max_consecutive_multi_session)):
                    raise RuntimeError(
                        f"consecutive multi-session tasks reached {consecutive_multi_sessions}; "
                        f"threshold={max_consecutive_multi_session}"
                    )
                if multi_session_ratio_exceeded(
                    completed,
                    max_ratio=max_multi_session_ratio,
                    min_tasks=multi_session_ratio_min_tasks,
                ):
                    stats = task_record_stats(completed)
                    ratio = stats["multi_session_task_count"] / max(1, stats["processed_tasks"])
                    raise RuntimeError(
                        f"multi-session task ratio too high: {ratio:.4f}; "
                        f"threshold={max_multi_session_ratio}"
                    )
                if timeout_error and not bool(completed_item.get("hermes_process_cleanup_success")):
                    raise RuntimeError(
                        "Hermes timeout cleanup failed during multi-session task; "
                        f"leftover_hermes_process_count={completed_item.get('leftover_hermes_process_count')}"
                    )
                continue
            if timeout_error:
                consecutive_timeouts += 1
                consecutive_provider_errors = 0
                consecutive_multi_sessions = 0
                consecutive_missing_session_json = 0
                session_json = current_sessions[0] if current_sessions else None
                timeout_session: dict[str, Any] | None = None
                if session_json is not None:
                    timeout_session = load_session_json(session_json)
                completed_item = task_timeout_record(
                    task,
                    session_json=session_json,
                    error=timeout_error,
                    cleanup=cleanup_info,
                )
                if timeout_session is not None:
                    completed_item["tool_evidence_present"] = session_has_tool_evidence(timeout_session)
                completed_item["pre_files_created_in_container"] = pre_files_created
                completed.append(completed_item)
                append_jsonl(
                    paths["runlog"],
                    {
                        "event": "task_timeout",
                        "run_id": run_id,
                        "task_id": task["task_id"],
                        "stratum": task["stratum"],
                        "sharing_group_id": group_id,
                        "session_json": str(session_json or ""),
                        "final_report_status": completed_item["final_report_status"],
                        "task_collection_status": completed_item["task_collection_status"],
                        "include_in_raw": include_item_in_raw(completed_item),
                        "consecutive_timeouts": consecutive_timeouts,
                        "multi_session_task_count": task_record_stats(completed)["multi_session_task_count"],
                        "timeout_error": timeout_error,
                        "provider_error": "",
                        "provider_error_type": "",
                        "pre_files_created_in_container": pre_files_created,
                        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
                        **cleanup_info,
                    },
                )
                print_event(
                    "task_timeout",
                    task_id=task["task_id"],
                    session_json=session_json or "",
                    task_collection_status=completed_item["task_collection_status"],
                    consecutive_timeouts=consecutive_timeouts,
                )
                if consecutive_timeouts >= max(1, int(max_consecutive_timeouts)):
                    raise RuntimeError(
                        f"consecutive Hermes timeouts reached {consecutive_timeouts}; "
                        f"threshold={max_consecutive_timeouts}"
                    )
                if not bool(completed_item.get("hermes_process_cleanup_success")):
                    raise RuntimeError(
                        "Hermes timeout cleanup failed; "
                        f"leftover_hermes_process_count={completed_item.get('leftover_hermes_process_count')}"
                    )
                continue

            if provider_error:
                consecutive_provider_errors += 1
                consecutive_timeouts = 0
                consecutive_multi_sessions = 0
                consecutive_missing_session_json = 0
                session_json = current_sessions[0] if current_sessions else None
                provider_session: dict[str, Any] | None = None
                if session_json is not None:
                    provider_session = load_session_json(session_json)
                completed_item = task_provider_error_record(
                    task,
                    session_json=session_json,
                    error=provider_error,
                    provider_error_type=provider_error_type,
                )
                completed_item.update(cleanup_info)
                if provider_session is not None:
                    completed_item["tool_evidence_present"] = session_has_tool_evidence(provider_session)
                completed_item["pre_files_created_in_container"] = pre_files_created
                completed.append(completed_item)
                provider_stats = task_record_stats(completed)
                append_jsonl(
                    paths["runlog"],
                    {
                        "event": "task_provider_error",
                        "run_id": run_id,
                        "task_id": task["task_id"],
                        "stratum": task["stratum"],
                        "sharing_group_id": group_id,
                        "session_json": str(session_json or ""),
                        "final_report_status": completed_item["final_report_status"],
                        "task_collection_status": completed_item["task_collection_status"],
                        "include_in_raw": include_item_in_raw(completed_item),
                        "consecutive_provider_errors": consecutive_provider_errors,
                        "provider_error_count": provider_stats["provider_error_count"],
                        "provider_error_type": provider_error_type,
                        "provider_error": provider_error,
                        "multi_session_task_count": provider_stats["multi_session_task_count"],
                        "pre_files_created_in_container": pre_files_created,
                        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
                        **cleanup_info,
                    },
                )
                print_event(
                    "task_provider_error",
                    task_id=task["task_id"],
                    session_json=session_json or "",
                    provider_error_type=provider_error_type,
                    task_collection_status=completed_item["task_collection_status"],
                    consecutive_provider_errors=consecutive_provider_errors,
                )
                if consecutive_provider_errors >= max(1, int(max_consecutive_provider_errors)):
                    raise RuntimeError(
                        f"consecutive Hermes provider errors reached {consecutive_provider_errors}; "
                        f"threshold={max_consecutive_provider_errors}"
                    )
                if provider_error_ratio_exceeded(
                    completed,
                    max_ratio=max_provider_error_ratio,
                    min_tasks=provider_error_ratio_min_tasks,
                ):
                    stats = task_record_stats(completed)
                    ratio = stats["provider_error_count"] / max(1, stats["processed_tasks"])
                    raise RuntimeError(
                        f"provider error ratio too high: {ratio:.4f}; "
                        f"threshold={max_provider_error_ratio}"
                    )
                continue

            if proc is None:
                raise RuntimeError(f"Hermes initial result missing without timeout: task={task['task_id']}")
            consecutive_timeouts = 0
            consecutive_provider_errors = 0
            consecutive_multi_sessions = 0
            if not current_sessions:
                consecutive_missing_session_json += 1
                proxy_log_session_ids = extract_proxy_log_session_ids(task_proxy_log_path(task, paths))
                completed_item = task_missing_session_json_record(
                    task,
                    proxy_log_session_ids=proxy_log_session_ids,
                    cleanup=cleanup_info,
                )
                completed_item["pre_files_created_in_container"] = pre_files_created
                completed.append(completed_item)
                missing_stats = task_record_stats(completed)
                append_jsonl(
                    paths["runlog"],
                    {
                        "event": "task_missing_session_json_after_success",
                        "run_id": run_id,
                        "task_id": task["task_id"],
                        "stratum": task["stratum"],
                        "sharing_group_id": group_id,
                        "local_root": str(local_root),
                        "proxy_log_session_id": completed_item["proxy_log_session_id"],
                        "proxy_log_session_ids_without_file": proxy_log_session_ids,
                        "final_report_status": completed_item["final_report_status"],
                        "task_collection_status": completed_item["task_collection_status"],
                        "include_in_raw": False,
                        "consecutive_missing_session_json": consecutive_missing_session_json,
                        "missing_session_json_count": missing_stats["missing_session_json_count"],
                        "pre_files_created_in_container": pre_files_created,
                        "enforcement_disabled_reason": ENFORCEMENT_DISABLED_REASON,
                        **cleanup_info,
                    },
                )
                print_event(
                    "task_missing_session_json_after_success",
                    task_id=task["task_id"],
                    proxy_log_session_id=completed_item["proxy_log_session_id"],
                    task_collection_status=completed_item["task_collection_status"],
                    consecutive_missing_session_json=consecutive_missing_session_json,
                )
                if consecutive_missing_session_json >= max(
                    1,
                    int(max_consecutive_missing_session_json),
                ):
                    raise RuntimeError(
                        f"consecutive missing session JSON tasks reached {consecutive_missing_session_json}; "
                        f"threshold={max_consecutive_missing_session_json}"
                    )
                if missing_session_json_ratio_exceeded(
                    completed,
                    max_ratio=max_missing_session_json_ratio,
                    min_tasks=missing_session_json_ratio_min_tasks,
                ):
                    stats = task_record_stats(completed)
                    ratio = stats["missing_session_json_count"] / max(1, stats["processed_tasks"])
                    raise RuntimeError(
                        f"missing session JSON ratio too high: {ratio:.4f}; "
                        f"threshold={max_missing_session_json_ratio}"
                    )
                continue
            consecutive_missing_session_json = 0
            session_json = current_sessions[0]
            session = load_session_json(session_json)
            final_text = final_response_text(session)
            final_report_status = classify_final_report_status(initial_final_text=final_text)
            enforcement_attempted = False
            enforcement_returncode: int | None = None

            if final_report_status == FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING:
                enforcement_attempted = False

            task_collection_status = (
                TASK_STATUS_MANUAL_REVIEW_MISSING_FINAL_REPORT
                if final_report_status == FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING
                else TASK_STATUS_CANDIDATE_ELIGIBLE
            )
            completed_item = {
                "task": task,
                "session_json": str(session_json),
                "include_in_raw": True,
                "hermes_returncode": proc.returncode,
                "enforcement_returncode": enforcement_returncode,
                "hermes_timed_out": False,
                "timeout_error": "",
                "tool_evidence_present": session_has_tool_evidence(session),
                "final_response_chars": len(final_response_text(session)),
                "final_report_status": final_report_status,
                "final_report_enforcement_attempted": enforcement_attempted,
                "enforcement_disabled_reason": (
                    ENFORCEMENT_DISABLED_REASON
                    if final_report_status == FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING
                    else ""
                ),
                "task_collection_status": task_collection_status,
                "pre_files_created_in_container": pre_files_created,
                **cleanup_info,
            }
            completed.append(completed_item)
            task_stats = task_record_stats(completed)
            append_jsonl(
                paths["runlog"],
                {
                    "event": "task_complete",
                    "run_id": run_id,
                    "task_id": task["task_id"],
                    "stratum": task["stratum"],
                    "sharing_group_id": group_id,
                    "session_json": str(session_json),
                    "final_response_chars": len(final_response_text(session)),
                    "final_report_status": final_report_status,
                    "final_report_enforcement_attempted": enforcement_attempted,
                    "enforcement_disabled_reason": (
                        ENFORCEMENT_DISABLED_REASON
                        if final_report_status == FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING
                        else ""
                    ),
                    "task_collection_status": task_collection_status,
                    "pre_files_created_in_container": pre_files_created,
                    "multi_session_task_count": task_stats["multi_session_task_count"],
                    "listener_pid": listener_pid,
                    **cleanup_info,
                },
            )
            print_event(
                "task_complete",
                task_id=task["task_id"],
                session_json=session_json,
                final_report_status=final_report_status,
                task_collection_status=task_collection_status,
            )

        sessions = write_raw_sessions(completed, paths)
        audit = run_training_json(
            ["audit-sessions", "--input-sessions", str(paths["raw_out"]), "--examples", "10"],
            paths["audit"],
        )
        candidate_plan = run_training_json(
            ["plan-episode-candidates", "--input-sessions", str(paths["raw_out"]), "--examples", "10"],
            paths["candidate_plan"],
        )
        selected_candidates, collect_plan = plan_episode_collect_inputs(
            sessions,
            candidate_policy="auto-collect",
            examples=10,
        )
        before_task_status_filter = len(selected_candidates)
        selected_candidates = filter_candidate_policy_eligible(selected_candidates, sessions)
        collect_plan["timeout_policy_filtered_candidates"] = (
            before_task_status_filter - len(selected_candidates)
        )
        collect_plan["task_collection_status_filtered_candidates"] = (
            before_task_status_filter - len(selected_candidates)
        )
        candidate_plan["candidate_input_plan"] = collect_plan
        write_json(paths["candidate_plan"], candidate_plan)
        selected_candidates = add_candidate_source_metadata(selected_candidates, sessions, paths)
        write_candidate_input(selected_candidates, paths)
        checkpoint = build_candidate_checkpoint(
            run_id,
            paths,
            tasks,
            completed,
            sessions,
            candidate_plan,
            selected_candidates,
        )
        checkpoint["audit_summary"] = {
            key: audit.get(key)
            for key in ("input_sessions", "selected_sessions", "raw_turns", "warnings")
            if key in audit
        }
        write_json(paths["candidate_checkpoint"], checkpoint)
        print_event(
            "phaseA_candidate_checkpoint",
            run_id=run_id,
            auto_collect_count=checkpoint["auto_collect_count"],
            manual_review_count=checkpoint["manual_review_count"],
            exclude_count=checkpoint["exclude_count"],
            auto_collect_rate=checkpoint["auto_collect_rate"],
            gate_passed=checkpoint["gate_passed"],
            candidate_checkpoint=paths["candidate_checkpoint"],
        )
    except Exception as exc:
        checkpoint_blocked(run_id, paths, completed, str(exc))
        print_event("phaseA_blocked", run_id=run_id, error=str(exc), checkpoint=paths["blocked_checkpoint"])
        raise


def run_self_test() -> None:
    complete_report = "\n".join(
        [
            "outcome=success",
            "files_changed=a.py,test_a.py",
            "verification_commands=python3 test_a.py",
            "verification_stdout_stderr=exit status 0",
            "blockers=none",
        ]
    )
    assert has_final_report_schema(complete_report + "<|im_end|>")
    assert (
        classify_final_report_status(initial_final_text=complete_report)
        == FINAL_REPORT_STATUS_PRESENT_INITIAL
    )
    assert (
        classify_final_report_status(
            initial_final_text="All tests passed.",
            enforced_final_text=complete_report,
            enforcement_attempted=True,
        )
        == FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING
    )
    assert (
        classify_final_report_status(
            initial_final_text="All tests passed.",
            enforced_final_text="Done.",
            enforcement_attempted=True,
        )
        == FINAL_REPORT_STATUS_MANUAL_REVIEW_MISSING
    )
    assert session_has_tool_evidence({"turns": [{"tool_calls": [{"name": "terminal"}]}]})
    assert session_has_tool_evidence({"turns": [{"tool_results": [{"stdout": "ok"}]}]})
    assert not session_has_tool_evidence({"turns": [{"response_text": "no tools"}]})
    assert parse_config_show_group("sharing.group:   group-a\n") == "group-a"
    assert parse_config_show_group("sharing.group_id: group-b\n") == "group-b"
    assert not final_report_enforcement_enabled({"session_id": "proxy-session"})
    assert final_report_enforcement_enabled({"metadata": {"hermes_cli_session_id": "hermes-session"}})
    assert detect_provider_error_type("HTTP 403: Forbidden") == "http_403"
    assert detect_provider_error_type("HTTP 429: rate limit") == "http_429"
    assert detect_provider_error_type("HTTP 502: upstream") == "http_5xx"
    assert detect_provider_error_type("API call failed after retries") == "provider_error"
    process_rows = parse_ps_ef(
        "\n".join(
            [
                "UID PID PPID C STIME TTY TIME CMD",
                "root 10 1 0 00:00 ? 00:00:00 /opt/hermes/.venv/bin/hermes -z run1 phaseA_x group-x /tmp/phaseA_x",
                "root 11 10 0 00:00 ? 00:00:00 child",
            ]
        )
    )
    assert descendant_pids(process_rows, {10}) == [10, 11]
    assert len(
        match_hermes_task_processes(
            process_rows,
            {
                "run_id": "run1",
                "task_id": "phaseA_x",
                "sharing_group_id": "group-x",
                "workdir": "/tmp/phaseA_x",
            },
        )
    ) == 1
    task = {"task_id": "phaseA_x", "stratum": "test", "sharing_group_id": "group-x"}
    timeout_no_session = task_timeout_record(
        task,
        session_json=None,
        error="timeout",
        cleanup=cleanup_fields(
            hermes_process_cleanup_attempted=True,
            hermes_process_cleanup_success=True,
            proxy_stop_verified=True,
        ),
    )
    assert timeout_no_session["task_collection_status"] == TASK_STATUS_FAILED_TIMEOUT_NO_SESSION
    assert timeout_no_session["final_report_status"] == FINAL_REPORT_STATUS_MISSING_DUE_TO_TIMEOUT
    assert timeout_no_session["enforcement_disabled_reason"] == ENFORCEMENT_DISABLED_REASON
    assert not include_item_in_raw(timeout_no_session)
    timeout_partial = task_timeout_record(task, session_json=Path("/tmp/session.json"), error="timeout")
    assert (
        timeout_partial["task_collection_status"]
        == TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION
    )
    assert include_item_in_raw(timeout_partial)
    stats = task_record_stats([timeout_no_session, timeout_partial])
    assert stats["timeout_count"] == 2
    assert stats["failed_timeout_no_session_count"] == 1
    assert stats["partial_timeout_session_count"] == 1
    assert stats["hermes_process_cleanup_attempted_count"] == 1
    assert stats["hermes_process_cleanup_success_count"] == 1
    assert stats["proxy_stop_verified_count"] == 1
    provider_no_session = task_provider_error_record(
        task,
        session_json=None,
        error="HTTP 403: Forbidden",
        provider_error_type="http_403",
    )
    assert provider_no_session["task_collection_status"] == TASK_STATUS_FAILED_PROVIDER_ERROR_NO_SESSION
    assert provider_no_session["final_report_status"] == FINAL_REPORT_STATUS_MISSING_DUE_TO_PROVIDER_ERROR
    assert not include_item_in_raw(provider_no_session)
    provider_partial = task_provider_error_record(
        task,
        session_json=Path("/tmp/session.json"),
        error="HTTP 502: upstream",
        provider_error_type="http_5xx",
    )
    assert (
        provider_partial["task_collection_status"]
        == TASK_STATUS_MANUAL_REVIEW_PROVIDER_ERROR_PARTIAL_SESSION
    )
    assert include_item_in_raw(provider_partial)
    provider_stats = task_record_stats([provider_no_session, provider_partial])
    assert provider_stats["provider_error_count"] == 2
    assert provider_stats["provider_error_type_counts"] == {"http_403": 1, "http_5xx": 1}
    assert not provider_error_ratio_exceeded([provider_no_session], max_ratio=0.25, min_tasks=8)
    assert provider_error_ratio_exceeded([provider_no_session] * 8, max_ratio=0.25, min_tasks=8)
    missing_session = task_missing_session_json_record(
        task,
        proxy_log_session_ids=["tui-skillclaw-model-abc123"],
    )
    assert (
        missing_session["task_collection_status"]
        == TASK_STATUS_FAILED_MISSING_SESSION_JSON_AFTER_SUCCESS
    )
    assert missing_session["final_report_status"] == FINAL_REPORT_STATUS_MISSING_SESSION_JSON
    assert missing_session["proxy_log_session_id"] == "tui-skillclaw-model-abc123"
    assert not include_item_in_raw(missing_session)
    missing_stats = task_record_stats([missing_session])
    assert missing_stats["missing_session_json_count"] == 1
    assert missing_stats["failed_missing_session_json_after_success_count"] == 1
    assert missing_stats["proxy_log_session_ids_without_file"] == ["tui-skillclaw-model-abc123"]
    assert not missing_session_json_ratio_exceeded([missing_session], max_ratio=0.25, min_tasks=8)
    assert missing_session_json_ratio_exceeded([missing_session] * 8, max_ratio=0.25, min_tasks=8)
    assert inter_task_sleep_seconds(
        None,
        task_sleep_seconds=20,
        provider_error_sleep_seconds=45,
    ) == (0.0, "")
    assert inter_task_sleep_seconds(
        provider_no_session,
        task_sleep_seconds=20,
        provider_error_sleep_seconds=45,
    ) == (45.0, "provider_error_backoff")
    assert inter_task_sleep_seconds(
        {"task_collection_status": TASK_STATUS_CANDIDATE_ELIGIBLE},
        task_sleep_seconds=20,
        provider_error_sleep_seconds=45,
    ) == (20.0, "task_spacing")
    multi_session = task_multi_session_record(
        task,
        session_jsons=[Path("/tmp/a.json"), Path("/tmp/b.json")],
    )
    assert multi_session["task_collection_status"] == TASK_STATUS_MANUAL_REVIEW_MULTI_SESSION_BOUNDARY
    assert multi_session["final_report_status"] == FINAL_REPORT_STATUS_MULTI_SESSION_BOUNDARY
    assert multi_session["not_for_training"]
    assert not include_item_in_raw(multi_session)
    assert task_record_stats([multi_session])["multi_session_task_count"] == 1
    assert not multi_session_ratio_exceeded([multi_session], max_ratio=0.25, min_tasks=8)
    assert multi_session_ratio_exceeded([multi_session] * 8, max_ratio=0.25, min_tasks=8)
    payload = pre_files_payload(
        {
            "workdir": "/tmp/phaseA_x",
            "pre_files": {"a.py": "print('x')\n"},
        }
    )
    assert payload["workdir"] == "/tmp/phaseA_x"
    assert payload["files"] == {"a.py": "print('x')\n"}
    candidates = [
        {"source_session_id": "s1", "episode_id": "s1::ep001"},
        {"source_session_id": "s2", "episode_id": "s2::ep001"},
    ]
    sessions = [
        {"session_id": "s1", "task_collection_status": TASK_STATUS_CANDIDATE_ELIGIBLE},
        {
            "session_id": "s2",
            "task_collection_status": TASK_STATUS_MANUAL_REVIEW_TIMEOUT_PARTIAL_SESSION,
        },
    ]
    assert filter_candidate_policy_eligible(candidates, sessions) == [candidates[0]]
    print_event("self_test_pass")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=utc_run_id())
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="Run only the first N tasks from the manifest; 0 means all tasks.",
    )
    parser.add_argument(
        "--dry-run-config-check",
        action="store_true",
        help="Configure/restart/verify phaseA_001 only, then stop proxy without running Hermes.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run local protocol self-tests only; does not start proxy, Docker, or Hermes.",
    )
    parser.add_argument(
        "--max-consecutive-timeouts",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_TIMEOUTS,
        help=(
            "Hard-stop after this many consecutive Hermes CLI timeouts; "
            f"default: {DEFAULT_MAX_CONSECUTIVE_TIMEOUTS}."
        ),
    )
    parser.add_argument(
        "--max-consecutive-provider-errors",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_PROVIDER_ERRORS,
        help=(
            "Hard-stop after this many consecutive Hermes provider/API errors; "
            f"default: {DEFAULT_MAX_CONSECUTIVE_PROVIDER_ERRORS}."
        ),
    )
    parser.add_argument(
        "--max-provider-error-ratio",
        type=float,
        default=DEFAULT_MAX_PROVIDER_ERROR_RATIO,
        help=(
            "Hard-stop when provider/API error tasks exceed this ratio after the minimum task count; "
            f"default: {DEFAULT_MAX_PROVIDER_ERROR_RATIO}."
        ),
    )
    parser.add_argument(
        "--provider-error-ratio-min-tasks",
        type=int,
        default=DEFAULT_PROVIDER_ERROR_RATIO_MIN_TASKS,
        help=(
            "Minimum processed task count before applying --max-provider-error-ratio; "
            f"default: {DEFAULT_PROVIDER_ERROR_RATIO_MIN_TASKS}."
        ),
    )
    parser.add_argument(
        "--max-consecutive-multi-session",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_MULTI_SESSION,
        help=(
            "Hard-stop after this many consecutive tasks create multiple session JSONs; "
            f"default: {DEFAULT_MAX_CONSECUTIVE_MULTI_SESSION}."
        ),
    )
    parser.add_argument(
        "--max-multi-session-ratio",
        type=float,
        default=DEFAULT_MAX_MULTI_SESSION_RATIO,
        help=(
            "Hard-stop when multi-session tasks exceed this ratio after the minimum task count; "
            f"default: {DEFAULT_MAX_MULTI_SESSION_RATIO}."
        ),
    )
    parser.add_argument(
        "--multi-session-ratio-min-tasks",
        type=int,
        default=DEFAULT_MULTI_SESSION_RATIO_MIN_TASKS,
        help=(
            "Minimum processed task count before applying --max-multi-session-ratio; "
            f"default: {DEFAULT_MULTI_SESSION_RATIO_MIN_TASKS}."
        ),
    )
    parser.add_argument(
        "--max-consecutive-missing-session-json",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_MISSING_SESSION_JSON,
        help=(
            "Hard-stop after this many consecutive Hermes-success tasks produce no session JSON; "
            f"default: {DEFAULT_MAX_CONSECUTIVE_MISSING_SESSION_JSON}."
        ),
    )
    parser.add_argument(
        "--max-missing-session-json-ratio",
        type=float,
        default=DEFAULT_MAX_MISSING_SESSION_JSON_RATIO,
        help=(
            "Hard-stop when missing-session-after-success tasks exceed this ratio after the minimum task count; "
            f"default: {DEFAULT_MAX_MISSING_SESSION_JSON_RATIO}."
        ),
    )
    parser.add_argument(
        "--missing-session-json-ratio-min-tasks",
        type=int,
        default=DEFAULT_MISSING_SESSION_JSON_RATIO_MIN_TASKS,
        help=(
            "Minimum processed task count before applying --max-missing-session-json-ratio; "
            f"default: {DEFAULT_MISSING_SESSION_JSON_RATIO_MIN_TASKS}."
        ),
    )
    parser.add_argument(
        "--task-sleep-seconds",
        type=float,
        default=DEFAULT_TASK_SLEEP_SECONDS,
        help=(
            "Sleep this many seconds between completed tasks; "
            f"default: {DEFAULT_TASK_SLEEP_SECONDS}."
        ),
    )
    parser.add_argument(
        "--provider-error-sleep-seconds",
        "--provider-error-backoff-seconds",
        dest="provider_error_sleep_seconds",
        type=float,
        default=DEFAULT_PROVIDER_ERROR_SLEEP_SECONDS,
        help=(
            "Sleep this many seconds after a provider/API error task before the next task; "
            "--provider-error-backoff-seconds is an alias; "
            f"default: {DEFAULT_PROVIDER_ERROR_SLEEP_SECONDS}."
        ),
    )
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
    elif args.dry_run_config_check:
        run_dry_config_check(args.run_id)
    else:
        run_phase_a(
            args.run_id,
            max_tasks=args.max_tasks,
            max_consecutive_timeouts=args.max_consecutive_timeouts,
            max_consecutive_provider_errors=args.max_consecutive_provider_errors,
            max_provider_error_ratio=args.max_provider_error_ratio,
            provider_error_ratio_min_tasks=args.provider_error_ratio_min_tasks,
            max_consecutive_multi_session=args.max_consecutive_multi_session,
            max_multi_session_ratio=args.max_multi_session_ratio,
            multi_session_ratio_min_tasks=args.multi_session_ratio_min_tasks,
            max_consecutive_missing_session_json=args.max_consecutive_missing_session_json,
            max_missing_session_json_ratio=args.max_missing_session_json_ratio,
            missing_session_json_ratio_min_tasks=args.missing_session_json_ratio_min_tasks,
            task_sleep_seconds=args.task_sleep_seconds,
            provider_error_sleep_seconds=args.provider_error_sleep_seconds,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
