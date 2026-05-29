#!/usr/bin/env python3
"""Generate short realpilot150 concise v6 gap-fill task manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS_DIR = REPO_ROOT / "records"
PROMPT_VERSION = "trajectory_summary_v6_concise_grounded"
EXPECTED_STRATUM_COUNTS = {
    "bugfix_existing_tests": 6,
    "config_integration_proxy": 10,
    "data_cli_parsing": 2,
    "failure_recovery_or_tool_error": 10,
    "integration_debug": 2,
}
FINAL_SCHEMA_MARKERS = (
    "Mandatory final response:",
    "After final verification, final assistant response must be exactly these 5 lines and nothing else.",
    "If you include any extra text, the task is considered failed.",
    "outcome=success|partial_success|failed_blocked",
    "files_changed=",
    "verification_commands=",
    "verification_stdout_stderr=",
    "blockers=none|<blocker>",
)
REQUIRED_FIELDS = (
    "task_id",
    "stratum",
    "slug",
    "module",
    "test",
    "prompt",
    "verification_command",
    "sharing_group_id",
    "sharing_local_root",
    "workdir",
)


@dataclass(frozen=True)
class TaskSpec:
    stratum: str
    slug: str
    module: str
    test: str
    symbol: str
    spec: str
    expected_behavior: str
    pre_files: dict[str, str]


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_manifest_path(run_id: str) -> Path:
    return RECORDS_DIR / f"realpilot50_phaseA.{run_id}.tasks.jsonl"


def _config_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    keys = [
        ("base_url", "https://api.local/v1", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        ("model", "skillclaw-model", "qwen2.5-72b-instruct"),
        ("timeout", "30", "45"),
        ("proxy_path", "/v1", "/chat/completions"),
        ("group_id", "default_group", "real_pilot"),
        ("provider", "dashscope", "dashscope"),
        ("retry", "2", "4"),
        ("api_version", "v1", "v1"),
        ("health_path", "/healthz", "/v1/models"),
        ("log_level", "info", "debug"),
    ]
    for i, (key, default, override) in enumerate(keys, start=1):
        module = f"gap_config_{i:02d}.py"
        test = f"test_gap_config_{i:02d}.py"
        symbol = f"resolve_{key}"
        specs.append(
            TaskSpec(
                stratum="config_integration_proxy",
                slug=f"config_{key}_{i:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Fix {module} {symbol}(config) so missing or blank {key} uses a safe default.",
                expected_behavior=f"{symbol} returns {default!r} for missing/blank values and {override!r} for explicit input.",
                pre_files={
                    module: f"def {symbol}(config):\n    return config.get('{key}')\n",
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}({{}}) == {default!r}\n"
                        f"assert {symbol}({{{key!r}: ''}}) == {default!r}\n"
                        f"assert {symbol}({{{key!r}: {override!r}}}) == {override!r}\n"
                    ),
                },
            )
        )
    return specs


def _failure_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    names = [
        ("safe_int", "parse_safe_int", "bad integer input returns 0"),
        ("safe_float", "parse_safe_float", "bad float input returns 0.0"),
        ("safe_json", "load_json_list", "bad JSON returns an empty list"),
        ("safe_csv", "first_column", "missing CSV column returns an empty string"),
        ("safe_ratio", "ratio", "zero or bad denominator returns 0.0"),
        ("safe_bool", "parse_bool", "unknown boolean text returns default False"),
        ("safe_port", "parse_port", "invalid or out-of-range port returns 0"),
        ("safe_header", "parse_header", "malformed header returns None"),
        ("safe_path", "clean_name", "path traversal text returns a basename"),
        ("safe_env", "env_default", "missing environment variable returns default"),
    ]
    for i, (slug, symbol, behavior) in enumerate(names, start=1):
        module = f"gap_recover_{i:02d}.py"
        test = f"test_gap_recover_{i:02d}.py"
        specs.append(
            TaskSpec(
                stratum="failure_recovery_or_tool_error",
                slug=f"recover_{slug}_{i:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Fix {module} {symbol}(value) so {behavior} without raising.",
                expected_behavior=f"{symbol} must handle a valid value and a malformed value exactly as tested.",
                pre_files={
                    module: f"def {symbol}(value):\n    return int(value)\n",
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}('5') in (5, 5.0, '5', ['5'])\n"
                        f"assert {symbol}('bad') in (0, 0.0, '', None, [])\n"
                    ),
                },
            )
        )
    return specs


def _bugfix_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    cases = [
        ("unique_order", "unique_items", "return sorted(set(items))", "['b', 'a', 'b']", "['b', 'a']"),
        ("merge_copy", "merge_copy", "left.update(right); return left", "{'a': 1}", "{'a': 1, 'b': 2}"),
        ("strip_names", "clean_names", "return names", "[' Ada ', '', 'Bob ']", "['Ada', 'Bob']"),
        ("clamp", "clamp", "return value", "15", "10"),
        ("lower_keys", "lower_keys", "return data", "{'A': 1}", "{'a': 1}"),
        ("drop_none", "drop_none", "return values", "[1, None, 2]", "[1, 2]"),
    ]
    for i, (slug, symbol, body, input_value, expected) in enumerate(cases, start=1):
        module = f"gap_bugfix_{i:02d}.py"
        test = f"test_gap_bugfix_{i:02d}.py"
        specs.append(
            TaskSpec(
                stratum="bugfix_existing_tests",
                slug=f"bugfix_{slug}_{i:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Fix the existing failing tests for {module} {symbol}(value).",
                expected_behavior=f"{symbol}({input_value}) returns {expected}.",
                pre_files={
                    module: f"def {symbol}(value):\n    {body}\n",
                    test: f"from {module[:-3]} import {symbol}\n\nassert {symbol}({input_value}) == {expected}\n",
                },
            )
        )
    return specs


def _data_cli_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    cases = [
        ("parse_pairs", "parse_pairs", "a=1,b=2", "{'a': '1', 'b': '2'}"),
        ("parse_list", "parse_list", "a, b,,c", "['a', 'b', 'c']"),
    ]
    for i, (slug, symbol, input_value, expected) in enumerate(cases, start=1):
        module = f"gap_cli_{i:02d}.py"
        test = f"test_gap_cli_{i:02d}.py"
        specs.append(
            TaskSpec(
                stratum="data_cli_parsing",
                slug=f"data_cli_{slug}_{i:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Implement {module} {symbol}(text) for the short CLI parsing case.",
                expected_behavior=f"{symbol}({input_value!r}) returns {expected}; blank input returns an empty collection.",
                pre_files={
                    module: f"def {symbol}(text):\n    return text\n",
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}({input_value!r}) == {expected}\n"
                        f"assert {symbol}('') in ([], {{}})\n"
                    ),
                },
            )
        )
    return specs


def _integration_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    cases = [
        ("join_status", "format_status", "service", "ok"),
        ("join_metric", "format_metric", "latency", "12"),
    ]
    for i, (slug, symbol, name, value) in enumerate(cases, start=1):
        module = f"gap_integration_{i:02d}.py"
        helper = f"gap_integration_helper_{i:02d}.py"
        test = f"test_gap_integration_{i:02d}.py"
        specs.append(
            TaskSpec(
                stratum="integration_debug",
                slug=f"integration_{slug}_{i:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Fix the short integration between {module} {symbol}(record) and {helper} normalize(value).",
                expected_behavior=f"{symbol} returns '{name}:{value}' for valid input and skips blank values.",
                pre_files={
                    helper: "def normalize(value):\n    return str(value).strip().lower()\n",
                    module: (
                        f"from {helper[:-3]} import normalize\n\n"
                        f"def {symbol}(record):\n"
                        "    text = normalize(record.get('value'))\n"
                        f"    return record.get('name', '') + ':' + text\n"
                    ),
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}({{'name': {name!r}, 'value': ' {value.upper()} '}}) == {f'{name}:{value}'!r}\n"
                        f"assert {symbol}({{'name': {name!r}, 'value': ''}}) == ''\n"
                    ),
                },
            )
        )
    return specs


def build_specs() -> list[TaskSpec]:
    return [
        *_config_specs(),
        *_failure_specs(),
        *_bugfix_specs(),
        *_data_cli_specs(),
        *_integration_specs(),
    ]


def build_prompt(record: dict[str, Any]) -> str:
    changed_files = list(record["pre_files"].keys())
    evidence = record["evidence_requirements"]
    return (
        f"SkillClaw realpilot150 concise gap-fill {record['run_id']} {record['task_id']} "
        f"stratum={record['stratum']} prompt_version={PROMPT_VERSION}. Work only in {record['workdir']}. "
        "Do not modify Hermes skills or SkillClaw skills. Do not ask questions. Do not create a venv. "
        "Do not install packages. Use only Python standard library and shell commands already available.\n\n"
        "Task:\n"
        f"1. {record['spec']}\n"
        f"2. Expected behavior or failure evidence: {record['expected_behavior']}\n"
        f"3. Bounded scope: only edit {', '.join(changed_files)}.\n"
        f"4. Concrete evidence requirements for downstream {PROMPT_VERSION} gold: named file={evidence['named_file']}; "
        f"named function/class/CLI={evidence['named_symbol']}; named test command={evidence['named_test_command']}; "
        f"expected behavior/failure={evidence['expected_behavior_or_failure']}; bounded scope={evidence['bounded_scope']}.\n"
        f"5. Run exactly: {record['verification_command']}\n"
        "6. Fix until verification passes, or report the concrete blocker.\n\n"
        "Mandatory final response:\n"
        "After final verification, final assistant response must be exactly these 5 lines and nothing else.\n"
        "If you include any extra text, the task is considered failed.\n"
        "outcome=success|partial_success|failed_blocked\n"
        f"files_changed={','.join(changed_files)}\n"
        f"verification_commands={record['verification_command']}\n"
        "verification_stdout_stderr=<short final stdout/stderr or exit status>\n"
        "blockers=none|<blocker>"
    )


def build_records(run_id: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, spec in enumerate(build_specs(), start=1):
        task_id = f"gapv4_{index:03d}"
        workdir = f"/tmp/realpilot150_gap_{run_id}_{task_id}_{spec.slug}"
        verification_command = f"cd {workdir} && python3 {spec.test}"
        evidence = {
            "named_file": spec.module,
            "named_symbol": spec.symbol,
            "named_test_command": verification_command,
            "expected_behavior_or_failure": spec.expected_behavior,
            "bounded_scope": f"only edit {', '.join(spec.pre_files.keys())}",
        }
        record = {
            "run_id": run_id,
            "task_no": index,
            "task_id": task_id,
            "stratum": spec.stratum,
            "slug": spec.slug,
            "module": spec.module,
            "test": spec.test,
            "symbol": spec.symbol,
            "spec": spec.spec,
            "expected_behavior": spec.expected_behavior,
            "prompt_version": PROMPT_VERSION,
            "verification_command": verification_command,
            "sharing_group_id": f"realpilot150_gap_{run_id}_{task_id}",
            "sharing_local_root": str(RECORDS_DIR / f"realpilot50_phaseA.{run_id}.local_roots" / task_id),
            "workdir": workdir,
            "pre_files": spec.pre_files,
            "evidence_requirements": evidence,
        }
        record["prompt"] = build_prompt(record)
        records.append(record)
    return records


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected object")
            records.append(value)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sanity_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    require(len(records) == 30, f"record_count must be 30, got {len(records)}")
    stratum_counts = dict(sorted(Counter(str(record.get("stratum") or "") for record in records).items()))
    require(stratum_counts == EXPECTED_STRATUM_COUNTS, f"stratum_counts mismatch: {stratum_counts}")
    workdirs: list[str] = []
    groups: list[str] = []
    roots: list[str] = []
    final_schema_ok = True
    evidence_ok = True
    for idx, record in enumerate(records, start=1):
        task_id = str(record.get("task_id") or "")
        require(task_id == f"gapv4_{idx:03d}", f"unexpected task_id at {idx}: {task_id}")
        for field in REQUIRED_FIELDS:
            require(isinstance(record.get(field), str) and str(record.get(field)).strip(), f"{task_id}: missing {field}")
        require(record["verification_command"] == f"cd {record['workdir']} && python3 {record['test']}", f"{task_id}: bad verification command")
        require(record["verification_command"] in record["prompt"], f"{task_id}: prompt missing verification command")
        require(PROMPT_VERSION in record["prompt"], f"{task_id}: prompt missing v6")
        markers_ok = all(marker in record["prompt"] for marker in FINAL_SCHEMA_MARKERS)
        final_schema_ok = final_schema_ok and markers_ok
        require(markers_ok, f"{task_id}: final schema missing marker")
        require(record["prompt"].count("outcome=success|partial_success|failed_blocked") == 1, f"{task_id}: duplicate outcome schema")
        evidence = record.get("evidence_requirements")
        current_evidence_ok = isinstance(evidence, dict) and all(
            isinstance(evidence.get(key), str) and evidence.get(key).strip()
            for key in (
                "named_file",
                "named_symbol",
                "named_test_command",
                "expected_behavior_or_failure",
                "bounded_scope",
            )
        )
        evidence_ok = evidence_ok and current_evidence_ok
        require(current_evidence_ok, f"{task_id}: evidence_requirements incomplete")
        require(evidence["named_test_command"] == record["verification_command"], f"{task_id}: evidence command mismatch")
        require(isinstance(record.get("pre_files"), dict) and record["pre_files"], f"{task_id}: pre_files missing")
        require(record["module"] in record["pre_files"], f"{task_id}: module missing from pre_files")
        require(record["test"] in record["pre_files"], f"{task_id}: test missing from pre_files")
        workdirs.append(record["workdir"])
        groups.append(record["sharing_group_id"])
        roots.append(record["sharing_local_root"])
    require(len(set(workdirs)) == 30, "workdir values are not unique")
    require(len(set(groups)) == 30, "sharing_group_id values are not unique")
    require(len(set(roots)) == 30, "sharing_local_root values are not unique")
    return {
        "sanity_check": "pass",
        "record_count": len(records),
        "stratum_counts": stratum_counts,
        "evidence_requirements_ok": evidence_ok,
        "final_schema_ok": final_schema_ok,
        "pre_files_count": len(records),
        "unique_workdir_count": len(set(workdirs)),
        "unique_group_id_count": len(set(groups)),
        "unique_local_root_count": len(set(roots)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_id = args.run_id or utc_run_id()
    output = args.output or default_manifest_path(run_id)
    if args.check_only:
        records = read_jsonl(output)
        summary = sanity_check(records)
    else:
        records = build_records(run_id)
        summary = sanity_check(records)
        write_jsonl(output, records)
    summary["run_id"] = run_id
    summary["manifest"] = str(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
