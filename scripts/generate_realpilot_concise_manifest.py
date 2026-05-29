#!/usr/bin/env python3
"""Generate realpilot150 concise-grounded high-quality task manifest.

The output path is compatible with scripts/run_realpilot_phaseA.py:
records/realpilot50_phaseA.<RUN_ID>.tasks.jsonl
"""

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
    "bugfix_existing_tests": 8,
    "config_integration_proxy": 18,
    "data_cli_parsing": 24,
    "failure_recovery_or_tool_error": 20,
    "integration_debug": 28,
    "multi_file_feature": 24,
    "refactor_with_tests": 28,
}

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


@dataclass(frozen=True)
class TaskSpec:
    stratum: str
    slug: str
    module: str
    test: str
    symbol: str
    spec: str
    expected_behavior: str
    scope: str
    pre_files: dict[str, str]
    extra_changed_files: tuple[str, ...] = ()


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_manifest_path(run_id: str) -> Path:
    return RECORDS_DIR / f"realpilot50_phaseA.{run_id}.tasks.jsonl"


def _py_list(values: list[str]) -> str:
    return repr(values)


def make_refactor_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    subjects = [
        ("discount", "price", "tax"),
        ("quota", "used", "limit"),
        ("retry", "attempts", "delay"),
        ("window", "start", "end"),
        ("score", "passed", "total"),
        ("cache", "hits", "misses"),
        ("budget", "spent", "cap"),
    ]
    for i in range(count):
        name, left, right = subjects[i % len(subjects)]
        symbol = f"build_{name}_report"
        module = f"{name}_report_{i+1:02d}.py"
        test = f"test_{name}_report_{i+1:02d}.py"
        specs.append(
            TaskSpec(
                stratum="refactor_with_tests",
                slug=f"{name}_report_refactor_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=(
                    f"Refactor {module} {symbol}(rows) to remove duplicated formatting logic "
                    "without changing behavior, then add one edge-case assertion."
                ),
                expected_behavior=(
                    f"{symbol} must return '<name>: <left>/<right>' lines and skip rows missing required keys."
                ),
                scope=f"Only edit {module} and {test}; keep the public function name {symbol}.",
                pre_files={
                    module: (
                        f"def {symbol}(rows):\n"
                        "    output = []\n"
                        "    for row in rows:\n"
                        f"        if '{name}' not in row or '{left}' not in row or '{right}' not in row:\n"
                        "            continue\n"
                        f"        label = str(row['{name}']).strip()\n"
                        f"        a = int(row['{left}'])\n"
                        f"        b = int(row['{right}'])\n"
                        "        if label:\n"
                        "            output.append(label + ': ' + str(a) + '/' + str(b))\n"
                        "    return output\n"
                    ),
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        "rows = [\n"
                        f"    {{{name!r}: 'alpha', {left!r}: '2', {right!r}: '5'}},\n"
                        f"    {{{name!r}: ' ', {left!r}: '1', {right!r}: '3'}},\n"
                        f"    {{{name!r}: 'beta', {left!r}: '4'}},\n"
                        "]\n"
                        f"assert {symbol}(rows) == ['alpha: 2/5']\n"
                    ),
                },
            )
        )
    return specs


def make_multi_file_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    features = [
        ("user", "status", "active"),
        ("job", "state", "queued"),
        ("task", "priority", "high"),
        ("route", "method", "GET"),
        ("event", "type", "deploy"),
        ("alert", "level", "warn"),
    ]
    for i in range(count):
        entity, key, default = features[i % len(features)]
        module = f"{entity}_service_{i+1:02d}.py"
        helper = f"{entity}_rules_{i+1:02d}.py"
        test = f"test_{entity}_service_{i+1:02d}.py"
        symbol = f"describe_{entity}"
        rule_symbol = f"normalize_{key}"
        specs.append(
            TaskSpec(
                stratum="multi_file_feature",
                slug=f"{entity}_{key}_feature_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=(
                    f"Add a bounded multi-file feature: {module} {symbol}(record) must use "
                    f"{helper} {rule_symbol}(value) to normalize the {key} field."
                ),
                expected_behavior=(
                    f"Missing or blank {key} defaults to {default!r}; output must include the {entity} name and normalized {key}."
                ),
                scope=f"Only edit {module}, {helper}, and {test}; do not add packages or extra files.",
                extra_changed_files=(helper,),
                pre_files={
                    module: (
                        f"from {helper[:-3]} import {rule_symbol}\n\n"
                        f"def {symbol}(record):\n"
                        f"    name = str(record.get('name', '{entity}')).strip() or '{entity}'\n"
                        f"    return name + ':' + {rule_symbol}(record.get('{key}'))\n"
                    ),
                    helper: (
                        f"def {rule_symbol}(value):\n"
                        f"    return str(value).strip().lower()\n"
                    ),
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}({{'name': 'Ada', {key!r}: ' READY '}}) == 'Ada:ready'\n"
                        f"assert {symbol}({{'name': 'Bob', {key!r}: ''}}) == 'Bob:{default}'\n"
                        f"assert {symbol}({{{key!r}: None}}) == '{entity}:{default}'\n"
                    ),
                },
            )
        )
    return specs


def make_integration_debug_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    domains = [
        ("orders", "amount"),
        ("inventory", "quantity"),
        ("billing", "cents"),
        ("metrics", "value"),
        ("profiles", "age"),
        ("shipping", "weight"),
        ("limits", "count"),
    ]
    for i in range(count):
        domain, field = domains[i % len(domains)]
        module = f"{domain}_api_{i+1:02d}.py"
        parser = f"{domain}_parse_{i+1:02d}.py"
        test = f"test_{domain}_api_{i+1:02d}.py"
        symbol = f"load_{domain}"
        parser_symbol = f"parse_{field}"
        specs.append(
            TaskSpec(
                stratum="integration_debug",
                slug=f"{domain}_{field}_integration_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=(
                    f"Debug the integration between {module} {symbol}(payload) and "
                    f"{parser} {parser_symbol}(value) so invalid numeric fields are skipped."
                ),
                expected_behavior=(
                    f"{symbol} must return names with positive {field} values and ignore missing, invalid, or non-positive values."
                ),
                scope=f"Only edit {module}, {parser}, and {test}; keep the integration simple and deterministic.",
                extra_changed_files=(parser,),
                pre_files={
                    parser: (
                        f"def {parser_symbol}(value):\n"
                        "    return int(value)\n"
                    ),
                    module: (
                        f"from {parser[:-3]} import {parser_symbol}\n\n"
                        f"def {symbol}(payload):\n"
                        "    result = []\n"
                        "    for item in payload:\n"
                        f"        number = {parser_symbol}(item.get('{field}'))\n"
                        "        if number > 0:\n"
                        "            result.append(item.get('name', '') + '=' + str(number))\n"
                        "    return result\n"
                    ),
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        "payload = [\n"
                        f"    {{'name': 'ok', {field!r}: '3'}},\n"
                        f"    {{'name': 'bad', {field!r}: 'x'}},\n"
                        f"    {{'name': 'zero', {field!r}: '0'}},\n"
                        "    {'name': 'missing'},\n"
                        "]\n"
                        f"assert {symbol}(payload) == ['ok=3']\n"
                    ),
                },
            )
        )
    return specs


def make_data_cli_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    cases = [
        ("parse_flags", "--name=Ada --count=2", "{'name': 'Ada', 'count': '2'}"),
        ("parse_env_line", "PORT=3000", "('PORT', '3000')"),
        ("parse_csv_numbers", "1, 2, bad, 3", "[1, 2, 3]"),
        ("parse_range", "3..7", "(3, 7)"),
        ("parse_header", "Content-Type: text/plain", "('Content-Type', 'text/plain')"),
        ("parse_tags", "a, b, a", "['a', 'b']"),
    ]
    for i in range(count):
        symbol, good_input, expected = cases[i % len(cases)]
        module = f"cli_parse_{i+1:02d}.py"
        test = f"test_cli_parse_{i+1:02d}.py"
        specs.append(
            TaskSpec(
                stratum="data_cli_parsing",
                slug=f"{symbol}_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Implement {module} {symbol}(text) for the documented CLI/data parsing behavior.",
                expected_behavior=(
                    f"{symbol}({good_input!r}) must return {expected}; malformed input must return None or an empty collection as tested."
                ),
                scope=f"Only edit {module} and {test}; use Python standard library only.",
                pre_files={
                    module: f"def {symbol}(text):\n    return text\n",
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}({good_input!r}) == {expected}\n"
                        f"assert {symbol}('') in (None, [], {{}}, '')\n"
                    ),
                },
            )
        )
    return specs


def make_config_proxy_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    options = [
        ("base_url", "https://api.example/v1", "chat/completions"),
        ("model_alias", "skillclaw-model", "qwen2.5-72b-instruct"),
        ("timeout", "30", "60"),
        ("api_path", "/v1", "/models"),
        ("group_id", "real pilot", "real_pilot"),
        ("provider_name", "dashscope", "dashscope"),
    ]
    for i in range(count):
        key, default, override = options[i % len(options)]
        module = f"proxy_config_{i+1:02d}.py"
        test = f"test_proxy_config_{i+1:02d}.py"
        symbol = f"resolve_{key}"
        specs.append(
            TaskSpec(
                stratum="config_integration_proxy",
                slug=f"{key}_proxy_config_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=(
                    f"Fix {module} {symbol}(config) so proxy configuration values are normalized "
                    "and safe defaults are used when values are missing or blank."
                ),
                expected_behavior=(
                    f"Missing or blank {key} returns {default!r}; explicit value {override!r} is preserved or normalized as tested."
                ),
                scope=f"Only edit {module} and {test}; do not touch SkillClaw runtime configuration.",
                pre_files={
                    module: (
                        f"def {symbol}(config):\n"
                        f"    return config.get('{key}')\n"
                    ),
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


def make_failure_recovery_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    failures = [
        ("json_safe", "load_json_list", "missing file or bad JSON"),
        ("int_safe", "parse_positive_int", "blank, bad, zero, or negative integer"),
        ("csv_safe", "read_required_column", "missing file or missing column"),
        ("path_safe", "safe_basename", "None or path traversal input"),
        ("ratio_safe", "safe_ratio", "division by zero or bad values"),
    ]
    for i in range(count):
        slug, symbol, failure = failures[i % len(failures)]
        module = f"recover_{slug}_{i+1:02d}.py"
        test = f"test_recover_{slug}_{i+1:02d}.py"
        specs.append(
            TaskSpec(
                stratum="failure_recovery_or_tool_error",
                slug=f"{slug}_failure_recovery_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Fix {module} {symbol}(value) so it recovers from {failure} without raising.",
                expected_behavior=f"{symbol} must return a safe default for {failure} and still handle the valid case.",
                scope=f"Only edit {module} and {test}; keep the recovery behavior explicit and tested.",
                pre_files={
                    module: (
                        f"def {symbol}(value):\n"
                        "    return int(value)\n"
                    ),
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}('5') in (5, ['5'], '5')\n"
                        f"assert {symbol}('') in (0, [], '', None)\n"
                        f"assert {symbol}(None) in (0, [], '', None)\n"
                    ),
                },
            )
        )
    return specs


def make_bugfix_specs(count: int) -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    bugs = [
        ("unique_order", "unique_items", "return sorted(set(items))", "['b', 'a', 'b']", "['b', 'a']"),
        ("copy_merge", "merge_dicts", "left.update(right); return left", "{'a': 1}", "{'a': 1, 'b': 2}"),
        ("trim_lines", "clean_lines", "return text.split('\\n')", "' a \\n\\n b '", "['a', 'b']"),
        ("clamp_value", "clamp", "return value", "15", "10"),
    ]
    for i in range(count):
        slug, symbol, body, good_input, expected = bugs[i % len(bugs)]
        module = f"bugfix_{slug}_{i+1:02d}.py"
        test = f"test_bugfix_{slug}_{i+1:02d}.py"
        specs.append(
            TaskSpec(
                stratum="bugfix_existing_tests",
                slug=f"{slug}_{i+1:02d}",
                module=module,
                test=test,
                symbol=symbol,
                spec=f"Fix the existing failing tests for {module} {symbol}; preserve the intended public API.",
                expected_behavior=f"{symbol}({good_input}) must return {expected} and the existing test file must pass.",
                scope=f"Only edit {module} and {test}; keep the bugfix minimal.",
                pre_files={
                    module: f"def {symbol}(value, right=None):\n    {body}\n",
                    test: (
                        f"from {module[:-3]} import {symbol}\n\n"
                        f"assert {symbol}({good_input}) == {expected}\n"
                    ),
                },
            )
        )
    return specs


def build_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    specs.extend(make_refactor_specs(EXPECTED_STRATUM_COUNTS["refactor_with_tests"]))
    specs.extend(make_multi_file_specs(EXPECTED_STRATUM_COUNTS["multi_file_feature"]))
    specs.extend(make_integration_debug_specs(EXPECTED_STRATUM_COUNTS["integration_debug"]))
    specs.extend(make_data_cli_specs(EXPECTED_STRATUM_COUNTS["data_cli_parsing"]))
    specs.extend(make_config_proxy_specs(EXPECTED_STRATUM_COUNTS["config_integration_proxy"]))
    specs.extend(make_failure_recovery_specs(EXPECTED_STRATUM_COUNTS["failure_recovery_or_tool_error"]))
    specs.extend(make_bugfix_specs(EXPECTED_STRATUM_COUNTS["bugfix_existing_tests"]))
    return specs


def build_prompt(record: dict[str, Any]) -> str:
    changed_files = [record["module"], *record.get("extra_changed_files", []), record["test"]]
    evidence = record["evidence_requirements"]
    return (
        f"SkillClaw realpilot150 concise v4 {record['run_id']} {record['task_id']} "
        f"stratum={record['stratum']} prompt_version={PROMPT_VERSION}. Work only in {record['workdir']}. "
        "Do not modify Hermes skills or SkillClaw skills. Do not ask questions. "
        "Do not create a venv. Do not install packages. Use only Python standard library and shell commands already available.\n\n"
        "Task:\n"
        f"1. {record['spec']}\n"
        f"2. Expected behavior or failure evidence: {record['expected_behavior']}\n"
        f"3. Bounded scope: {record['bounded_scope']}\n"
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
        task_id = f"concisev4_{index:03d}"
        workdir = f"/tmp/realpilot150_concise_{run_id}_{task_id}_{spec.slug}"
        verification_command = f"cd {workdir} && python3 {spec.test}"
        local_root = RECORDS_DIR / f"realpilot50_phaseA.{run_id}.local_roots" / task_id
        evidence = {
            "named_file": spec.module,
            "named_symbol": spec.symbol,
            "named_test_command": verification_command,
            "expected_behavior_or_failure": spec.expected_behavior,
            "bounded_scope": spec.scope,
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
            "bounded_scope": spec.scope,
            "prompt_version": PROMPT_VERSION,
            "evidence_requirements": evidence,
            "verification_command": verification_command,
            "sharing_group_id": f"realpilot150_concise_{run_id}_{task_id}",
            "sharing_local_root": str(local_root),
            "workdir": workdir,
            "pre_files": spec.pre_files,
            "extra_changed_files": list(spec.extra_changed_files),
        }
        record["prompt"] = build_prompt(record)
        records.append(record)
    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            records.append(record)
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
    require(len(records) == 150, f"record_count must be 150, got {len(records)}")
    stratum_counts = dict(sorted(Counter(str(r.get("stratum") or "") for r in records).items()))
    require(stratum_counts == EXPECTED_STRATUM_COUNTS, f"stratum_counts mismatch: {stratum_counts}")

    workdirs: list[str] = []
    groups: list[str] = []
    local_roots: list[str] = []
    pre_files_count = 0
    final_schema_ok = True
    evidence_requirements_ok = True
    prompt_version_ok = True
    verification_prompt_ok = True

    for idx, record in enumerate(records, start=1):
        task_id = str(record.get("task_id") or "")
        for field in REQUIRED_FIELDS:
            require(isinstance(record.get(field), str) and str(record.get(field)).strip(), f"{task_id}: missing {field}")
        require(task_id == f"concisev4_{idx:03d}", f"unexpected task order/id at {idx}: {task_id}")
        require(record["verification_command"] == f"cd {record['workdir']} && python3 {record['test']}", f"{task_id}: bad verification command")
        require(str(record["verification_command"]) in str(record["prompt"]), f"{task_id}: prompt missing exact verification command")
        verification_prompt_ok = verification_prompt_ok and str(record["verification_command"]) in str(record["prompt"])

        markers_ok = all(marker in str(record["prompt"]) for marker in FINAL_SCHEMA_MARKERS)
        final_schema_ok = final_schema_ok and markers_ok
        require(markers_ok, f"{task_id}: final response schema incomplete")
        require("outcome=success|partial|failed" not in str(record["prompt"]), f"{task_id}: invalid outcome schema")
        require(str(record["prompt"]).count("outcome=success|partial_success|failed_blocked") == 1, f"{task_id}: duplicate outcome schema")

        prompt_version_ok = prompt_version_ok and PROMPT_VERSION in str(record["prompt"])
        require(PROMPT_VERSION in str(record["prompt"]), f"{task_id}: prompt missing concise prompt version")

        evidence = record.get("evidence_requirements")
        required_evidence_keys = {
            "named_file",
            "named_symbol",
            "named_test_command",
            "expected_behavior_or_failure",
            "bounded_scope",
        }
        evidence_ok = isinstance(evidence, dict) and all(
            isinstance(evidence.get(key), str) and evidence.get(key).strip()
            for key in required_evidence_keys
        )
        evidence_requirements_ok = evidence_requirements_ok and evidence_ok
        require(evidence_ok, f"{task_id}: evidence_requirements incomplete")
        require(evidence["named_file"] == record["module"], f"{task_id}: evidence named_file mismatch")
        require(evidence["named_test_command"] == record["verification_command"], f"{task_id}: evidence test command mismatch")

        pre_files = record.get("pre_files")
        require(isinstance(pre_files, dict) and pre_files, f"{task_id}: pre_files missing")
        require(record["module"] in pre_files, f"{task_id}: pre_files missing module")
        require(record["test"] in pre_files, f"{task_id}: pre_files missing test")
        require(all(isinstance(value, str) and value.strip() for value in pre_files.values()), f"{task_id}: empty pre_files content")
        pre_files_count += 1

        workdirs.append(str(record["workdir"]))
        groups.append(str(record["sharing_group_id"]))
        local_roots.append(str(record["sharing_local_root"]))

    require(len(set(workdirs)) == 150, "workdir values are not unique")
    require(len(set(groups)) == 150, "sharing_group_id values are not unique")
    require(len(set(local_roots)) == 150, "sharing_local_root values are not unique")

    return {
        "sanity_check": "pass",
        "record_count": len(records),
        "stratum_counts": stratum_counts,
        "pre_files_count": pre_files_count,
        "final_schema_ok": final_schema_ok,
        "evidence_requirements_ok": evidence_requirements_ok,
        "prompt_version_ok": prompt_version_ok,
        "verification_prompt_ok": verification_prompt_ok,
        "unique_workdir_count": len(set(workdirs)),
        "unique_group_id_count": len(set(groups)),
        "unique_local_root_count": len(set(local_roots)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--prompt-version", default=PROMPT_VERSION)
    parser.add_argument("--strata", default="")
    parser.add_argument("--require-evidence", default="")
    parser.add_argument("--check-only", action="store_true", help="Validate --output without writing.")
    return parser.parse_args()


def _parse_strata_arg(value: str) -> dict[str, int]:
    if not value:
        return dict(EXPECTED_STRATUM_COUNTS)
    parsed: dict[str, int] = {}
    for item in value.split(","):
        if not item.strip():
            continue
        key, raw_count = item.split("=", 1)
        parsed[key.strip()] = int(raw_count)
    return dict(sorted(parsed.items()))


def main() -> int:
    args = parse_args()
    output = args.output or default_manifest_path(args.run_id)
    expected_strata = _parse_strata_arg(args.strata)
    if args.count != 150:
        raise SystemExit(f"this generator is fixed to count=150 for v4; got {args.count}")
    if args.prompt_version != PROMPT_VERSION:
        raise SystemExit(f"unsupported prompt version: {args.prompt_version}")
    if expected_strata != EXPECTED_STRATUM_COUNTS:
        raise SystemExit(f"unexpected strata distribution: {expected_strata}")
    required_evidence = {item.strip() for item in args.require_evidence.split(",") if item.strip()}
    if required_evidence and required_evidence != {"file", "function", "test", "command", "failure"}:
        raise SystemExit(f"unexpected --require-evidence values: {sorted(required_evidence)}")

    if args.check_only:
        records = load_jsonl(output)
        summary = sanity_check(records)
        summary["manifest"] = str(output)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    records = build_records(args.run_id)
    summary = sanity_check(records)
    write_jsonl(output, records)
    summary["manifest"] = str(output)
    summary["run_id"] = args.run_id
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
