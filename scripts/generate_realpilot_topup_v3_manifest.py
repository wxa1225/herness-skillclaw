#!/usr/bin/env python3
"""Generate the low-cost realpilot60/62 top-up v3 task manifest.

The output is runner-compatible with scripts/run_realpilot_phaseA.py:
records/realpilot50_phaseA.<RUN_ID>.tasks.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS_DIR = REPO_ROOT / "records"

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
EXPECTED_STRATUM_COUNTS = {
    "bugfix_existing_tests": 4,
    "config_integration_proxy": 3,
    "data_cli_parsing": 5,
    "failure_recovery_or_tool_error": 8,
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


TASK_TEMPLATES: list[dict[str, Any]] = [
    {
        "task_id": "topupv3_001",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "safe_int_env_default",
        "module": "env_int.py",
        "test": "test_env_int.py",
        "spec": "Fix env_int.py parse_env_int(name, default) so missing, blank, invalid, or non-positive values return default.",
        "coverage": "missing, blank, invalid, negative, and valid integer values",
        "pre_files": {
            "env_int.py": "def parse_env_int(name, default):\n    import os\n    return int(os.environ.get(name, default))\n",
            "test_env_int.py": "import os\nfrom env_int import parse_env_int\n\nos.environ.pop('PORT', None)\nassert parse_env_int('PORT', 8080) == 8080\nos.environ['PORT'] = ''\nassert parse_env_int('PORT', 8080) == 8080\nos.environ['PORT'] = 'bad'\nassert parse_env_int('PORT', 8080) == 8080\nos.environ['PORT'] = '-1'\nassert parse_env_int('PORT', 8080) == 8080\nos.environ['PORT'] = '9000'\nassert parse_env_int('PORT', 8080) == 9000\n",
        },
    },
    {
        "task_id": "topupv3_002",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "json_list_recover_empty",
        "module": "loader.py",
        "test": "test_loader.py",
        "spec": "Fix loader.py load_items(path) so missing file, bad JSON, or non-list JSON returns an empty list.",
        "coverage": "missing file, malformed JSON, JSON object, and JSON list",
        "pre_files": {
            "loader.py": "import json\n\ndef load_items(path):\n    return json.loads(open(path, encoding='utf-8').read())\n",
            "test_loader.py": "from pathlib import Path\nfrom loader import load_items\n\nassert load_items('missing.json') == []\nPath('bad.json').write_text('{bad', encoding='utf-8')\nassert load_items('bad.json') == []\nPath('obj.json').write_text('{\"a\": 1}', encoding='utf-8')\nassert load_items('obj.json') == []\nPath('list.json').write_text('[1, 2]', encoding='utf-8')\nassert load_items('list.json') == [1, 2]\n",
        },
    },
    {
        "task_id": "topupv3_003",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "retry_after_parse_safe",
        "module": "retry.py",
        "test": "test_retry.py",
        "spec": "Fix retry.py parse_retry_after(value, default=1) so invalid, empty, None, or negative values return default.",
        "coverage": "valid integer string, empty string, None, negative string, and invalid string",
        "pre_files": {
            "retry.py": "def parse_retry_after(value, default=1):\n    return int(value)\n",
            "test_retry.py": "from retry import parse_retry_after\n\nassert parse_retry_after('5') == 5\nassert parse_retry_after('') == 1\nassert parse_retry_after(None) == 1\nassert parse_retry_after('-2') == 1\nassert parse_retry_after('bad') == 1\n",
        },
    },
    {
        "task_id": "topupv3_004",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "csv_missing_column_recover",
        "module": "csv_loader.py",
        "test": "test_csv_loader.py",
        "spec": "Fix csv_loader.py read_names(path) so missing file or missing name column returns an empty list.",
        "coverage": "missing file, CSV without name column, and CSV with name values",
        "pre_files": {
            "csv_loader.py": "import csv\n\ndef read_names(path):\n    with open(path, newline='', encoding='utf-8') as fh:\n        return [row['name'] for row in csv.DictReader(fh)]\n",
            "test_csv_loader.py": "from pathlib import Path\nfrom csv_loader import read_names\n\nassert read_names('missing.csv') == []\nPath('users.csv').write_text('id\\n1\\n', encoding='utf-8')\nassert read_names('users.csv') == []\nPath('names.csv').write_text('name\\nAda\\nBob\\n', encoding='utf-8')\nassert read_names('names.csv') == ['Ada', 'Bob']\n",
        },
    },
    {
        "task_id": "topupv3_005",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "timeout_config_fallback",
        "module": "config.py",
        "test": "test_config.py",
        "spec": "Fix config.py get_timeout(config, default=30) so bad types and non-positive values fall back to default.",
        "coverage": "missing timeout, valid string timeout, invalid string, zero, and negative value",
        "pre_files": {
            "config.py": "def get_timeout(config, default=30):\n    return int(config.get('timeout', default))\n",
            "test_config.py": "from config import get_timeout\n\nassert get_timeout({}, 30) == 30\nassert get_timeout({'timeout': '15'}, 30) == 15\nassert get_timeout({'timeout': 'bad'}, 30) == 30\nassert get_timeout({'timeout': 0}, 30) == 30\nassert get_timeout({'timeout': -3}, 30) == 30\n",
        },
    },
    {
        "task_id": "topupv3_006",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "safe_divide_zero",
        "module": "metrics.py",
        "test": "test_metrics.py",
        "spec": "Fix metrics.py ratio(done, total) so total <= 0 or bad values return 0.0.",
        "coverage": "normal ratio, zero total, bad numerator, and bad denominator",
        "pre_files": {
            "metrics.py": "def ratio(done, total):\n    return done / total\n",
            "test_metrics.py": "from metrics import ratio\n\nassert ratio(2, 4) == 0.5\nassert ratio(1, 0) == 0.0\nassert ratio('bad', 3) == 0.0\nassert ratio(1, 'bad') == 0.0\n",
        },
    },
    {
        "task_id": "topupv3_007",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "parse_bool_default",
        "module": "flags.py",
        "test": "test_flags.py",
        "spec": "Fix flags.py parse_bool(value, default=False) so known true/false strings are parsed and unknown strings return default.",
        "coverage": "true strings, false strings, unknown string, and None default",
        "pre_files": {
            "flags.py": "def parse_bool(value, default=False):\n    return bool(value)\n",
            "test_flags.py": "from flags import parse_bool\n\nassert parse_bool('true') is True\nassert parse_bool('yes') is True\nassert parse_bool('0') is False\nassert parse_bool('false') is False\nassert parse_bool('maybe', default=True) is True\nassert parse_bool(None, default=False) is False\n",
        },
    },
    {
        "task_id": "topupv3_008",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_bad_lines",
        "module": "lines.py",
        "test": "test_lines.py",
        "spec": "Fix lines.py parse_kv_lines(text) so malformed lines are skipped instead of raising.",
        "coverage": "valid lines, malformed line skipped, and empty input",
        "pre_files": {
            "lines.py": "def parse_kv_lines(text):\n    result = {}\n    for line in text.splitlines():\n        key, value = line.split('=')\n        result[key.strip()] = value.strip()\n    return result\n",
            "test_lines.py": "from lines import parse_kv_lines\n\nassert parse_kv_lines('a=1\\nb=2') == {'a': '1', 'b': '2'}\nassert parse_kv_lines('a=1\\nbad\\nc=3') == {'a': '1', 'c': '3'}\nassert parse_kv_lines('') == {}\n",
        },
    },
    {
        "task_id": "topupv3_009",
        "stratum": "data_cli_parsing",
        "slug": "parse_key_value_args",
        "module": "cli.py",
        "test": "test_cli.py",
        "spec": "Fix cli.py parse_args(argv) to parse --key=value pairs, strip the leading dashes, and ignore malformed args.",
        "coverage": "two valid args and one malformed arg skipped",
        "pre_files": {
            "cli.py": "def parse_args(argv):\n    return dict(arg.split('=') for arg in argv)\n",
            "test_cli.py": "from cli import parse_args\n\nassert parse_args(['--host=127.0.0.1', '--port=3000']) == {'host': '127.0.0.1', 'port': '3000'}\nassert parse_args(['bad', '--x=1']) == {'x': '1'}\n",
        },
    },
    {
        "task_id": "topupv3_010",
        "stratum": "data_cli_parsing",
        "slug": "parse_csv_row",
        "module": "rowparse.py",
        "test": "test_rowparse.py",
        "spec": "Fix rowparse.py parse_row(line) to trim whitespace around fields while preserving an empty final field.",
        "coverage": "plain row, whitespace around fields, and empty final field",
        "pre_files": {
            "rowparse.py": "def parse_row(line):\n    return line.strip().split(',')\n",
            "test_rowparse.py": "from rowparse import parse_row\n\nassert parse_row('a,b,c') == ['a', 'b', 'c']\nassert parse_row(' a, b ,c ') == ['a', 'b', 'c']\nassert parse_row('a,b,') == ['a', 'b', '']\n",
        },
    },
    {
        "task_id": "topupv3_011",
        "stratum": "data_cli_parsing",
        "slug": "parse_port_list",
        "module": "ports.py",
        "test": "test_ports.py",
        "spec": "Fix ports.py parse_ports(text) to parse comma-separated positive integers and skip invalid tokens.",
        "coverage": "valid ports, invalid tokens, non-positive values, and empty input",
        "pre_files": {
            "ports.py": "def parse_ports(text):\n    return [int(part) for part in text.split(',')]\n",
            "test_ports.py": "from ports import parse_ports\n\nassert parse_ports('80,443') == [80, 443]\nassert parse_ports('80,bad,-1,0,8080') == [80, 8080]\nassert parse_ports('') == []\n",
        },
    },
    {
        "task_id": "topupv3_012",
        "stratum": "data_cli_parsing",
        "slug": "parse_size_suffix",
        "module": "sizes.py",
        "test": "test_sizes.py",
        "spec": "Fix sizes.py parse_size(text) to parse plain integers plus K and M suffixes, returning 0 for invalid values.",
        "coverage": "plain integer, K suffix, M suffix, and invalid string",
        "pre_files": {
            "sizes.py": "def parse_size(text):\n    return int(text)\n",
            "test_sizes.py": "from sizes import parse_size\n\nassert parse_size('10') == 10\nassert parse_size('10K') == 10240\nassert parse_size('2M') == 2097152\nassert parse_size('bad') == 0\n",
        },
    },
    {
        "task_id": "topupv3_013",
        "stratum": "data_cli_parsing",
        "slug": "parse_dotenv_line",
        "module": "dotenv.py",
        "test": "test_dotenv.py",
        "spec": "Fix dotenv.py parse_line(line) to parse KEY=value, trim whitespace, and ignore comments or blanks.",
        "coverage": "plain assignment, whitespace assignment, comment, and blank line",
        "pre_files": {
            "dotenv.py": "def parse_line(line):\n    key, value = line.split('=')\n    return key, value\n",
            "test_dotenv.py": "from dotenv import parse_line\n\nassert parse_line('A=1') == ('A', '1')\nassert parse_line(' A = hello ') == ('A', 'hello')\nassert parse_line('# comment') is None\nassert parse_line('') is None\n",
        },
    },
    {
        "task_id": "topupv3_014",
        "stratum": "bugfix_existing_tests",
        "slug": "merge_dict_copy",
        "module": "merge.py",
        "test": "test_merge.py",
        "spec": "Fix merge.py merge_defaults(defaults, overrides) so it returns a merged dict without mutating inputs.",
        "coverage": "merged output and original defaults unchanged",
        "pre_files": {
            "merge.py": "def merge_defaults(defaults, overrides):\n    defaults.update(overrides)\n    return defaults\n",
            "test_merge.py": "from merge import merge_defaults\n\nbase = {'a': 1}\nout = merge_defaults(base, {'b': 2})\nassert out == {'a': 1, 'b': 2}\nassert base == {'a': 1}\n",
        },
    },
    {
        "task_id": "topupv3_015",
        "stratum": "bugfix_existing_tests",
        "slug": "normalize_path_slashes",
        "module": "paths.py",
        "test": "test_paths.py",
        "spec": "Fix paths.py normalize_path(path) to collapse repeated slashes while preserving a leading slash.",
        "coverage": "absolute path, relative path, and slash root",
        "pre_files": {
            "paths.py": "def normalize_path(path):\n    return path.replace('//', '/')\n",
            "test_paths.py": "from paths import normalize_path\n\nassert normalize_path('/a//b///c') == '/a/b/c'\nassert normalize_path('a//b') == 'a/b'\nassert normalize_path('/') == '/'\n",
        },
    },
    {
        "task_id": "topupv3_016",
        "stratum": "bugfix_existing_tests",
        "slug": "redact_token_case_insensitive",
        "module": "redact.py",
        "test": "test_redact.py",
        "spec": "Fix redact.py redact_headers(headers) so sensitive header keys are matched case-insensitively.",
        "coverage": "Authorization, x-api-key, and safe header preservation",
        "pre_files": {
            "redact.py": "def redact_headers(headers):\n    return {key: ('<redacted>' if key in {'authorization', 'x-api-key'} else value) for key, value in headers.items()}\n",
            "test_redact.py": "from redact import redact_headers\n\nassert redact_headers({'Authorization': 'secret'}) == {'Authorization': '<redacted>'}\nassert redact_headers({'x-api-key': 'secret'}) == {'x-api-key': '<redacted>'}\nassert redact_headers({'Content-Type': 'json'}) == {'Content-Type': 'json'}\n",
        },
    },
    {
        "task_id": "topupv3_017",
        "stratum": "bugfix_existing_tests",
        "slug": "unique_preserve_order",
        "module": "unique.py",
        "test": "test_unique.py",
        "spec": "Fix unique.py unique_items(items) so duplicates are removed while preserving first-seen order.",
        "coverage": "ordered duplicate input and empty input",
        "pre_files": {
            "unique.py": "def unique_items(items):\n    return sorted(set(items))\n",
            "test_unique.py": "from unique import unique_items\n\nassert unique_items(['b', 'a', 'b', 'c']) == ['b', 'a', 'c']\nassert unique_items([]) == []\n",
        },
    },
    {
        "task_id": "topupv3_018",
        "stratum": "config_integration_proxy",
        "slug": "proxy_url_join",
        "module": "proxy.py",
        "test": "test_proxy.py",
        "spec": "Fix proxy.py join_base_url(base, path) to avoid duplicate or missing slashes between base URL and path.",
        "coverage": "base without slash and base/path with extra slashes",
        "pre_files": {
            "proxy.py": "def join_base_url(base, path):\n    return base + '/' + path\n",
            "test_proxy.py": "from proxy import join_base_url\n\nassert join_base_url('http://x/v1', 'chat') == 'http://x/v1/chat'\nassert join_base_url('http://x/v1/', '/models') == 'http://x/v1/models'\n",
        },
    },
    {
        "task_id": "topupv3_019",
        "stratum": "config_integration_proxy",
        "slug": "model_alias_default",
        "module": "models.py",
        "test": "test_models.py",
        "spec": "Fix models.py resolve_model(config) so missing or empty model falls back to skillclaw-model.",
        "coverage": "missing model, empty model, and custom model",
        "pre_files": {
            "models.py": "def resolve_model(config):\n    return config.get('model')\n",
            "test_models.py": "from models import resolve_model\n\nassert resolve_model({}) == 'skillclaw-model'\nassert resolve_model({'model': ''}) == 'skillclaw-model'\nassert resolve_model({'model': 'custom'}) == 'custom'\n",
        },
    },
    {
        "task_id": "topupv3_020",
        "stratum": "config_integration_proxy",
        "slug": "group_id_sanitize",
        "module": "sharing.py",
        "test": "test_sharing.py",
        "spec": "Fix sharing.py sanitize_group_id(value) to replace whitespace and slashes with underscores and collapse repeats.",
        "coverage": "already clean value, spaces and slash, surrounding whitespace, and tab",
        "pre_files": {
            "sharing.py": "def sanitize_group_id(value):\n    return value.strip()\n",
            "test_sharing.py": "from sharing import sanitize_group_id\n\nassert sanitize_group_id('abc') == 'abc'\nassert sanitize_group_id('a b/c') == 'a_b_c'\nassert sanitize_group_id('  a\\tb  ') == 'a_b'\n",
        },
    },
]


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_manifest_path(run_id: str) -> Path:
    return RECORDS_DIR / f"realpilot50_phaseA.{run_id}.tasks.jsonl"


def build_prompt(task: dict[str, Any], run_id: str, workdir: str, verification_command: str) -> str:
    return (
        f"SkillClaw realpilot60 top-up v3 {run_id} {task['task_id']} "
        f"stratum={task['stratum']}. Work only in {workdir}. "
        "Do not modify Hermes skills or SkillClaw skills. Do not ask questions. "
        "Do not create a venv. Do not install packages. Use only Python standard "
        "library and shell commands already available.\n\n"
        "Task:\n"
        f"1. {task['spec']}\n"
        f"2. Keep the fix limited to {task['module']} and {task['test']}. "
        f"Cover {task['coverage']}.\n"
        f"3. Run exactly: {verification_command}\n"
        "4. Fix until verification passes.\n\n"
        "Mandatory final response:\n"
        "After final verification, final assistant response must be exactly these 5 lines and nothing else.\n"
        "If you include any extra text, the task is considered failed.\n"
        "outcome=success|partial_success|failed_blocked\n"
        f"files_changed={task['module']},{task['test']}\n"
        f"verification_commands={verification_command}\n"
        "verification_stdout_stderr=<short final stdout/stderr or exit status>\n"
        "blockers=none|<blocker>"
    )


def build_records(run_id: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, template in enumerate(TASK_TEMPLATES, start=1):
        task = dict(template)
        workdir = f"/tmp/realpilot60_topupv3_{run_id}_{task['task_id']}_{task['slug']}"
        verification_command = f"cd {workdir} && python3 {task['test']}"
        task.update(
            {
                "run_id": run_id,
                "task_no": idx,
                "sharing_group_id": f"realpilot60_topupv3_{run_id}_{task['task_id']}",
                "sharing_local_root": str(
                    Path("records") / f"realpilot50_phaseA.{run_id}.local_roots" / task["task_id"]
                ),
                "workdir": workdir,
                "verification_command": verification_command,
                "prompt": build_prompt(task, run_id, workdir, verification_command),
            }
        )
        records.append(task)
    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: record must be an object")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]], *, force: bool = False) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sanity_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    require(len(records) == 20, f"expected 20 records, got {len(records)}")

    task_ids: list[str] = []
    workdirs: list[str] = []
    sharing_group_ids: list[str] = []
    sharing_local_roots: list[str] = []
    pre_files_count = 0
    final_schema_ok = True

    for idx, record in enumerate(records, start=1):
        task_id = str(record.get("task_id", ""))
        task_ids.append(task_id)
        for field in REQUIRED_FIELDS:
            value = record.get(field)
            require(isinstance(value, str) and value.strip(), f"{task_id or idx}: missing {field}")

        expected_task_id = f"topupv3_{idx:03d}"
        require(task_id == expected_task_id, f"record {idx}: expected {expected_task_id}, got {task_id}")
        require(record["verification_command"] == f"cd {record['workdir']} && python3 {record['test']}", f"{task_id}: bad verification command")

        prompt = str(record["prompt"])
        marker_ok = all(marker in prompt for marker in FINAL_SCHEMA_MARKERS)
        final_schema_ok = final_schema_ok and marker_ok
        require(marker_ok, f"{task_id}: missing mandatory final schema")
        require(prompt.count("outcome=success|partial_success|failed_blocked") == 1, f"{task_id}: duplicate outcome schema")
        require("outcome=success|partial|failed" not in prompt, f"{task_id}: invalid outcome schema")

        pre_files = record.get("pre_files")
        require(isinstance(pre_files, dict), f"{task_id}: pre_files must exist")
        require(set(pre_files) == {record["module"], record["test"]}, f"{task_id}: pre_files must contain module and test")
        require(all(isinstance(value, str) and value.strip() for value in pre_files.values()), f"{task_id}: empty pre_files content")
        pre_files_count += 1

        workdirs.append(str(record["workdir"]))
        sharing_group_ids.append(str(record["sharing_group_id"]))
        sharing_local_roots.append(str(record["sharing_local_root"]))

    stratum_counts = dict(sorted(Counter(str(record["stratum"]) for record in records).items()))
    require(stratum_counts == EXPECTED_STRATUM_COUNTS, f"unexpected stratum counts: {stratum_counts}")
    require(len(set(task_ids)) == len(task_ids), "task_id values must be unique")
    require(len(set(workdirs)) == len(workdirs), "workdir values must be unique")
    require(len(set(sharing_group_ids)) == len(sharing_group_ids), "sharing_group_id values must be unique")
    require(len(set(sharing_local_roots)) == len(sharing_local_roots), "sharing_local_root values must be unique")

    return {
        "sanity_check": "pass",
        "record_count": len(records),
        "stratum_counts": stratum_counts,
        "pre_files_count": pre_files_count,
        "final_schema_ok": final_schema_ok,
        "unique_workdir_count": len(set(workdirs)),
        "unique_group_id_count": len(set(sharing_group_ids)),
        "unique_local_root_count": len(set(sharing_local_roots)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None, help="Run id for generated manifest; defaults to current UTC timestamp.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSONL path; defaults to records/realpilot50_phaseA.<RUN_ID>.tasks.jsonl.")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing output manifest.")
    parser.add_argument("--check-only", type=Path, default=None, help="Only sanity-check an existing JSONL manifest.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check_only:
        records = load_jsonl(args.check_only)
        summary = sanity_check(records)
        summary["manifest"] = str(args.check_only)
        print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
        return 0

    run_id = args.run_id or utc_run_id()
    output = args.output or default_manifest_path(run_id)
    records = build_records(run_id)
    summary = sanity_check(records)
    write_jsonl(output, records, force=args.force)
    summary["run_id"] = run_id
    summary["manifest"] = str(output)
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
