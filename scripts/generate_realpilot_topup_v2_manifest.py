#!/usr/bin/env python3
"""Generate the low-cost realpilot50 top-up v2 task manifest.

The output is a runner-compatible JSONL manifest:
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
ALLOWED_PRE_FILE_TASK_IDS = {f"topupv2_{idx:03d}" for idx in range(13, 21)}
FINAL_SCHEMA_MARKERS = (
    "outcome=success|partial_success|failed_blocked",
    "files_changed=",
    "verification_commands=",
    "verification_stdout_stderr=",
    "blockers=none|<blocker>",
)
EXTRA_TEXT_FAILURE_SENTENCE = "If you include any extra text, the task is considered failed."


TASK_TEMPLATES: list[dict[str, Any]] = [
    {
        "task_id": "topupv2_001",
        "stratum": "config_integration_proxy",
        "slug": "config_env_expand_basic",
        "module": "expand.py",
        "test": "test_expand.py",
        "spec": "Implement expand_env(value, env) replacing ${NAME} placeholders in strings from env and raising KeyError for missing variables.",
        "coverage": "single variable, multiple variables, no variable, missing variable, adjacent text",
    },
    {
        "task_id": "topupv2_002",
        "stratum": "config_integration_proxy",
        "slug": "sharing_group_validate_basic",
        "module": "sharing.py",
        "test": "test_sharing.py",
        "spec": "Implement validate_group_id(group_id) allowing letters, digits, underscore, dash, and dot only; reject empty, whitespace, slash, and path-like values.",
        "coverage": "valid ids, empty id, slash, spaces, dot/dash/underscore",
    },
    {
        "task_id": "topupv2_003",
        "stratum": "config_integration_proxy",
        "slug": "normalize_timeout_config",
        "module": "timeouts.py",
        "test": "test_timeouts.py",
        "spec": "Implement normalize_timeout(config, default=30) reading timeout_seconds, accepting positive int or numeric string, and rejecting zero, negative, and non-numeric values.",
        "coverage": "default, int, numeric string, zero invalid, negative invalid, non-numeric invalid",
    },
    {
        "task_id": "topupv2_004",
        "stratum": "config_integration_proxy",
        "slug": "base_url_join_basic",
        "module": "urls.py",
        "test": "test_urls.py",
        "spec": "Implement join_base_url(base_url, path) joining without duplicate slashes and preserving http or https scheme; reject unsupported schemes with ValueError.",
        "coverage": "base with slash, base without slash, path with slash, empty path, invalid scheme",
    },
    {
        "task_id": "topupv2_005",
        "stratum": "config_integration_proxy",
        "slug": "route_priority_simple",
        "module": "routing.py",
        "test": "test_routing.py",
        "spec": "Implement choose_route(routes, model) selecting the first enabled route whose models contains model or '*', raising LookupError if none match.",
        "coverage": "specific route, wildcard route, disabled route ignored, order priority, no match",
    },
    {
        "task_id": "topupv2_006",
        "stratum": "config_integration_proxy",
        "slug": "proxy_header_redact_basic",
        "module": "redact.py",
        "test": "test_redact.py",
        "spec": "Implement redact_headers(headers) returning a new dict that replaces authorization, api-key, and token header values with '<redacted>' case-insensitively.",
        "coverage": "Authorization, X-API-KEY, Token, safe header preserved, input immutability",
    },
    {
        "task_id": "topupv2_007",
        "stratum": "config_integration_proxy",
        "slug": "config_diff_flat",
        "module": "config_diff.py",
        "test": "test_config_diff.py",
        "spec": "Implement diff_keys(old, new) returning added, removed, and changed top-level key lists sorted alphabetically.",
        "coverage": "added, removed, changed, unchanged, deterministic sorting",
    },
    {
        "task_id": "topupv2_008",
        "stratum": "config_integration_proxy",
        "slug": "provider_model_alias",
        "module": "model_map.py",
        "test": "test_model_map.py",
        "spec": "Implement resolve_model(config, requested) mapping aliases through config['models'] and returning provider, model, and base_url fields; raise KeyError for unknown aliases.",
        "coverage": "known alias, direct model entry, unknown alias, preserved provider/base_url",
    },
    {
        "task_id": "topupv2_009",
        "stratum": "config_integration_proxy",
        "slug": "model_capabilities_basic",
        "module": "capabilities.py",
        "test": "test_capabilities.py",
        "spec": "Implement supports(config, model, capability) returning bool from config['capabilities'][model] and wildcard '*' defaults.",
        "coverage": "model-specific support, wildcard support, missing capability false, missing model false, empty config",
    },
    {
        "task_id": "topupv2_010",
        "stratum": "config_integration_proxy",
        "slug": "proxy_health_summary_basic",
        "module": "health.py",
        "test": "test_health.py",
        "spec": "Implement summarize_health(payload) returning 'ok', 'degraded', or 'down' based on payload ok flag and upstream status values.",
        "coverage": "fully ok, upstream degraded, ok false, missing upstreams, unknown statuses",
    },
    {
        "task_id": "topupv2_011",
        "stratum": "config_integration_proxy",
        "slug": "sharing_local_root_check",
        "module": "local_root.py",
        "test": "test_local_root.py",
        "spec": "Implement validate_local_root(path) rejecting empty strings, relative paths, and paths containing '..'; accept absolute normalized paths.",
        "coverage": "absolute path valid, empty invalid, relative invalid, parent traversal invalid, slash root valid",
    },
    {
        "task_id": "topupv2_012",
        "stratum": "config_integration_proxy",
        "slug": "request_option_merge",
        "module": "request_opts.py",
        "test": "test_request_opts.py",
        "spec": "Implement merge_request_options(base, override) returning a new dict with override values applied and None values ignored.",
        "coverage": "replace existing key, add new key, None ignored, flat dicts, input immutability",
    },
    {
        "task_id": "topupv2_013",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_bad_json_default_small",
        "module": "loader.py",
        "test": "test_loader.py",
        "spec": "Fix loader.py so load_config(path, defaults=None) raises ValueError with the path for invalid JSON, merges valid JSON over defaults, and does not mutate defaults.",
        "coverage": "valid JSON with defaults, invalid JSON ValueError, missing defaults, default immutability",
        "pre_files": {
            "loader.py": "import json\n\ndef load_config(path, defaults=None):\n    try:\n        data = json.loads(open(path, encoding='utf-8').read())\n    except json.JSONDecodeError as exc:\n        raise ValueError(path) from exc\n    result = defaults or {}\n    result.update(data)\n    return result\n",
            "test_loader.py": "from pathlib import Path\nfrom loader import load_config\n\nPath('valid.json').write_text('{\"b\": 2}', encoding='utf-8')\ndefaults = {'a': 1}\nassert load_config('valid.json', defaults) == {'a': 1, 'b': 2}\nassert defaults == {'a': 1}\nPath('bad.json').write_text('{bad', encoding='utf-8')\ntry:\n    load_config('bad.json')\nexcept ValueError as exc:\n    assert 'bad.json' in str(exc)\nelse:\n    raise AssertionError('expected ValueError')\n",
        },
    },
    {
        "task_id": "topupv2_014",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_missing_role_default",
        "module": "main.py",
        "test": "test_main.py",
        "spec": "Fix describe_user(user) so it returns '<name> (<role>)' with default role 'user'.",
        "coverage": "normal role, missing role default, missing name KeyError",
        "pre_files": {
            "main.py": "def describe_user(user):\n    return f\"{user['name']} ({user['role']})\"\n",
            "test_main.py": "from main import describe_user\n\nassert describe_user({'name': 'Ada', 'role': 'admin'}) == 'Ada (admin)'\nassert describe_user({'name': 'Bob'}) == 'Bob (user)'\ntry:\n    describe_user({})\nexcept KeyError:\n    pass\nelse:\n    raise AssertionError('expected KeyError')\n",
        },
    },
    {
        "task_id": "topupv2_015",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_cli_return_value",
        "module": "cli_app.py",
        "test": "test_cli_app.py",
        "spec": "Fix cli_app.py so parse_args(argv) returns a greeting string for --name NAME and optional --upper flag instead of printing on success.",
        "coverage": "normal greeting, upper flag, missing name SystemExit, unknown args SystemExit",
        "pre_files": {
            "cli_app.py": "import argparse\n\ndef parse_args(argv):\n    parser = argparse.ArgumentParser()\n    parser.add_argument('--name', required=True)\n    parser.add_argument('--upper', action='store_true')\n    ns = parser.parse_args(argv)\n    msg = 'hello ' + ns.name\n    if ns.upper:\n        msg = msg.upper()\n    print(msg)\n",
            "test_cli_app.py": "from cli_app import parse_args\n\nassert parse_args(['--name', 'Ada']) == 'hello Ada'\nassert parse_args(['--name', 'Ada', '--upper']) == 'HELLO ADA'\nfor argv in [[], ['--name', 'Ada', '--bad']]:\n    try:\n        parse_args(argv)\n    except SystemExit:\n        pass\n    else:\n        raise AssertionError(argv)\n",
        },
    },
    {
        "task_id": "topupv2_016",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_retry_after_failure",
        "module": "fetcher.py",
        "test": "test_fetcher.py",
        "spec": "Fix fetch_with_retry(call, attempts) so it retries up to attempts times, returns on success, re-raises the last exception on failure, and rejects attempts < 1.",
        "coverage": "success first try, success after one failure, exhausted retries raises, attempt count, invalid attempts",
        "pre_files": {
            "fetcher.py": "def fetch_with_retry(call, attempts):\n    if attempts < 1:\n        raise ValueError('attempts must be >= 1')\n    for _ in range(attempts):\n        return call()\n",
            "test_fetcher.py": "from fetcher import fetch_with_retry\n\nassert fetch_with_retry(lambda: 'ok', 1) == 'ok'\nstate = {'n': 0}\ndef flaky():\n    state['n'] += 1\n    if state['n'] < 2:\n        raise RuntimeError('boom')\n    return 'done'\nassert fetch_with_retry(flaky, 3) == 'done'\nassert state['n'] == 2\ntry:\n    fetch_with_retry(lambda: 'x', 0)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')\n",
        },
    },
    {
        "task_id": "topupv2_017",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_case_insensitive_sort",
        "module": "reader.py",
        "test": "test_reader.py",
        "spec": "Fix read_names(path) to read UTF-8 text, strip whitespace, skip blank lines, and return names sorted case-insensitively.",
        "coverage": "UTF-8 text, blank lines, whitespace strip, case-insensitive sorting, missing file propagation",
        "pre_files": {
            "reader.py": "def read_names(path):\n    with open(path, encoding='utf-8') as fh:\n        return sorted(line.strip() for line in fh if line.strip())\n",
            "test_reader.py": "from pathlib import Path\nfrom reader import read_names\n\nPath('names.txt').write_text('  Zoe\\n\\nada\\nEmile\\n', encoding='utf-8')\nassert read_names('names.txt') == ['ada', 'Emile', 'Zoe']\ntry:\n    read_names('missing.txt')\nexcept FileNotFoundError:\n    pass\nelse:\n    raise AssertionError('expected FileNotFoundError')\n",
        },
    },
    {
        "task_id": "topupv2_018",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_json_errors_line_number",
        "module": "json_errors.py",
        "test": "test_json_errors.py",
        "spec": "Fix parse_json_objects(lines) to return (objects, errors), skip blank lines, keep valid objects, and report malformed line numbers as 1-based without raising.",
        "coverage": "all valid, one malformed line, blank lines skipped, error line number 1-based",
        "pre_files": {
            "json_errors.py": "import json\n\ndef parse_json_objects(lines):\n    objects = []\n    errors = []\n    for line_no, line in enumerate(lines, start=1):\n        if not line.strip():\n            continue\n        try:\n            objects.append(json.loads(line))\n        except json.JSONDecodeError as exc:\n            errors.append({'line': line_no - 1, 'error': str(exc)})\n    return objects, errors\n",
            "test_json_errors.py": "from json_errors import parse_json_objects\n\nobjects, errors = parse_json_objects(['{\"a\": 1}', '', '{bad}', '{\"b\": 2}'])\nassert objects == [{'a': 1}, {'b': 2}]\nassert len(errors) == 1\nassert errors[0]['line'] == 3\nassert errors[0]['error']\n",
        },
    },
    {
        "task_id": "topupv2_019",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_percentile_max",
        "module": "calc.py",
        "test": "test_calc.py",
        "spec": "Fix percentile(values, pct) for 0, 50, and 100 on numeric input, rejecting empty values and invalid pct with ValueError.",
        "coverage": "median, min, max, unsorted input, empty input invalid, invalid percentile invalid",
        "pre_files": {
            "calc.py": "def percentile(values, pct):\n    if not values or pct < 0 or pct > 100:\n        raise ValueError('invalid percentile input')\n    return sorted(values)[int(len(values) * pct / 100)]\n",
            "test_calc.py": "from calc import percentile\n\nassert percentile([3, 1, 2], 0) == 1\nassert percentile([3, 1, 2], 50) == 2\nassert percentile([3, 1, 2], 100) == 3\nfor args in [([], 50), ([1], -1), ([1], 101)]:\n    try:\n        percentile(*args)\n    except ValueError:\n        pass\n    else:\n        raise AssertionError(args)\n",
        },
    },
    {
        "task_id": "topupv2_020",
        "stratum": "failure_recovery_or_tool_error",
        "slug": "recover_env_bool_case",
        "module": "env_bool.py",
        "test": "test_env_bool.py",
        "spec": "Fix parse_env_bool(value, default=None) so it accepts yes true 1 on and no false 0 off case-insensitively, returns default for None, and raises ValueError otherwise.",
        "coverage": "true variants, false variants, surrounding spaces, None default, invalid value",
        "pre_files": {
            "env_bool.py": "def parse_env_bool(value, default=None):\n    if value is None:\n        return default\n    value = str(value).strip()\n    if value in ('yes', 'true', '1', 'on'):\n        return True\n    if value in ('no', 'false', '0', 'off'):\n        return False\n    raise ValueError(value)\n",
            "test_env_bool.py": "from env_bool import parse_env_bool\n\nfor value in ['yes', 'TRUE', ' 1 ', 'On']:\n    assert parse_env_bool(value) is True\nfor value in ['no', 'FALSE', ' 0 ', 'Off']:\n    assert parse_env_bool(value) is False\nassert parse_env_bool(None, default=True) is True\ntry:\n    parse_env_bool('maybe')\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')\n",
        },
    },
]


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_manifest_path(run_id: str) -> Path:
    return RECORDS_DIR / f"realpilot50_phaseA.{run_id}.tasks.jsonl"


def build_prompt(task: dict[str, Any], run_id: str, workdir: str, verification_command: str) -> str:
    files_changed = f"{task['module']},{task['test']}"
    return (
        f"SkillClaw realpilot50 top-up v2 {run_id} {task['task_id']} "
        f"stratum={task['stratum']}. Work only in {workdir}. "
        "Do not modify Hermes skills or SkillClaw skills. Do not ask questions. "
        "Do not create a venv. Do not install packages. Use only Python standard "
        "library and shell commands already available.\n\n"
        "Task:\n"
        f"1. {task['spec']}\n"
        f"2. Create or update {task['test']} using only stdlib assert statements. "
        f"Cover {task['coverage']}.\n"
        f"3. Run exactly: {verification_command}\n"
        "4. Fix until verification passes.\n\n"
        "Mandatory final response:\n"
        "After the final verification tool result, your final assistant response "
        "must be exactly these 5 lines and nothing else.\n"
        "Do not add markdown, bullets, headings, explanations, or any text before "
        "or after the block.\n"
        "Your final assistant message must be exactly 5 lines. "
        f"{EXTRA_TEXT_FAILURE_SENTENCE}\n"
        "outcome=success|partial_success|failed_blocked\n"
        f"files_changed={files_changed}\n"
        f"verification_commands={verification_command}\n"
        "verification_stdout_stderr=<paste final stdout/stderr or exit status>\n"
        "blockers=none|<blocker>"
    )


def build_records(run_id: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, template in enumerate(TASK_TEMPLATES, start=1):
        task = dict(template)
        workdir = f"/tmp/realpilot50_topupv2_{run_id}_{task['task_id']}_{task['slug']}"
        verification_command = f"cd {workdir} && python3 {task['test']}"
        task.update(
            {
                "run_id": run_id,
                "task_no": idx,
                "sharing_group_id": f"realpilot50_topupv2_{run_id}_{task['task_id']}",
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
    pre_file_task_ids: list[str] = []

    for idx, record in enumerate(records, start=1):
        task_id = str(record.get("task_id", ""))
        task_ids.append(task_id)
        for field in REQUIRED_FIELDS:
            value = record.get(field)
            require(isinstance(value, str) and value.strip(), f"{task_id or idx}: missing {field}")

        expected_task_id = f"topupv2_{idx:03d}"
        require(task_id == expected_task_id, f"record {idx}: expected task_id {expected_task_id}, got {task_id}")
        require(str(record["test"]).startswith("test_"), f"{task_id}: test must start with test_")
        require(
            record["verification_command"] == f"cd {record['workdir']} && python3 {record['test']}",
            f"{task_id}: verification_command must be fixed python3 test command",
        )

        prompt = str(record["prompt"])
        for marker in FINAL_SCHEMA_MARKERS:
            require(marker in prompt, f"{task_id}: prompt missing final schema marker {marker}")
        require(EXTRA_TEXT_FAILURE_SENTENCE in prompt, f"{task_id}: prompt missing extra-text failure sentence")

        pre_files = record.get("pre_files")
        if pre_files:
            require(task_id in ALLOWED_PRE_FILE_TASK_IDS, f"{task_id}: pre_files are not allowed")
            require(isinstance(pre_files, dict), f"{task_id}: pre_files must be an object")
            require(set(pre_files) == {record["module"], record["test"]}, f"{task_id}: pre_files must contain module and test only")
            pre_file_task_ids.append(task_id)
        else:
            require(task_id not in ALLOWED_PRE_FILE_TASK_IDS, f"{task_id}: expected pre_files")

        workdirs.append(str(record["workdir"]))
        sharing_group_ids.append(str(record["sharing_group_id"]))
        sharing_local_roots.append(str(record["sharing_local_root"]))

    require(len(set(task_ids)) == len(task_ids), "task_id values must be unique")
    require(len(set(workdirs)) == len(workdirs), "workdir values must be unique")
    require(len(set(sharing_group_ids)) == len(sharing_group_ids), "sharing_group_id values must be unique")
    require(len(set(sharing_local_roots)) == len(sharing_local_roots), "sharing_local_root values must be unique")
    require(set(pre_file_task_ids) <= ALLOWED_PRE_FILE_TASK_IDS, "pre_files outside allowed topupv2 range")

    stratum_counts = Counter(str(record["stratum"]) for record in records)
    return {
        "sanity_check": "pass",
        "record_count": len(records),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "pre_files_count": len(pre_file_task_ids),
        "pre_file_task_ids": pre_file_task_ids,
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
        path = args.check_only
        records = load_jsonl(path)
        summary = sanity_check(records)
        summary["manifest"] = str(path)
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0

    run_id = args.run_id or utc_run_id()
    output = args.output or default_manifest_path(run_id)
    records = build_records(run_id)
    summary = sanity_check(records)
    write_jsonl(output, records, force=args.force)
    summary["run_id"] = run_id
    summary["manifest"] = str(output)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
