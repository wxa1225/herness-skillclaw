from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


class JsonlDedupeToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.filter_tool = _load_script("filter_candidate_input.py")
        cls.merge_tool = _load_script("merge_gold.py")

    def test_filter_candidates_excludes_existing_gold_by_episode_or_source(self):
        candidates = [
            {"episode_id": "new-1", "source_session_id": "raw-1"},
            {"episode_id": "old-episode", "source_session_id": "raw-2"},
            {"episode_id": "new-3", "source_session_id": "old-source"},
        ]
        excluded = {("episode_id", "old-episode"), ("source_session_id", "old-source")}

        kept, dropped = self.filter_tool.filter_candidates(
            candidates,
            excluded,
            ["episode_id", "source_session_id"],
        )

        self.assertEqual([item["episode_id"] for item in kept], ["new-1"])
        self.assertEqual(len(dropped), 2)

    def test_merge_records_keeps_first_and_reports_duplicates(self):
        existing = [{"episode_id": "ep-1", "source_session_id": "raw-1"}]
        new = [
            {"episode_id": "ep-2", "source_session_id": "raw-2"},
            {"episode_id": "ep-3", "source_session_id": "raw-1"},
        ]

        merged, duplicates = self.merge_tool.merge_records(
            [("existing", existing), ("new", new)],
            ["episode_id", "source_session_id"],
        )

        self.assertEqual([item["episode_id"] for item in merged], ["ep-1", "ep-2"])
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["source_session_id"], "raw-1")

    def test_write_jsonl_refuses_to_overwrite_filter_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            output = tmp / "out.jsonl"
            output.write_text("", encoding="utf-8")

            with self.assertRaises(SystemExit):
                self.filter_tool.write_jsonl(output, [{"episode_id": "ep-1"}])

    def test_write_jsonl_refuses_to_overwrite_merge_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "merged.jsonl"
            output.write_text("", encoding="utf-8")

            with self.assertRaises(SystemExit):
                self.merge_tool.write_jsonl(output, [{"episode_id": "ep-1"}])


if __name__ == "__main__":
    unittest.main()
