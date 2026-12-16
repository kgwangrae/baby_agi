"""진단 덤프가 원문과 실행 출처를 보존하고 읽기 한계를 숨기지 않는지 확인한다."""

import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from activity_log import ActivityLog, source_identity


class DiagnosticExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "diagnostic_export_debug", Path(__file__).resolve().parents[1] / "web" / "diagnostics.py",
        )
        cls.debug = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"chromadb": Mock()}):
            spec.loader.exec_module(cls.debug)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        previous = Path.cwd()
        os.chdir(directory.name)
        self.addCleanup(os.chdir, previous)
        for patcher in (
            patch.dict(os.environ, {"AGI_ACTIVITY_LOG": "detail"}),
            patch.object(self.debug, "source_identity", return_value={
                "commit": "exporter-commit", "dirty": True, "modified_files": ["debug.py"],
                "source_sha256": "exporter-fingerprint", "source_file_count": 3,
            }),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.empty = {"ids": [], "documents": [], "metadatas": []}

    def export(self, *tables):
        return self.debug.write_text_dump(*(tables or (self.empty, self.empty, self.empty)))

    def test_detail_export_keeps_latest_session_raw_rows_metadata_and_state(self):
        old = Path("activity_logs/20000101_000000_000000")
        old.mkdir(parents=True)
        (old / "000.jsonl").write_text("OLD_SESSION_ONLY\n", encoding="utf-8")
        with patch.object(ActivityLog, "SEGMENT_BYTES", 400):
            log = ActivityLog({"commit": "runtime-commit", "source_sha256": "runtime-fingerprint", "model": "fixture"})
            log.event("input", "77711 * exp(50)?")
            log.event("model_request", {"messages": [{"role": "user", "content": "77711 * exp(50)?"}]})
            log.event("tool", {"name": "calculate_math", "status": "success", "result": "4.0290865133202996e26"})
            assessment = {"embedding_view": "별도로 기록한 입력", "sources": [{"id": "emo_1", "excerpt": "근거 원문"}]}
            original_assessment = copy.deepcopy(assessment)
            log.event("thought_assessment", {"index": 2, "assessment": assessment})
            log.event("model_response", {"message": {"content": "계산 결과를 확인했어요."}, "eval_count": 17})
        self.assertEqual(assessment, original_assessment)
        segments = sorted(log.directory.glob("*.jsonl"))
        self.assertGreater(len(segments), 1)
        # Windows에서 남긴 줄바꿈도 원문 그대로 내보낸다.
        segments[0].write_bytes(segments[0].read_bytes().replace(b"\n", b"\r\n"))
        state_files = {
            "facts.json": b'{"factor": "0.37"}\r\n',
            "runtime_state.json": '{"body_state": {"asleep": false}, "note": "실행 중"}\n'.encode(),
            "recent_context.json": '[{"goal": "77711 * exp(50)?"}]'.encode(),
        }
        for name, data in state_files.items():
            Path(name).write_bytes(data)
        tables = [
            {"ids": ["hot_1"], "documents": ["사건 원문"], "metadatas": [{"kind": "episode", "surprise": 0.27}]},
            {"ids": ["cold_1"], "documents": ["보관 원문"], "metadatas": [{
                "review_text": "현재 해석", "review_evidence_id": "hot_1", "custom": "원래 메타데이터",
            }]},
            {"ids": ["emo_1"], "documents": ["정서 근거"], "metadatas": [{"valence": -0.25, "schema": "fixture"}]},
        ]
        original_tables = copy.deepcopy(tables)
        before = {path: path.read_bytes() for path in [*segments, *(Path(name) for name in state_files)]}
        output = self.export(*tables).read_bytes()
        text = output.decode("utf-8")
        for data in before.values():
            self.assertIn(data, output)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        self.assertEqual(tables, original_tables)
        for table in tables:
            self.assertIn(json.dumps(table["metadatas"][0], ensure_ascii=False, sort_keys=True), text)
            self.assertIn(table["documents"][0], text)
        self.assertIn('"commit": "exporter-commit"', text)
        self.assertIn('"commit": "runtime-commit"', text)
        self.assertIn("과거 기억의 생성 버전으로 해석하지 않습니다", text)
        self.assertIn("요청 1건, 응답 1건", text)
        self.assertNotIn("OLD_SESSION_ONLY", text)
        recorded = next(
            json.loads(line)["value"]["assessment"]
            for path in segments for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["kind"] == "thought_assessment"
        )
        self.assertEqual(recorded["sources"], assessment["sources"])
        self.assertNotIn("embedding_view", recorded)

    def test_missing_logs_and_state_are_reported_without_creating_fact_notepad(self):
        text = self.export().read_text(encoding="utf-8")
        self.assertIn("저장된 실행 기록 없음", text)
        self.assertIn("모델 호출 원문이 없습니다", text)
        for name in ("facts.json", "runtime_state.json", "recent_context.json"):
            self.assertIn(f"[{name} · 없음]", text)
            self.assertFalse(Path(name).exists())
        self.assertFalse(Path("activity_logs").exists())

    def test_summary_omits_review_and_assessment_source_text_without_changing_app_values(self):
        assessment = {"embedding_view": "OMIT_EMBEDDING", "sources": [{"excerpt": "OMIT_SOURCE"}], "surprise": 0.2}
        review = {"status": "unchanged", "memory_id": "mem_1", "original_time": "2026-12-10"}
        for key in ("original_text", "original_excerpt", "evidence_excerpt", "evidence_summary", "review_evidence_excerpt", "review_input"):
            review[key] = "OMIT_" + key
        original = copy.deepcopy((assessment, review))
        with patch.dict(os.environ, {"AGI_ACTIVITY_LOG": "summary"}):
            log = ActivityLog({"commit": "runtime-summary"})
            log.event("model_request", {"messages": ["OMIT_REQUEST"], "model": "fixture"})
            log.event("model_response", {"message": "OMIT_RESPONSE", "eval_count": 2})
            log.event("cold_review_done", review)
            log.event("thought_assessment", {"index": 1, "assessment": assessment})
            text = self.export().read_text(encoding="utf-8")
        self.assertEqual((assessment, review), original)
        self.assertNotIn("OMIT_", text)
        self.assertIn("요약 기록에는 모델 요청·응답 원문이 저장되지 않습니다", text)
        self.assertIn("요청 0건, 응답 0건", text)
        self.assertIn('"original_time": "2026-12-10"', text)
        self.assertIn('"surprise": 0.2', text)

    def test_corrupt_and_incomplete_lines_are_preserved_with_visible_limitations(self):
        log = ActivityLog({"commit": "runtime-corrupt"})
        segment = log.directory / "000.jsonl"
        broken = b'not-json\n{"time": "incomplete'
        with segment.open("ab") as file:
            file.write(broken)
        before = segment.read_bytes()
        output = self.export().read_bytes()
        self.assertIn(before, output)
        text = output.decode("utf-8")
        self.assertIn("JSON 또는 기록 형식 오류 2행", text)
        self.assertIn("작성 중이거나 불완전한 기록", text)
        self.assertEqual(segment.read_bytes(), before)

    def test_append_after_snapshot_does_not_mix_later_rows_into_export(self):
        log = ActivityLog({"commit": "runtime-append"})
        segment = log.directory / "000.jsonl"
        before = segment.read_bytes()
        original_writer = self.debug._write_activity_snapshot

        def append_then_write(file, snapshot):
            log.event("input", "AFTER_EXPORT_STARTED")
            original_writer(file, snapshot)

        with patch.object(self.debug, "_write_activity_snapshot", side_effect=append_then_write):
            output = self.export().read_bytes()
        self.assertIn(before, output)
        self.assertNotIn(b"AFTER_EXPORT_STARTED", output)
        self.assertIn(b"AFTER_EXPORT_STARTED", segment.read_bytes())

    def test_unreadable_log_fails_atomically_instead_of_publishing_partial_dump(self):
        log = ActivityLog({"commit": "runtime-invalid-encoding"})
        segment = log.directory / "000.jsonl"
        with segment.open("ab") as file:
            file.write(b"\xff\n")
        before = segment.read_bytes()
        with self.assertRaises(UnicodeDecodeError):
            self.export()
        self.assertEqual(list(Path("debug_dumps").iterdir()), [])
        self.assertEqual(segment.read_bytes(), before)

    def test_state_read_error_is_distinct_from_absence_and_bad_json_keeps_original(self):
        Path("facts.json").mkdir()
        Path("runtime_state.json").write_text('{"unfinished":', encoding="utf-8")
        text = self.export().read_text(encoding="utf-8")
        self.assertIn("[facts.json · 읽기 오류]", text)
        self.assertIn("[runtime_state.json · JSON 형식 오류 · 원문 포함]", text)
        self.assertIn('{"unfinished":', text)
        self.assertIn("[recent_context.json · 없음]", text)

    def test_copied_source_inside_another_repo_does_not_report_parent_revision(self):
        root = Path("copy")
        root.mkdir()
        (root / "main.py").write_text("source", encoding="utf-8")
        with patch("activity_log.subprocess.check_output", return_value="parent-commit") as git:
            identity = source_identity(root)
        git.assert_not_called()
        self.assertIsNone(identity["commit"])
        self.assertIsNone(identity["dirty"])
        self.assertEqual(identity["source_file_count"], 1)

    def test_source_fingerprint_works_without_git_and_excludes_user_data(self):
        root = Path("source")
        (root / "web").mkdir(parents=True)
        (root / "tests").mkdir()
        for name in ("main.py", "web/app.js", "web/index.html", "environment_cpu.yml", "pyproject.toml"):
            (root / name).write_text("source", encoding="utf-8")
        (root / "facts.json").write_text('{"fact": "before"}', encoding="utf-8")
        (root / "tests/test_fixture.py").write_text("test data", encoding="utf-8")
        with patch("activity_log.subprocess.check_output", side_effect=FileNotFoundError("git")):
            before = source_identity(root)
            (root / "facts.json").write_text('{"fact": "after"}', encoding="utf-8")
            (root / "tests/test_fixture.py").write_text("changed test data", encoding="utf-8")
            self.assertEqual(source_identity(root), before)
            (root / "main.py").write_text("changed source", encoding="utf-8")
            changed = source_identity(root)
        self.assertEqual(before["source_file_count"], 5)
        self.assertIsNone(before["commit"])
        self.assertIsNone(before["dirty"])
        self.assertIsNone(before["modified_files"])
        self.assertEqual(len(before["source_sha256"]), 64)
        self.assertNotEqual(before["source_sha256"], changed["source_sha256"])


if __name__ == "__main__":
    unittest.main()
