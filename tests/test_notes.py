"""메모의 소유 범위, 검색 위치, 중단 뒤 실행 결과의 전달을 확인한다."""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from notes import NOTES_PATH, load_notes


class NoteTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}))
        sys.modules.pop("main", None)
        import main

        self.main = main
        self.pad = main.FactNotepad()

    def tool(self, name, *, status="success", **args):
        result = self.main._execute_requested_tool(name, args, self.pad)
        self.assertEqual(result.status, status, result.result)
        return result.result

    def test_only_active_baby_notes_can_be_changed_or_discarded(self):
        self.pad.add_fact("가람", "천 원")
        self.tool("write_diary_file", title="표", content="이전 기록")
        diary = next(Path("diary").glob("*.md"))
        originals = {path: path.read_bytes() for path in (diary, self.pad.file_path)}
        self.tool("write_note", text="17¹\n보류")
        key, = load_notes()
        self.tool("write_note", id=key, title="기준", group="단위")
        self.tool("write_note", id=key, group="정리")
        record = json.loads(self.tool("read_note", id=key).split("\n", 1)[1])
        self.assertEqual((record["title"], record["group"], record["text"]), ("기준", "정리", "17¹\n보류"))
        self.tool("write_note", id=key, text="예외", title="")
        self.assertIn("예외", self.tool("search_notes", query="정리"))
        self.assertNotIn(key, self.tool("search_notes", query="기준"))
        self.tool("discard_note", id=key)
        self.assertNotIn(key, self.tool("search_notes"))
        self.tool("read_note", id=key, status="blocked")
        for invalid in (key, "가람", str(diary), "../facts.json", "", None):
            self.tool("discard_note", id=invalid, status="blocked")
            self.tool("write_note", id=invalid, text="잘못된 수정", status="blocked")
        self.assertTrue(load_notes()[key]["discarded"])
        self.assertEqual(load_notes()[key]["text"], "예외")
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

    def test_search_pages_reach_the_middle_of_an_old_diary(self):
        Path("diary").mkdir()
        diary = Path("diary/2026-11-30_daily_diary.md")
        diary.write_text("가" * 3200 + "A[1] 중간의 단서" + "나" * 3100, encoding="utf-8")
        for i in range(6):
            self.tool("write_note", text=f"a[1] {i}")
        first = self.tool("search_notes", query="a[1]")
        self.assertIn("next_offset=4", first)
        page = self.tool("search_notes", query="a[1]", offset=4)
        self.assertIn("next_offset=end", page)
        rows = json.loads(first.split("\n", 1)[1])
        self.assertTrue(any("id" in row for row in rows))
        hit, = [row for row in rows if "date" in row]
        self.assertIn("중간의 단서", hit["excerpt"])
        text = self.tool("read_diary_file", date=hit["date"], offset=hit["offset"])
        self.assertIn("A[1] 중간의 단서", text)
        self.tool("search_notes", query="단서", offset=True, status="blocked")
        diary.write_bytes(b"\xff")
        self.tool("search_notes", query="단서", status="error")
        self.assertIn("could not read all diary", self.tool("search_notes", query="a[1]", offset=4))

    def test_invalid_input_corruption_and_failed_replace_preserve_the_file(self):
        self.tool("write_note", text="원본")
        key, = load_notes()
        original = NOTES_PATH.read_bytes()
        for args in ({"text": ""}, {"group": "이동"}, {"id": key}, {"id": key, "title": "北"},
                     {"text": "가" * 2001}, {"text": "추가", "path": "/tmp/other"}):
            self.tool("write_note", status="blocked", **args)
        with patch("notes.replace_state_file", side_effect=OSError("disk full")):
            self.tool("write_note", status="error", id=key, text="수정")
        self.assertEqual(NOTES_PATH.read_bytes(), original)
        self.assertFalse(list(Path().glob(".notes-*.tmp")))
        NOTES_PATH.write_bytes(b'{"bad":')
        self.tool("write_note", text="새 메모", status="blocked")
        self.assertEqual(NOTES_PATH.read_bytes(), b'{"bad":')

    def test_note_path_cannot_be_redirected(self):
        try:
            NOTES_PATH.symlink_to(self.pad.file_path)
        except OSError as error:
            self.skipTest(str(error))
        self.tool("write_note", text="잘못된 저장", status="blocked")
        self.assertTrue(NOTES_PATH.is_symlink())
        self.assertEqual(json.loads(self.pad.file_path.read_bytes()), {})

    def test_retry_after_interruption_and_reading_a_note_before_discard(self):
        main = self.main
        engine = main.ReasoningEngine()
        emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
        emotion.evaluate.return_value = emotion.peek_evaluate.return_value = ("", 0.0, 0.0)
        memories = Mock()
        memories.retrieve_memory.return_value = main.MemoryRetrieval()

        def action(name, **args):
            return engine._parse_response(json.dumps(dict(tool=dict(name=name, args=args))))

        def run(*outputs):
            events = []
            with patch.object(engine, "process", side_effect=outputs) as send, redirect_stdout(StringIO()):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, self.pad, engine, main.RuntimeState.load(),
                    "", "메모", False, "", "", report=lambda event, data: events.append((event, data)),
                )
            return [d["status"] for e, d in events if e == "tool"], [c.kwargs["past_memories"] for c in send.call_args_list]

        cut = engine._parse_response('{"response":"미완성"}')
        cut.status = "truncated"
        done = engine._parse_response('{"response":"확인"}')
        self.assertEqual(run(action("write_note", text="임시계산"), cut)[0], ["success"])
        self.assertEqual(run(action("write_note", text="임시계산", title=""), done)[0], ["blocked"])
        key, = load_notes()
        self.tool("write_note", text="임시 자료")
        self.tool("write_diary_file", title="임시", content="중간 결과")
        run(action("read_note", id=key), cut)
        statuses, inputs = run(action("search_notes", query="임시"), action("discard_note", id=key), done)
        self.assertEqual(statuses, ["success", "success"])
        self.assertIn("임시계산", "".join(inputs[0]))
        self.assertIn("Record search", "".join(inputs[1]))
        self.assertNotIn("임시계산", "".join(inputs[2]))
        self.assertIn("임시 자료", "".join(inputs[2]))
        self.assertIn("중간 결과", "".join(inputs[2]))
        _, inputs = run(action("search_notes", query="자료"), action("write_note", text="새 글"), done)
        self.assertIn("임시 자료", "".join(inputs[2]))
        for call in emotion.evaluate.call_args_list:
            self.assertNotIn("임시계산", call.kwargs.get("observation", ""))
