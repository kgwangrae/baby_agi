"""메모의 소유 범위, 검색 위치, 중단 뒤 실행 결과의 전달을 확인한다."""

from contextlib import chdir, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from notes import NOTES_PATH, load_notes
from web import archive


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

    def record_tasks(self):
        main = self.main
        engine = main.ReasoningEngine()
        emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
        emotion.evaluate.return_value = ("", 0.0, 0.0)
        memories = Mock()
        memories.retrieve_memory.return_value = main.MemoryRetrieval()

        def action(tool, **args):
            return engine._parse_response(json.dumps(dict(thought="기록을 정리하자", tool=dict(name=tool, args=args))))

        def run(*outputs, origin="user"):
            events = []
            with patch.object(engine, "process", side_effect=outputs) as send, redirect_stdout(StringIO()):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, self.pad, engine, main.RuntimeState.load(),
                    main.Stimulus(origin, "메모"), report=lambda event, data: events.append((event, data)),
                )
            return [d["status"] for e, d in events if e == "tool"], [c.kwargs["past_memories"] for c in send.call_args_list]

        cut = engine._parse_response('{"thought":"결과를 전하자","response":"미완성"}')
        cut.status = "truncated"
        done = engine._parse_response('{"thought":"결과를 전하자","response":"확인"}')
        return action, run, cut, done, emotion

    def test_diary_append_retires_the_old_index_only_on_success(self):
        action, run, _, done, _ = self.record_tasks()
        self.tool("write_note", text="내일의 준비물")
        key, = load_notes()
        statuses, inputs = run(
            action("read_note", id=key), action("list_diary_files"),
            action("write_diary_file", title="", content="빈 제목"),
            action("write_diary_file", title="오늘", content="첫 기록"), done,
        )
        self.assertEqual(statuses, ["success", "success", "blocked", "success"])
        self.assertIn("No diary files found", "".join(inputs[3]))
        self.assertNotIn("No diary files found", "".join(inputs[4]))
        self.assertIn("내일의 준비물", "".join(inputs[4]))
        Path("diary/2025-01-01_daily_diary.md").write_text("이전 기록", encoding="utf-8")
        _, inputs = run(action("list_diary_files"), action("write_diary_file", title="덧붙임", content="둘째 기록"), done)
        self.assertIn("2025-01-01", "".join(inputs[-1]))
        self.assertNotIn("next_before", "".join(inputs[-1]))

    def test_write_again_after_restoring_only_the_playroom(self):
        action, run, cut, done, _ = self.record_tasks()
        before = BytesIO()
        archive.backup(before)
        letter = Path("playroom/편지.txt")
        write = action("write_file", name=letter.name, text="안녕")
        self.assertEqual(run(write, cut)[0], ["success"])
        archive.change("playroom", before)
        self.assertFalse(letter.exists())
        self.assertEqual(run(write, write, done)[0], ["success", "blocked"])
        self.assertEqual(letter.read_text(encoding="utf-8"), "안녕")
        self.assertEqual(self.main.RuntimeState.load().playroom.written, 12)

    def test_return_to_an_earlier_value_after_an_edit(self):
        action, run, cut, done, emotion = self.record_tasks()
        won = action("write_fact", key="Unit", value="원")
        self.assertEqual(run(won, cut)[0], ["success"])
        changed = action("write_fact", key="unit", value="천 원")
        self.assertEqual(run(changed, done, origin="recall")[0], ["success"])
        alias = action("write_fact", key="UNIT", value=" 원 ")
        statuses, _ = run(alias, won, action("calculate_math", expression="2+2"), done)
        self.assertEqual(statuses, ["success", "blocked", "success"])
        self.assertEqual(self.main.FactNotepad().facts, {"Unit": "원"})

        self.tool("write_note", text="초기")
        key, = load_notes()
        edit = action("write_note", id=key, text="원")
        statuses, _ = run(edit, action("write_note", id=key, group="표"), edit,
                          action("write_note", id=key, text="천 원"), edit, done)
        self.assertEqual(statuses, ["success", "success", "blocked", "success", "success"])
        note = load_notes()[key]
        self.assertEqual((note["text"], note["group"]), ("원", "표"))
        for call in emotion.evaluate.call_args_list:
            self.assertNotIn("Same write skipped", call.kwargs.get("observation", ""))

    def test_no_overwrite_when_an_earlier_edit_cannot_be_verified(self):
        action, run, cut, done, _ = self.record_tasks()
        self.tool("write_note", text="처음")
        key, = load_notes()
        edit = action("write_note", id=key, text="수정")
        with patch.object(self.main, "_execute_requested_tool", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            run(edit)
        self.assertEqual(run(edit, done)[0], ["blocked"])
        self.assertEqual(load_notes()[key]["text"], "처음")

        self.assertEqual(run(edit, cut)[0], ["success"])
        self.tool("write_note", id=key, text="다른 내용")
        with patch("notes.load_notes", side_effect=OSError("read failed")):
            self.assertEqual(run(edit, done)[0], ["error"])
        self.assertEqual(load_notes()[key]["text"], "다른 내용")

    def test_retry_after_interruption_and_reading_a_note_before_discard(self):
        action, run, cut, done, emotion = self.record_tasks()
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
