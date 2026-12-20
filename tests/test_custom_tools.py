"""실제 실행 경계와 직접 만든 도구의 저장·복원을 확인한다."""

from contextlib import chdir
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unicodedata
import unittest
from unittest.mock import MagicMock, patch

from custom_tools import instructions, load_custom, version
from drawer import drawer_exposure
import play_python
from playroom import Playroom
from reasoning import ReasoningEngine
from web import archive


class CustomToolsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.room = Playroom()

    def call(self, tool, **args):
        return self.room.execute(tool, args, None)

    def test_drawer_list_and_detail_are_distinct_and_wrong_fields_never_reach_the_handler(self):
        listing = self.call("drawer", action="list", query="browser")
        self.assertIn("browser · 웹브라우저", listing)
        self.assertNotIn("Example:", listing)
        manual = self.call("drawer", action="detail", id="browser")
        self.assertEqual(manual, self.call("drawer", id="browser"))
        self.assertIn('"url"', manual)
        for args in [dict(action="list", id="python"), dict(action="detail"), dict(action="detail", query="python"),
                     dict(reverse=True), dict(action="detail", id="browser", query="python")]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "list.*detail"):
                self.call("drawer", **args)
        for name, bad, fields in [
            ("files", dict(action="read", path="x.txt"), "name"),
            ("write_file", dict(filename="x.txt"), "name, text"),
            ("edit_tool", dict(id="x", remaining=400), "id, code"),
            ("python", dict(script="print(42)"), "code"),
            ("observe", dict(eye=True), "target"),
        ]:
            with self.subTest(tool=name), self.assertRaisesRegex(TypeError, fields) as error:
                self.call(name, **bad)
            self.assertNotRegex(str(error.exception), "keyword|remaining|should_stop|eye")
        self.assertEqual(self.room.written, 0)

    def test_reorder_changes_placement_only_and_survives_restore(self):
        def items(**args):
            page = self.call("drawer", **args)
            return drawer_exposure({"args": args, "result": page})["drawer_items"]

        code = "print(data)"
        self.room.FILE_BYTES = len(code)
        self.call("edit_tool", id="rows", code=code)
        self.call("edit_tool", id="write_note", position="back")
        self.assertEqual(items(query="메모")[-1], "write_note")
        guide = instructions(2)
        self.assertGreater(guide.index("write_note ·"), guide.index("pace ·"))
        self.room.drawer_reversed = True
        self.assertEqual(items()[0], "write_note")
        self.call("edit_tool", id="rows", position=1)
        self.assertEqual(items()[0], "rows")
        with self.assertRaises(ValueError):
            self.call("edit_tool", id="write_note", position="front", code=code)
        self.assertEqual(self.room.written, len(code))
        saved = BytesIO()
        archive.backup(saved)
        self.call("edit_tool", id="rows", delete=True)
        self.assertNotIn("rows ·", self.call("drawer"))
        archive.change("custom", saved)
        self.room = Playroom()
        self.assertEqual(items()[-1], "rows")
        self.assertEqual(load_custom(), {"rows": code})

    def test_saved_tool_has_a_callable_example_and_complete_source_with_live_limits(self):
        self.room.FILE_BYTES = 100_000_000
        self.room.BROWSER_SECONDS = 86_400
        self.room.browser.public_web = True
        code = "# 데이터 처리\nprint(data)\n" * 64
        saved = self.call("edit_tool", id="rows", code=code)
        self.call("edit_tool", id="Rows", code="print(1)")
        page = self.call("drawer", query="rows")
        self.assertIn("python with id", page)
        items = drawer_exposure({"args": {"query": "rows"}, "result": page})["drawer_items"]
        self.assertEqual(items[0], "rows")  # Rows나 browser보다 정확한 이름이 먼저다.
        example = saved.splitlines()[-1]
        self.assertEqual(json.loads(example.removeprefix("Example: ")), {"name": "python", "args": {"id": "rows"}})
        source = ""
        while len(source) < len(code):
            page = self.call("drawer", id="rows", offset=len(source))
            self.assertEqual(ReasoningEngine.experience_for_prompt(page, "result"), page)
            self.assertTrue(page.startswith(example))
            self.assertIn("Public HTTPS enabled", page)
            self.assertIn(f"{self.room.FILE_BYTES - self.room.written} bytes remaining", page)
            _, _, chunk = page.partition("Source (edit via edit_tool)")
            position, _, chunk = chunk.partition("\n")
            self.assertTrue(chunk)
            source += chunk
            if len(source) < len(code):
                self.assertEqual(position.strip(), f"next_offset={len(source)}")
        self.assertEqual(source, code)
        with self.assertRaisesRegex(ValueError, "offset 0"):
            self.call("drawer", id="rows", offset=len(source))
        step = dict(tool_result=dict(name="drawer", status="success", args={"id": "rows"}, result=page))
        self.room.BROWSER_SECONDS = self.room.FILE_BYTES = 0
        update = self.room.changed_conditions(None, [step])
        self.assertIn("no total byte limit", update)
        self.assertIn("No time limit", update)
        self.room.browser.public_web = False
        self.assertIn("Public HTTPS disabled", self.call("drawer", id="rows"))

    def test_drawer_can_resume_a_search_or_restart_after_the_list_shrinks(self):
        # 같은 키워드의 다음 페이지를 요청하기 전에 자작 도구가 사라질 수 있다.
        names = [f"books_{i:02d}" for i in range(40)]
        Path("custom_tools.json").write_text(json.dumps(dict.fromkeys(names, "print(data)")), encoding="utf-8")
        args = {"query": "books"}
        first = self.call("drawer", **args)
        offset = int(first.split("next_offset=")[1])
        second = self.call("drawer", **args, offset=offset)
        shown = []
        for page in (first, second):
            visible = ReasoningEngine.experience_for_prompt(page, "result")
            shown.extend(drawer_exposure({"args": args, "result": visible})["drawer_items"])
        self.assertEqual(shown, names)
        Path("custom_tools.json").write_text(json.dumps({names[0]: "print(data)"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "offset 0"):
            self.call("drawer", **args, offset=offset)

    def test_korean_tool_names_match_without_changing_code_or_overwriting_collisions(self):
        name = unicodedata.normalize("NFD", "수달")
        code = "# " + unicodedata.normalize("NFD", "항구") + "\nprint(data)"
        path = Path("custom_tools.json")
        saved = json.dumps({"$order": [name], name: code})
        path.write_text(saved, encoding="utf-8")
        self.assertIn(code, self.call("drawer", id="수달"))
        args = {"query": "항구"}
        page = self.call("drawer", **args)
        self.assertEqual(drawer_exposure({"args": args, "result": page})["drawer_items"], ["수달"])
        self.assertEqual(path.read_text(encoding="utf-8"), saved)
        self.call("edit_tool", id=name, code="print(1)")
        self.assertEqual(load_custom(), {"수달": "print(1)"})
        conflict = json.dumps({name: code, "수달": "print(2)"})
        path.write_text(conflict, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "겹칩니다"):
            self.call("edit_tool", id="수달", delete=True)
        with self.assertRaisesRegex(ValueError, "Saved tools unavailable"):
            self.call("drawer", id="수달")
        self.assertIn("calculate_math", self.call("drawer", id="calculator"))
        self.assertEqual(path.read_text(encoding="utf-8"), conflict)

    def test_edit_budget_and_restore_leave_the_original_intact(self):
        code = "# 수달\nprint('🐾')"
        size = len(code.encode("utf-8"))
        self.room.FILE_BYTES = size
        for name in ("drawer", "browser", "Math"):
            with self.assertRaises(PermissionError):
                self.call("edit_tool", id=name, code=code)
        self.call("edit_tool", id="발자국", code=code)
        saved = BytesIO()
        archive.backup(saved)
        self.assertIn("발자국", self.call("drawer", query="수달"))
        self.assertEqual(self.room.written, size)
        with self.assertRaises(PermissionError):
            self.call("edit_tool", id="발자국", code="print(0)")
        self.assertEqual(load_custom()["발자국"], code)
        self.call("edit_tool", id="발자국", delete=True)
        self.assertEqual(load_custom(), {})
        archive.change("custom", saved)
        self.assertIn(code, self.call("drawer", id="발자국"))
        self.assertEqual(self.room.written, size)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_saved_program_receives_selected_text_but_cannot_open_host_files(self):
        self.call("write_file", name="목록.csv", text="책,수량\n" + "밤,2\n" * 180)
        code = "print(len(data.splitlines())-1)"
        saved = self.call("edit_tool", id="rows", code=code)
        self.room = Playroom.load(self.room.snapshot())
        example = json.loads(saved.splitlines()[-1].removeprefix("Example: "))
        result = self.call(example["name"], **example["args"], file="목록.csv")
        self.assertIn(version(code), result)
        self.assertEqual(result.splitlines()[-1], "180")
        self.call("edit_tool", id="rows", code="print('바꿈')")
        self.assertIn("바꿈", self.call("python", id="rows"))
        Path("private.txt").write_text("private", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.call("python", id="rows", file="../private.txt")
        with self.assertRaises(RuntimeError):
            self.call("python", code="print(open('private.txt').read())")
        with self.assertRaises(RuntimeError):
            self.call("python", code="print('partial'); 1/0")

    def test_missing_or_incompatible_python_module_blocks_execution(self):
        for module in (None, SimpleNamespace(Monty=MagicMock())):
            with self.subTest(module=module), patch.dict("sys.modules", {"pydantic_monty": module}):
                self.assertFalse(play_python.runtime_available())
                with self.assertRaisesRegex(PermissionError, "pydantic-monty"):
                    self.call("python", code="print(1)")

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_missing_worker_blocks_execution_even_when_module_loads(self):
        with patch.dict("os.environ", MONTY_BIN=str(Path.cwd() / "missing-worker")):
            self.assertTrue(play_python.runtime_available())
            with self.assertRaisesRegex(PermissionError, "Monty worker") as failure:
                self.call("python", code='write_file("결과.txt", "밤")')
        self.assertNotIn(str(Path.cwd()), str(failure.exception))
        self.assertEqual(self.room.python_io, [])

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_worker_failure_after_submission_preserves_saves_without_retry(self):
        def interrupted(code, *, external_lookup, **kwargs):
            external_lookup["write_file"]("결과.txt", "밤")
            raise OSError("private path")

        with patch("pydantic_monty.Monty") as worker:
            pool = worker.return_value.__enter__.return_value
            session = pool.checkout.return_value.__enter__.return_value
            session.feed_run.side_effect = interrupted
            with self.assertRaisesRegex(RuntimeError, "after code submission") as failure:
                self.call("python", code='write_file("결과.txt", "밤")')
            session.feed_run.assert_called_once()
        self.assertNotIn("private path", str(failure.exception))
        self.assertIn("Saved 1: 결과.txt (3 bytes)", str(failure.exception))
        self.assertIn("밤", self.call("files", action="read", name="결과.txt"))

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_program_and_file_tool_share_saved_work_and_write_budget(self):
        self.call("write_file", name="원본.txt", text="밤")
        code = 'write_file("결과.txt", read_file(list_files()[0]) + " 2")'
        self.call("edit_tool", id="count", code=code)
        before = self.room.written
        self.room.FILE_BYTES = before + 5
        result = self.call("python", id="count")
        self.assertIn("결과.txt (5 bytes)", result)
        self.assertEqual(self.room.python_io[-1], dict(name="write_file", status="success", file="결과.txt",
                                                     bytes=5, written_total=before + 5))
        self.assertEqual(self.room.written, self.room.FILE_BYTES)
        with self.assertRaises(PermissionError):
            self.call("write_file", name="다음.txt", text="1")
        self.assertIn("밤 2", self.call("files", action="read", name="결과.txt"))
        self.room = Playroom.load(self.room.snapshot())
        self.assertIn("밤 2", self.call("python", code='print(read_file("결과.txt"))'))
        for action in ('write_file("원본.txt", "변경")', 'write_file("../밖.txt", "1")', 'read_file("../밖.txt")'):
            with self.assertRaises(RuntimeError):
                self.call("python", code=action)
        self.assertFalse(Path("밖.txt").exists())
        self.assertEqual(Path("playroom/원본.txt").read_text(encoding="utf-8"), "밤")
        self.assertEqual(self.room.written, before + 5)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_caught_failures_and_actual_save_are_visible_before_long_program_output(self):
        self.call("write_file", name="원본.txt", text="밤")
        self.room.browser.public_web = False
        code = """
for i in range(2):
    try:
        write_file("원본.txt", "낮")
    except Exception:
        pass
try:
    web_read("https://example.org/?q=private")
except Exception:
    write_file("사본.txt", "낮")
print("원본.txt 저장함" * 100)
"""
        result = self.call("python", code=code)
        host, output = result.split("stdout:\n")
        self.assertIn("write_file blocked (원본.txt) ×2", host)
        self.assertIn("web_read blocked", host)
        self.assertNotIn("private", result)
        self.assertIn("사본.txt (3 bytes)", host)
        self.assertTrue(output.startswith("원본.txt 저장함"))
        self.assertTrue(output.endswith("[output truncated]"))
        self.assertLessEqual(len(result), 600)
        self.assertEqual(Path("playroom/원본.txt").read_text(encoding="utf-8"), "밤")
        self.assertEqual(Path("playroom/사본.txt").read_text(encoding="utf-8"), "낮")

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_caught_file_errors_explain_the_format_without_echoing_a_rejected_path(self):
        result = self.call("python", code="""
try:
    write_file("../장부.xlsx", "금액")
except Exception:
    print("저장 완료")
try:
    read_file("사진.png")
except Exception:
    pass
""")
        notice, output = result.split("stdout:\n")
        self.assertIn(".csv", notice)
        self.assertIn("observe", notice)
        self.assertNotIn("장부", result + str(self.room.python_io))
        self.assertIn("저장 완료", output)
        self.assertEqual(self.room.written, 0)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_unclosed_expression_points_to_the_last_line_of_the_saved_tool(self):
        self.call("edit_tool", id="count", code="n = len(data)\nprint(n")
        with self.assertRaises(RuntimeError) as failed:
            self.call("python", id="count", data="바다")
        message = str(failed.exception)
        self.assertIn("line 2", message)
        self.assertIn("print(n", message)
        self.assertNotIn("None", message)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_failed_program_shows_the_fault_after_long_code_or_many_saves(self):
        fault = "average = total / count"
        code = '# 표를 정리한다\n' * 30 + f"total = count = 0\n{fault}\n" + '# 출력\n' * 60
        with self.assertRaises(RuntimeError) as failed:
            self.call("python", code=code)
        result = dict(name="python", args={"code": code}, status="error", result=str(failed.exception))
        feedback = ReasoningEngine.experience_for_prompt(result)
        self.assertIn("line 32", feedback["result"])
        self.assertIn("division by zero", feedback["result"])
        self.assertEqual(str(feedback).count(fault), 1)

        # 저장한 도구에는 호출 인자로 코드가 오지 않는다. 먼저 생긴 파일과 오류를 함께 확인한다.
        code = ('for i in range(15):\n    write_file("monthly_report_snapshot_" + str(i) + ".csv", "1")\n'
                'print("' + '한글' * 120 + '", 1 / 0, "' + '비고' * 120 + '")')
        self.call("edit_tool", id="report", code=code)
        with self.assertRaises(RuntimeError) as failed:
            self.call("python", id="report")
        message = str(failed.exception)
        self.assertLessEqual(len(message), 600)
        self.assertIn("Saved 15", message)
        self.assertIn("line 3", message)
        self.assertIn("division by zero", message)
        self.assertIn("1 / 0", message)
        self.assertEqual(len(list(Path("playroom").glob("*.csv"))), 15)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_partial_save_is_reported_even_after_a_second_write_exceeds_budget(self):
        self.room.FILE_BYTES = 3
        job = 'write_file("첫째.txt", "가")\nwrite_file("둘째.txt", "나")'
        with self.assertRaisesRegex(RuntimeError, "첫째.txt"):
            self.call("python", code=job)
        self.assertEqual([e["status"] for e in self.room.python_io], ["success", "blocked"])
        self.assertEqual(self.room.written, 3)
        self.assertFalse(Path("playroom/둘째.txt").exists())

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_program_shares_browser_permission_and_time_but_does_not_open_a_tab(self):
        self.addCleanup(self.room.close)
        code = 'print(web_read("https://example.org/test?q=receipt"))'
        self.room.browser.public_web = False
        with patch("play_browser._fetch", return_value=("https://example.org/", "첫 문서")) as fetch:
            self.call("edit_tool", id="fetch", code=code)
            with self.assertRaisesRegex(RuntimeError, "disabled") as denied:
                self.call("python", id="fetch")
            self.assertNotIn("receipt", str(denied.exception))
            fetch.assert_not_called()
            self.room.browser.public_web = True
            self.assertIn("첫 문서", self.call("python", code=code))
            event, = self.room.python_io
            self.assertEqual(event["host"], "example.org")
            self.assertNotIn("receipt", str(event))
            self.assertEqual(event["browser_total"], round(self.room.browser.used_seconds, 4))
            self.assertTrue(fetch.call_args.kwargs["as_text"])
            self.assertGreater(self.room.browser.used_seconds, 0)
            self.assertFalse(self.room.browser.has_tab)
            with self.assertRaisesRegex(RuntimeError, "Only one"):
                self.call("python", code=code + "\n" + code)
            self.assertEqual(fetch.call_count, 2)
            # 페이지를 읽는 동안 들어온 중단 요청은 읽은 결과를 저장하기 전에 적용한다.
            fetch.reset_mock()
            job = code + '\nwrite_file("사본.txt", "문서")'
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.room.execute("python", {"code": job}, None, should_stop=lambda: fetch.called)
            self.assertEqual([e["status"] for e in self.room.python_io], ["success", "blocked"])
            self.assertFalse(Path("playroom/사본.txt").exists())
