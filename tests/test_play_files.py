"""놀이방 사본의 이어 읽기와 원본 보호를 확인한다."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
import unittest

from play_files import TEXT_TYPES, image, run


class PlayFileTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def test_read_back_copy_after_retry(self):
        data = "<표>" + "수달" * 300 + "</표>"
        run("write", "표.xml", data)
        with self.assertRaises(FileExistsError):
            run("write", "표.xml", "다른 값")
        header, first = run("read", "표.xml").split("\n", 1)
        second = run("read", "표.xml", offset=int(header.split("=")[1])).split("\n", 1)[1]
        self.assertEqual(first + second, data)

    def test_wrong_type_points_to_a_supported_format_or_image_tool(self):
        with self.assertRaises(ValueError) as failed:
            run("write", "장부.xlsx", "항목,값")
        for suffix in TEXT_TYPES:
            self.assertIn(suffix, str(failed.exception))
        self.assertFalse(Path("playroom/장부.xlsx").exists())
        with self.assertRaisesRegex(ValueError, "observe"):
            run("read", "사진.png")

    def test_list_pages_keep_file_names_whole(self):
        names = [f"{i:02}.txt" for i in range(12)] + [f"{i}-{'x' * 120}.xml" for i in range(6)]
        for name in names:
            run("write", name, "내용")
        first, *items = run("list").splitlines()
        self.assertGreater(len(items), 4)
        last, *rest = run("list", offset=int(first.split("=")[1])).splitlines()
        self.assertEqual(last, "next_offset=end")
        self.assertEqual(items + rest, sorted(names))
        self.assertIn("내용", run("read", rest[-1]))

    def test_korean_file_from_another_system_keeps_its_name_and_contents(self):
        separated = unicodedata.normalize("NFD", "방문.txt")
        run("write", separated, "첫날")
        self.assertIn("첫날", run("read", "방문.txt"))
        with self.assertRaises(FileExistsError):
            run("write", "방문.TXT", "다음 날")
        self.assertIn("첫날", run("read", separated))

    def test_stay_inside_playroom(self):
        for name in ("../facts.json", r"..\facts.json", "C:outside.txt", "job.py"):
            with self.assertRaises(ValueError):
                run("write", name, "test")
        Path("playroom").mkdir()
        Path("private.png").write_bytes(b"private")
        try:
            Path("playroom/view.png").symlink_to("../private.png")
        except OSError as error:
            self.skipTest(str(error))
        self.assertNotIn("view.png", run("list"))
        with self.assertRaises(PermissionError):
            image("view.png")


class PlayroomTests(unittest.TestCase):
    def test_budget_survives_restart_but_watch_does_not_recapture_desktop(self):
        from playroom import Playroom

        with TemporaryDirectory() as root, chdir(root):
            room = Playroom()
            room.execute("write_file", {"name": "표.txt", "text": "가"}, None)
            room.watch = "browser"
            restored = Playroom.load(room.snapshot())
            restored.FILE_BYTES = 3
            self.assertEqual(restored.watch, "off")
            with self.assertRaises(PermissionError):
                restored.execute("write_file", {"name": "표2.txt", "text": "나"}, None)
            self.assertFalse(Path("playroom/표2.txt").exists())
            self.assertIn("가", restored.execute("files", {"action": "read", "name": "표.txt"}, None))
