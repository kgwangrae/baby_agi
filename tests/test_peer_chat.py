"""여러 실행에서 서로 말을 걸고 늦게 온 답을 받는 경로를 실제 공동 파일로 확인한다."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
import unittest
from unittest.mock import patch

from peer_chat import ChatRoom


class ChatRoomTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.home))

    def join(self, name, room="놀이방"):
        peer = ChatRoom.join(room, name)
        self.addCleanup(peer.close)
        return peer

    def test_switch_recipient_and_return_to_a_late_answer(self):
        a, b, c = self.join("해"), self.join("달"), self.join("별")
        self.assertEqual(a.peers(), ["달", "별"])
        a.send("달", "같이 놀까?")
        self.assertIsNone(c.receive())
        self.assertEqual(b.receive(), ("해", "같이 놀까?"))
        a.send("별", "배를 봤어!\n너도 보이니?")
        self.assertEqual(c.receive(), ("해", "배를 봤어!\n너도 보이니?"))
        a.close()
        c.send("해", "빨간 배?")
        b.send("해", "응")
        a = self.join("해")
        with ThreadPoolExecutor(max_workers=1) as worker:
            self.assertEqual(worker.submit(a.receive).result(), ("별", "빨간 배?"))
        self.assertEqual(a.receive(), ("달", "응"))
        self.assertIsNone(a.receive())

    def test_new_arrival_can_receive_a_reply_to_their_first_message(self):
        from web.session import Session

        self.enterContext(chdir(self.home))
        ui = Session()
        ui.action(dict(action="start", id="1", observe=False, room="놀이방", name="해"))
        self.addCleanup(ui.room.close)
        self.addCleanup(ui.close)
        receive = ui.room.receive
        moon = self.join("달")
        star = None

        def receive_with_new_arrival():
            nonlocal star
            if star is None:
                star = self.join("별")
                star.send("해", "나도 같이 볼까?")
            return receive()

        with patch.object(ui.room, "receive", side_effect=receive_with_new_arrival):
            ui.report("state", dict(body_state={}, eyes_enabled=False))
            self.assertTrue(ui.wait(3))
            self.assertEqual(ui.get_and_clear(), "나도 같이 볼까?")
            self.assertEqual(ui.input_channel, "room")
            chat = ui.chat_options()
            self.assertIn(chat["reply_to"], chat["peers"])
            self.assertTrue(ui.deliver(chat["reply_to"], "같이 보자"))
            self.assertEqual(star.receive(), ("해", "같이 보자"))
            self.assertIsNone(moon.receive())

    def test_names_are_scoped_to_the_room_and_cannot_redirect_a_message(self):
        self.assertIsNone(ChatRoom.join("", ""))
        self.assertFalse((self.home / ".baby-agi").exists())
        with self.assertRaises(ValueError):
            ChatRoom.join("놀이방", "here")
        a = self.join("해", "../놀이방")
        with self.assertRaises(RuntimeError):
            self.join(unicodedata.normalize("NFD", "해"), unicodedata.normalize("NFD", "../놀이방"))
        b = self.join("해")
        self.assertEqual(b.peers(), [])
        for target in ("해", "달", ""):
            with self.assertRaises(ValueError):
                a.send(target, "안녕")
        self.assertIsNone(a.receive())
        self.assertIsNone(b.receive())
        files = list((self.home / ".baby-agi" / "rooms").glob("*.sqlite3"))
        self.assertEqual(len(files), 2)
        self.assertTrue(all("놀이방" not in file.name for file in files))
