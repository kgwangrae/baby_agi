"""외부 주소를 쓰지 않고 실제 TLS 연결과 두 앱의 대기열을 확인한다."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from itertools import count
import json
import ssl
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

from interaction import DeliveryUnknown
import lan_chat
from web.session import Session


@unittest.skipUnless(getattr(ssl, "HAS_PSK", False), "TLS 1.3 공유 키를 지원하는 Python 3.13 이상 필요")
class LanTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.requests = count()

    def act(self, ui, action, **args):
        ui.action(dict(action=action, id=str(next(self.requests)), **args))

    def start(self, name, limit=24):
        ui = Session()
        self.addCleanup(ui.close)
        self.act(ui, "start", observe=False, name=name, lan=True, send_limit=limit)
        ui.report("state", dict(body_state={}, eyes_enabled=False))
        return ui

    def until(self, check):
        end = time.monotonic() + 4
        while not check():
            if time.monotonic() > end:
                self.fail("대화방 상태가 제때 바뀌지 않았습니다.")
            time.sleep(0.01)

    def link(self, ui, name):
        return next((p for p in ui.snapshot(0)["lan"]["links"] if p["name"] == name), None)

    def pair(self, host, guest):
        invitation = host.invite("127.0.0.1")
        host_name, guest_name = host.room.name, guest.room.name
        self.act(guest, "lan_connect", code=invitation["code"])
        self.until(lambda: self.link(host, guest_name) and self.link(guest, host_name))
        self.assertFalse(host.snapshot(0)["lan"]["invite"])
        for ui in host, guest:
            self.assertNotIn(invitation["code"].split("/")[1], json.dumps(ui.snapshot(0)))
            self.assertNotIn("127.0.0.1", json.dumps(ui.chat_options()))
        self.act(host, "lan_approve", link=self.link(host, guest_name)["id"])
        self.assertNotIn(guest_name, host.chat_options()["peers"])
        self.assertNotIn(host_name, guest.chat_options()["peers"])
        self.act(guest, "lan_approve", link=self.link(guest, host_name)["id"])
        self.until(lambda: guest_name in host.chat_options()["peers"] and host_name in guest.chat_options()["peers"])

    def test_only_approved_direct_peers_can_speak_and_receipt_means_immediate_input(self):
        sun, moon, star = self.start("해", 1), self.start("달"), self.start("별")
        self.pair(sun, moon)
        self.pair(sun, star)
        self.assertEqual(moon.chat_options()["peers"], ["해"])
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(moon.deliver, "해", "배 볼래?")
            second = workers.submit(sun.deliver, "달", "바다\n보여?")
            self.assertTrue(first.result() and second.result())
        self.assertEqual(sun.interruption(autonomous=True), "input")
        self.assertEqual(sun.get_and_clear(), "배 볼래?")
        self.assertEqual(sun.chat_options()["reply_to"], "달")
        self.assertEqual(sun.input_channel, "direct")
        self.assertEqual(moon.get_and_clear(), "바다\n보여?")
        self.assertEqual(star.get_and_clear(), "")
        with self.assertRaisesRegex(ValueError, "전송 한도"):
            sun.deliver("별", "새 이야기")

    def test_lost_receipt_counts_once_and_does_not_replay_the_message(self):
        a, b = self.start("해"), self.start("달")
        self.pair(a, b)
        link = self.link(a, "달")["id"]

        def disconnect_after_accepting(*args):
            accepted = b._enqueue_peer(*args)
            self.act(a, "lan_drop", link=link)
            return accepted

        with patch.object(b.room, "_enqueue", disconnect_after_accepting), self.assertRaises(DeliveryUnknown):
            a.deliver("달", "들렸어?")
        self.assertEqual(a.chat_options()["used"], 1)
        self.assertEqual(b.get_and_clear(), "들렸어?")
        self.assertEqual(b.get_and_clear(), "")

    def test_wrong_key_cancel_and_rejection_do_not_create_a_peer(self):
        a, b = self.start("해"), self.start("달")
        for ip in ("0.0.0.0", "203.0.113.1", "localhost", "100.128.0.1"):
            with self.assertRaises(ValueError):
                a.invite(ip)
        invitation = a.invite("127.0.0.1")
        code = invitation["code"]
        self.act(b, "lan_connect", code=code[:-1] + ("1" if code[-1] == "0" else "0"))
        self.until(lambda: not b.snapshot(0)["lan"]["connecting"])
        self.assertFalse(a.snapshot(0)["lan"]["links"])
        self.act(b, "lan_connect", code=code)
        self.until(lambda: self.link(a, "달") and self.link(b, "해"))
        old = self.link(a, "달")["id"]
        self.act(a, "lan_drop", link=old)
        self.until(lambda: not self.link(b, "해"))
        with self.assertRaises(ValueError):
            self.act(a, "lan_approve", link=old)
        other = a.invite("127.0.0.1")
        self.act(a, "lan_cancel", link=other["id"])
        self.act(b, "lan_connect", code=other["code"])
        self.until(lambda: not b.snapshot(0)["lan"]["connecting"])
        self.assertFalse(a.snapshot(0)["lan"]["links"])

    def test_pause_refuses_new_words_and_quit_keeps_already_accepted_input(self):
        a, b = self.start("해"), self.start("달")
        self.pair(a, b)
        self.act(a, "pause_chat", paused=True)
        with self.assertRaises(ValueError):
            b.deliver("해", "기다릴게")
        self.assertEqual(b.chat_options()["used"], 0)
        self.act(a, "pause_chat", paused=False)
        self.act(a, "send", speaker="달", text="같은 말")
        self.assertTrue(b.deliver("해", "같은 말"))
        self.assertEqual(a.snapshot(0)["pending"], ["달 · 직접 입력 · 같은 말", "달 · 기기 간 연결 · 같은 말"])
        self.assertEqual(a.get_and_clear(), "같은 말")
        self.assertFalse(a.chat_options()["reply_to"])
        self.act(a, "quit")
        self.assertEqual(a.get_and_clear(), "같은 말")
        self.assertIsNone(a.get_and_clear())
        self.until(lambda: not b.chat_options()["peers"])

    def test_pausing_while_waiting_for_a_name_cancels_the_pending_request(self):
        a, b = self.start("해"), self.start("달")
        code = a.invite("127.0.0.1")["code"]
        waiting, resume = Event(), Event()
        frame = lan_chat._frame

        def delayed_hello(**message):
            if message.get("hello") == "달":
                waiting.set()
                resume.wait(4)
            return frame(**message)

        with patch.object(lan_chat, "_frame", delayed_hello):
            self.act(b, "lan_connect", code=code)
            try:
                self.assertTrue(waiting.wait(3))
                self.until(lambda: a.snapshot(0)["lan"]["connecting"])
                self.act(a, "pause_chat", paused=True)
                self.act(a, "pause_chat", paused=False)
            finally:
                resume.set()
        self.until(lambda: not b.snapshot(0)["lan"]["connecting"] and not self.link(b, "해"))
        self.assertIsNone(self.link(a, "달"))
        self.pair(a, b)

    def test_reconnecting_under_the_same_name_does_not_inherit_an_unfinished_reply(self):
        a, b = self.start("해"), self.start("달")
        self.pair(a, b)
        self.assertTrue(b.deliver("해", "나야"))
        b.close()
        self.until(lambda: not self.link(a, "달"))
        other = self.start("달")
        self.pair(a, other)
        self.assertEqual(a.get_and_clear(), "나야")
        self.assertFalse(a.chat_options()["reply_to"])
        self.assertNotIn("달", a.chat_options()["peers"])
        self.act(a, "send", text="새 질문")
        self.assertEqual(a.get_and_clear(), "새 질문")
        self.assertIn("달", a.chat_options()["peers"])

    def test_expired_invitation_and_missing_psk_do_not_fall_back_to_plaintext(self):
        a = self.start("해")
        with patch("lan_chat._INVITE_SECONDS", 0):
            a.invite("127.0.0.1")
            self.until(lambda: not a.snapshot(0)["lan"]["invite"])
        with patch("ssl.HAS_PSK", False), self.assertRaisesRegex(ValueError, "TLS"):
            self.start("달")
