"""외부 서버에 접속하지 않고 공개 웹 요청과 Baby별 쿠키의 저장 범위를 확인한다."""

from contextlib import chdir
from http.client import HTTPResponse
from importlib.util import find_spec
from io import BytesIO
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from play_browser import Browser, BrowserUnavailable, COOKIE_PATH, load_cookies, prepare_browser
from play_files import MAX_TEXT_BYTES
from playroom import Playroom


def response(body="문서", *, cookies=(), location="", kind="text/plain", length=None):
    headers = ["HTTP/1.1 302 Found" if location else "HTTP/1.1 200 OK", f"Content-Type: {kind}"]
    if length is not None:
        headers.append(f"Content-Length: {length}")
    if location:
        headers.append(f"Location: {location}")
    headers.extend("Set-Cookie: " + c for c in cookies)
    raw = "\r\n".join(headers).encode() + b"\r\n\r\n" + body.encode()
    reply = HTTPResponse(Mock(makefile=Mock(return_value=BytesIO(raw))))
    reply.begin()
    return reply


class BrowserStateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch("config.ALLOW_PUBLIC_WEB", True))
        self.tls = self.enterContext(patch("play_browser.ssl.create_default_context")).return_value
        self.enterContext(patch("play_browser.socket.create_connection"))
        addresses = [(0, 0, 0, "", ("8.8.8.8", 443))]
        self.dns = self.enterContext(patch("play_browser.socket.getaddrinfo", return_value=addresses))
        self.conn = self.enterContext(patch("play_browser.HTTPSConnection")).return_value
        self.tab = Browser()
        self.addCleanup(self.tab.close)

    def cookie_headers(self):
        return [call.kwargs["headers"].get("Cookie", "") for call in self.conn.request.call_args_list]

    def test_only_explicit_setup_downloads_a_missing_browser_and_rechecks_launch(self):
        api, install = Mock(), Mock()
        launch = api.sync_playwright.return_value.start.return_value.chromium.launch
        missing = RuntimeError("Executable doesn't exist at /tmp/browser")
        launch.side_effect = [missing, missing, RuntimeError("Permission denied"), RuntimeError("Permission denied")]
        with patch.dict("sys.modules", {"playwright.sync_api": api}):
            with self.assertRaises(BrowserUnavailable) as tool:
                self.tab.run("home")
            self.assertIn("브라우저 준비", tool.exception.hint)
            self.assertNotIn("playwright", str(tool.exception))
            with self.assertRaises(BrowserUnavailable) as setup:
                prepare_browser(install)
            self.assertIn("실행 권한", setup.exception.hint)
            with self.assertRaises(BrowserUnavailable):
                prepare_browser(install)
        install.assert_called_once()
        self.assertEqual(install.call_args.args[0][1:], ["-m", "playwright", "install", "--only-shell", "chromium"])
        self.assertTrue(all(call.kwargs["chromium_sandbox"] for call in launch.call_args_list))

    def test_only_persistent_cookies_return_on_the_same_host_and_path_after_restart(self):
        base = "https://example.org"
        self.conn.getresponse.side_effect = [
            response(location="/room/page", cookies=(
                "colour=blue; Path=/room; Max-Age=600; Secure; HttpOnly", "session=private; Path=/",
            )),
            response(), response(), response(), response(),
            response(cookies=("colour=; Path=/room; Max-Age=0",)), response(),
        ]
        self.assertEqual(self.tab.web_read(base), "문서")
        self.assertFalse(self.tab.has_tab)
        self.assertGreater(self.tab.used_seconds, 0)
        self.assertNotIn("private", COOKIE_PATH.read_text(encoding="utf-8"))
        self.tab.close()
        self.tab.web_read(base + "/roommate")
        self.tab.web_read("https://other.example.org/room")
        restarted = Browser()
        self.addCleanup(restarted.close)
        restarted.web_read(base + "/room")
        restarted.web_read(base + "/room")
        restarted.web_read(base + "/room")
        self.assertEqual(self.cookie_headers(), ["", "colour=blue; session=private", "session=private", "",
                                                 "colour=blue", "colour=blue", ""])
        self.assertFalse(list(load_cookies()))

    def test_cross_host_redirect_keeps_cookie_data_out_of_the_next_request(self):
        self.conn.getresponse.side_effect = [
            response(location="https://docs.example.org/", cookies=("one=1; Domain=example.org",)),
            response(cookies=("two=2; Domain=example.org",)), response(),
        ]
        url, _ = self.tab._document("https://example.org/#표")
        self.assertEqual(url, "https://docs.example.org/#표")
        self.assertEqual([call.args[1] for call in self.conn.request.call_args_list], ["/", "/"])
        self.tab.web_read("https://example.org")
        self.assertEqual(self.cookie_headers(), ["", "", "one=1"])

    def test_corrupt_header_is_not_sent_or_shown_and_expired_state_is_skipped(self):
        row = ["example.org", "/", "key", "private\r\ninvalid", 2100000000]
        COOKIE_PATH.write_text(json.dumps([row]), encoding="utf-8")
        with self.assertRaises(ValueError) as failed:
            self.tab.web_read("https://example.org/")
        self.assertNotIn("private", str(failed.exception))
        self.dns.assert_not_called()
        row[3:] = ["expired", 1]
        COOKIE_PATH.write_text(json.dumps([row]), encoding="utf-8")
        self.conn.getresponse.return_value = response()
        self.tab.web_read("https://example.org/")
        self.assertEqual(self.cookie_headers(), [""])

    def test_code_gets_only_bounded_text_and_obeys_permissions_and_remaining_time(self):
        self.tab.public_web = False
        with self.assertRaises(PermissionError):
            self.tab.web_read("https://example.org/")
        self.tab.public_web = True
        with patch("config.ALLOW_PUBLIC_WEB", False), self.assertRaises(PermissionError):
            self.tab.web_read("https://example.org/")
        self.dns.assert_not_called()
        self.conn.getresponse.side_effect = [response("가" * MAX_TEXT_BYTES, kind="text/csv"), response(kind="image/png")]
        text = self.tab.web_read("https://example.org/")
        self.assertTrue(text.startswith("가") and text.endswith("[truncated]"))
        self.assertLessEqual(len(text.encode()), MAX_TEXT_BYTES)
        with self.assertRaises(ValueError):
            self.tab.web_read("https://example.org/")
        self.tab.limit_seconds = self.tab.used_seconds
        with self.assertRaises(PermissionError):
            self.tab.web_read("https://example.org/")
        self.assertEqual(self.dns.call_count, 2)

    def test_redirect_requires_a_fresh_public_address_check(self):
        self.conn.getresponse.return_value = response(location="https://other.example.org/")
        self.dns.side_effect = [self.dns.return_value, [(0, 0, 0, "", ("127.0.0.1", 443))]]
        with self.assertRaises(PermissionError):
            self.tab.web_read("https://example.org/")
        self.conn.request.assert_called_once()

    def test_incomplete_document_is_not_returned_as_complete_data(self):
        self.conn.getresponse.side_effect = [
            response("홍,500", kind="text/csv", length=20000),
            response("홍,5000", kind="text/csv", length=8),
        ]
        with self.assertRaisesRegex(RuntimeError, "Incomplete HTTP"):
            self.tab.web_read("https://example.org/")
        self.assertEqual(self.tab.web_read("https://example.org/"), "홍,5000")
        self.assertEqual(self.tab.request_attempts, 2)

    def test_disabled_search_and_stale_page_numbers_do_not_start_chromium(self):
        self.tab.public_web = False
        with patch.object(self.tab, "_start") as launch:
            with self.assertRaises(PermissionError):
                self.tab.run("search", "항구")
            for action in ("read", "click", "links"):
                with self.assertRaisesRegex(ValueError, "Open a page first"):
                    self.tab.run(action, 2)
        launch.assert_not_called()
        self.dns.assert_not_called()

    def test_browser_uses_url_for_open_and_query_for_search_with_the_same_web_limits(self):
        room = Playroom(browser=self.tab)
        address = {"action": "open", "url": "https://example.org/path?q=x"}
        search = {"action": "search", "query": "sea birds"}
        self.tab.public_web = False
        with self.assertRaisesRegex(PermissionError, "disabled"):
            room.execute("browser", address, None)
        self.tab.public_web = True
        with patch.object(self.tab, "_start"):
            with self.assertRaisesRegex(PermissionError, "interrupted"):
                room.execute("browser", search, None, should_stop=lambda: True)
            with self.assertRaisesRegex(PermissionError, "HTTPS"):
                room.execute("browser", dict(address, url="http://example.org/"), None)
        self.dns.assert_not_called()

        self.tab._page = Mock()
        self.tab._page.evaluate.return_value = ("문서", [])
        self.conn.getresponse.side_effect = [response(), response()]
        self.assertEqual(room.execute("browser", address, None), "문서")
        self.assertEqual(room.execute("browser", search, None), "문서")
        self.assertEqual([c.args[1] for c in self.conn.request.call_args_list],
                         ["/path?q=x", "/html/?q=sea%20birds"])
        self.tab.limit_seconds = self.tab.used_seconds
        with self.assertRaisesRegex(PermissionError, "time used up"):
            room.execute("browser", address, None)
        self.assertEqual(self.tab.request_attempts, 2)

    def test_browser_requires_an_unambiguous_destination_before_launch(self):
        room = Playroom(browser=self.tab)
        url = "https://example.org/private"
        with patch.object(self.tab, "_start") as launch:
            for args in [
                dict(url=url), dict(action="search", url=url), dict(action="open", query="text"),
                dict(action="open", url=url, value="https://other.example.org/"),
                dict(action="open", url=url, should_stop=False), dict(action="read", url=url),
                dict(action="open", url=None), dict(action="search", query=["words"]),
            ]:
                with self.subTest(args=args), self.assertRaisesRegex(TypeError, 'open.*url.*search.*query') as error:
                    room.execute("browser", args, None)
                self.assertNotIn(url, str(error.exception))
        launch.assert_not_called()
        self.dns.assert_not_called()
        self.assertEqual(self.tab.request_attempts, 0)

    def test_blocking_the_next_address_does_not_hide_the_first_request(self):
        self.conn.getresponse.return_value = response(location="https://other.example.org/")
        self.dns.side_effect = [self.dns.return_value, [(0, 0, 0, "", ("127.0.0.1", 443))]]
        with patch.object(self.tab, "_start"), self.assertRaisesRegex(RuntimeError, "after an HTTP request"):
            Playroom(browser=self.tab).execute("browser", {"action": "search", "value": "항구"}, None)
        self.conn.request.assert_called_once()
        self.assertEqual(self.tab.request_attempts, 1)

    def test_same_timeout_distinguishes_dns_failure_from_waiting_for_a_redirected_page(self):
        room = Playroom(browser=self.tab)
        args = dict(action="open", url="https://example.org/")
        self.conn.getresponse.side_effect = [response(location="/other"), TimeoutError()]
        with patch.object(self.tab, "_start"):
            with self.assertRaisesRegex(RuntimeError, "attempts: 2.*TimeoutError"):
                room.execute("browser", args, None)
            self.dns.side_effect = TimeoutError()
            with self.assertRaisesRegex(RuntimeError, "attempts: 0.*TimeoutError"):
                room.execute("browser", args, None)
        self.assertEqual(self.conn.request.call_count, 2)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_timeout_after_a_save_reports_both_the_file_and_the_web_attempt(self):
        room = Playroom(browser=self.tab)
        self.conn.getresponse.side_effect = TimeoutError()
        job = {"code": 'write_file("result.txt", "42")\nprint(web_read("https://example.org/"))'}
        with self.assertRaisesRegex(RuntimeError, "attempts: 1.*TimeoutError") as error:
            room.execute("python", job, None)
        self.assertIn("Saved 1: result.txt", str(error.exception))
        self.assertEqual(str(error.exception).count("HTTP request attempts"), 1)
        self.conn.request.assert_called_once()

    def test_stopping_while_starting_or_connecting_prevents_the_search_request(self):
        room = Playroom(browser=self.tab)
        search = {"action": "search", "value": "항구"}
        with patch.object(self.tab, "_start") as launch:
            with self.assertRaisesRegex(PermissionError, "interrupted"):
                room.execute("browser", search, None, should_stop=lambda: launch.called)
            self.dns.assert_not_called()
            with self.assertRaisesRegex(PermissionError, "interrupted"):
                room.execute("browser", search, None, should_stop=lambda: self.tls.wrap_socket.called)
        self.dns.assert_called_once()
        self.conn.request.assert_not_called()
        self.assertEqual(self.tab.request_attempts, 0)

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_stopping_after_code_sent_a_request_cancels_only_the_redirect(self):
        self.conn.getresponse.return_value = response(location="https://other.example.org/")
        room = Playroom(browser=self.tab)
        job = {"code": 'print(web_read("https://example.org/"))'}
        with self.assertRaisesRegex(RuntimeError, "Redirect not followed"):
            room.execute("python", job, None, should_stop=lambda: self.conn.getresponse.called)
        self.dns.assert_called_once()
        self.conn.request.assert_called_once()
        self.assertEqual(room.python_io[0]["status"], "error")
