"""놀이방의 읽기 전용 브라우저. 외부 전송은 직접 고른 HTTPS GET에 한정한다."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from html import escape
from http.client import HTTPException, HTTPSConnection
from http.cookiejar import Cookie, CookieJar
from ipaddress import ip_address
import json
from pathlib import Path
import re
import socket
import ssl
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.parse import parse_qs, quote, unquote, urljoin, urlsplit
from urllib.request import Request

import config
from play_files import MAX_TEXT_BYTES
from technical_log import log
from tools import replace_state_file


_HOME = "https://playroom.invalid/"
_PAGES = {
    _HOME: '<h1>놀이방</h1><a href="harbor">항구 관찰</a><p><a href="sky">밤하늘 관찰</a></p>',
    _HOME + "harbor": '<h1>항구</h1>',
    _HOME + "sky": '<h1>밤하늘</h1>',
}


def public_web_enabled() -> bool:
    return config.ALLOW_PUBLIC_WEB


class BrowserUnavailable(RuntimeError):
    """모델에는 실행 가능 여부를, 사용자에게는 해당 단계의 복구 방법을 전한다."""

    def __init__(self, reason: str, hint: str, *, missing: bool = False):
        super().__init__(reason)
        self.hint = hint
        self.missing = missing


def prepare_browser(install: Callable = subprocess.check_call) -> None:
    """설치·업데이트나 사용자의 준비 요청에서만 내려받는다. 실제 실행과 같은 조건으로 확인한다."""
    def check():
        with closing(Browser()) as browser:
            browser.public_web = False
            browser.run("home")

    try:
        check()
    except BrowserUnavailable as error:
        if not error.missing:
            raise
    else:
        return
    install([sys.executable, "-m", "playwright", "install", "--only-shell", "chromium"])
    check()


def _link(base: str, href: str) -> str:
    if href.startswith("#"):
        # urljoin은 문서 맨 위로 가는 빈 조각(#)을 버린다.
        return base.partition("#")[0] + href
    url = urljoin(base, href)
    p = urlsplit(url)
    if p.hostname in ("duckduckgo.com", "html.duckduckgo.com") and p.path == "/l/":
        return parse_qs(p.query).get("uddg", [url])[0]
    return url


# 원격 페이지는 문서 자체만 읽는다. 스크립트·폼·하위 요청을 막고 이미지와 영상도 직접 골라 연다.
_CSP = "default-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline'; img-src data:; media-src data: blob:"
_MAX_BYTES = 8 * 1024 * 1024
COOKIE_PATH = Path("web_cookies.json")
_COOKIE_LIMIT = 256
_StopCheck = Callable[[], bool] | None
BROWSER_ARGS = (
    'Use {"action":"open","url":"https://…"} or {"action":"search","query":"words"}. '
    'For click, scroll, read or links, use value for the number.'
)


def _valid_cookie(domain: str, path: str, name: str, value: str, expires: int | None) -> bool:
    return (
        all(isinstance(s, str) and s.isascii() and s.isprintable() for s in (domain, path, name, value))
        and len(domain) + len(path) + len(name) + len(value) <= 4096
        and re.fullmatch(r"\.?[a-z0-9][a-z0-9.:-]*", domain) is not None and path.startswith("/")
        and re.fullmatch(r"[!#$%&'*+.^_`|~a-zA-Z0-9-]+", name) is not None and ";" not in value
        and (expires is None or type(expires) is int and 0 <= expires <= 253402300799)
    )


def load_cookies(path: Path = COOKIE_PATH) -> CookieJar:
    """복원한 자료도 요청 헤더에 쓰기 전에 확인한다. 만료 시각이 없는 쿠키는 실행 중에만 쓴다."""
    cookies = CookieJar()
    try:
        info = path.lstat()
    except FileNotFoundError:
        return cookies
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 3 * 1024 * 1024:
        raise ValueError("웹 쿠키는 3 MiB 이내의 연결되지 않은 일반 파일만 사용할 수 있어요.")
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or len(entries) > _COOKIE_LIMIT:
            raise ValueError
        for row in entries:
            if not isinstance(row, list) or len(row) != 5 or not _valid_cookie(*row) or row[4] is None:
                raise ValueError
            domain, route, name, value, expiry = row
            if expiry > time.time():
                cookies.set_cookie(Cookie(
                    version=0, name=name, value=value, port=None, port_specified=False, domain=domain,
                    domain_specified=domain.startswith("."), domain_initial_dot=domain.startswith("."),
                    path=route, path_specified=True, secure=True, expires=expiry, discard=False,
                    comment=None, comment_url=None, rest={},
                ))
    except (ValueError, RecursionError):
        raise ValueError("웹 쿠키 파일을 읽을 수 없어요. 쿠키를 초기화하거나 백업에서 복원하세요.") from None
    return cookies


def _host_cookies(cookies: CookieJar, request: Request) -> CookieJar:
    # 상위 도메인으로 범위를 넓히거나 다른 호스트의 쿠키를 지우지 못하게 호스트별로 처리한다.
    local = CookieJar()
    for item in cookies:
        if item.domain.removeprefix(".") == request.host:
            local.set_cookie(item)
    local.add_cookie_header(request)
    return local


def _remember_cookies(cookies: CookieJar, local: CookieJar, request: Request, response) -> None:
    if not response.headers.get("Set-Cookie"):
        return
    local.extract_cookies(response, request)
    for item in list(cookies):
        if item.domain.removeprefix(".") == request.host:
            cookies.clear(item.domain, item.path, item.name)
    for item in local:
        if (item.version == 0 and item.domain.removeprefix(".") == request.host
                and _valid_cookie(item.domain, item.path, item.name, item.value, item.expires)):
            cookies.set_cookie(item)
    cookies.clear_expired_cookies()
    for item in list(cookies)[:-_COOKIE_LIMIT]:
        cookies.clear(item.domain, item.path, item.name)
    records = [[c.domain, c.path, c.name, c.value, c.expires] for c in cookies if not c.discard]
    if not records and not COOKIE_PATH.exists():
        return
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=".", prefix=".web-cookies-", delete=False)
    path = Path(temp.name)
    try:
        with temp:
            json.dump(records, temp)
        replace_state_file(path, COOKIE_PATH)
    finally:
        path.unlink(missing_ok=True)


def _connect(host: str, request_time_left: Callable[[], float]) -> socket.socket:
    # IPv6 경로만 막힌 장비에서도 같은 시간 한도 안에서 다음 주소를 시도한다.
    # 이름을 다시 조회하지 않고 이번에 검사한 IP에만 연결한다.
    request_time_left()
    addresses = [ip_address(a[4][0]) for a in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
    if not addresses or any(not a.is_global or a.is_multicast for a in addresses):
        raise PermissionError("Not a public address.")
    for i, address in enumerate(addresses):
        remaining = request_time_left()
        try:
            return socket.create_connection((str(address), 443), timeout=remaining / (len(addresses) - i))
        except OSError:
            if i == len(addresses) - 1:
                raise
    raise TimeoutError("Browser time elapsed.")


def _fetch(url: str, deadline: float, cookies: CookieJar, *, on_request: Callable[[], None],
           as_text: bool = False, should_stop: _StopCheck = None) -> tuple[str, str]:
    """새 연결마다 공개 주소를 확인한다. 검사한 IP로 접속하고 원래 호스트명으로 인증서를 검증한다."""
    if not public_web_enabled():
        raise PermissionError("Public web is disabled in config.py.")

    # Chromium 시작·주소 조회·TLS 연결을 기다리는 사이에 중단됐을 수 있다.
    # 이미 보낸 첫 요청과 아직 보내지 않은 다음 요청을 구분한다.
    def request_time_left() -> float:
        if should_stop and should_stop():
            if redirects:
                raise RuntimeError("Task interrupted after a web request. Redirect not followed.")
            raise PermissionError("Task interrupted before sending the web request.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Browser time elapsed.")
        return remaining

    for redirects in range(5):
        p = urlsplit(url)
        if p.scheme != "https" or not p.hostname or p.username is not None or p.port not in (443, None):
            raise PermissionError("Use a public HTTPS address without credentials.")
        host = p.hostname.encode("idna").decode("ascii")
        tls = ssl.create_default_context()
        with _connect(host, request_time_left) as sock:
            remaining = request_time_left()
            sock.settimeout(remaining)
            with closing(HTTPSConnection(host, timeout=remaining)) as conn:
                conn.sock = tls.wrap_socket(sock, server_hostname=host)
                path = quote(p.path or "/", safe="/%:;,@=+-")
                if p.query:
                    path += "?" + quote(p.query, safe="&%=:;/+,@?")
                request = Request(f"https://{host}{path}", headers={"User-Agent": "BabyPlayroom/1.0"})
                local = _host_cookies(cookies, request)
                if len(request.get_header("Cookie", "")) > 8192:
                    request.remove_header("Cookie")
                conn.sock.settimeout(request_time_left())
                on_request()
                conn.request("GET", path, headers=dict(request.header_items()))
                with conn.getresponse() as response:
                    _remember_cookies(cookies, local, request, response)
                    location = response.getheader("Location")
                    if response.status in (301, 302, 303, 307, 308) and location:
                        url = urljoin(url, location)
                        # 이동할 주소가 구역을 지정하지 않으면 원래 위치를 이어 간다(RFC 9110 §10.2.2).
                        if p.fragment and "#" not in location:
                            url += "#" + p.fragment
                        continue
                    if response.status != 200:
                        raise ValueError(f"HTTP {response.status}")
                    kind = response.headers.get_content_type()
                    data = bytearray()
                    limit = MAX_TEXT_BYTES if as_text else _MAX_BYTES
                    while len(data) <= limit:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Browser time elapsed.")
                        if conn.sock:
                            conn.sock.settimeout(remaining)
                        chunk = response.read1(min(65536, limit + 1 - len(data)))
                        if not chunk:
                            # read1은 Content-Length를 채우지 못한 채 끊겨도 빈 바이트를 반환한다.
                            if response.length:
                                raise RuntimeError("Incomplete HTTP response. Connection ended early.")
                            break
                        data.extend(chunk)
        if as_text:
            if kind not in ("text/html", "text/plain", "application/xml", "text/xml", "text/csv", "application/json"):
                raise ValueError("Use an HTML, text, XML, CSV or JSON document.")
            text = data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
            raw = text.encode("utf-8")
            if max(len(raw), len(data)) > limit:
                suffix = "\n[truncated]"
                text = raw[:limit - len(suffix)].decode("utf-8", errors="ignore") + suffix
            return url, text
        if len(data) > _MAX_BYTES:
            raise ValueError("Page exceeds 8 MiB.")
        if kind in ("image/png", "image/jpeg", "image/webp", "image/gif", "video/webm", "video/mp4"):
            tag = "video muted controls" if kind.startswith("video") else "img"
            return url, f'<{tag} src="data:{kind};base64,{b64encode(data).decode()}">'
        if kind not in ("text/html", "text/plain", "application/xml", "text/xml"):
            raise ValueError("Unsupported document type.")
        text = data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
        return url, text if kind == "text/html" else f"<pre>{escape(text)}</pre>"
    raise ValueError("Too many redirects.")


# 외부 연결 없이도 움직이는 장면을 실제로 재생·정지하고 다시 볼 수 있다.
_DEMO = """sky => {
    const c = document.createElement('canvas'), g = c.getContext('2d'), v = document.querySelector('video');
    c.width = 720; c.height = 360;
    function draw() {
        const t = v.currentTime, x = (t * 12 + 80) % 820 - 45;
        g.fillStyle = sky ? '#142134' : '#bde3fa'; g.fillRect(0, 0, 720, 360);
        g.fillStyle = sky ? '#0d152a' : '#287296'; g.fillRect(0, 215, 720, 145);
        g.fillStyle = '#fff7cf';
        if (sky) {
            for (let i = 0; i < 90; i++) g.fillRect((i * 179) % 720, (i*i * 43) % 212, 2, 2);
            g.beginPath(); g.arc(x, 150 - 80 * Math.sin(x/230), 24, 0, 2*Math.PI); g.fill();
        } else {
            const y = 222 + 3 * Math.sin(2*t);
            g.beginPath(); g.moveTo(x, y); g.lineTo(x, y-60); g.lineTo(x+40, y); g.fill();
            g.fillStyle = '#ad4c39'; g.fillRect(x-14, y+3, 62, 9);
            g.fillStyle = '#9dd6f5';
            for (let i = 0; i < 80; i++) g.fillRect((i*137 + t*8) % 720, 234+(i*73)%124, 25, 2);
        }
        if (!v.paused) requestAnimationFrame(draw);
    }
    v.onplay = draw; v.srcObject = c.captureStream(10); draw();
}"""

# 화면의 링크와 별개로 원문은 긴 한 문단도 끝까지 읽을 수 있다.
# 다음 판단에 들어가는 도구 결과 600자 안에서 주소와 링크를 뺀 만큼씩 돌려준다.
_VIEW = r"""([url, offset, linkStart]) => {
    const visible = r => r.bottom > 0 && r.top < innerHeight && r.width && r.height;
    // 한글 경로도 같은 문서인지 비교할 때 브라우저가 해석한 주소를 양쪽에 쓴다.
    const here = new URL(url).href.split('#', 1)[0];
    // 같은 문서에서는 스크롤해도 번호를 유지한다. links로 화면 밖과 여섯 번째 이후도 찾는다.
    const links = [], labels = [];
    const elements = document.querySelectorAll('a[href],img[src],video[src],source[src]');
    for (let i = Math.max(0, linkStart - 1); i < elements.length; i++) {
        const e = elements[i];
        if (!linkStart && !visible(e.getBoundingClientRect()) && e.tagName !== 'SOURCE') continue;
        const href = e.getAttribute('href') || e.getAttribute('src');
        if (!href || href.length > 4096 || !URL.canParse(href, url)) continue;
        const target = new URL(href, url);
        if (target.protocol !== 'https:') continue;
        if (links.length === 5) {
            labels.push('next_links=' + (i+1));
            break;
        }
        const name = (e.innerText || e.alt || '').trim() || e.tagName;
        labels.push('['+(i+1)+'] '+Array.from(name).slice(0,36).join(''));
        const section = target.href.startsWith(here + '#');
        links.push([i+1, section ? target.href.slice(here.length) : target.href]);
    }
    const v = document.querySelector('video');
    const media = v ? (v.paused ? ' paused ' : ' playing ') + v.currentTime.toFixed(1)+'s' : '';
    const head = Array.from(url).slice(0,110).join('') + media + '\n' + labels.join(' ') + '\n';
    // Python의 600자 제한은 유니코드 문자 수, slice 위치는 JS의 UTF-16 단위다.
    const space = 570 - Array.from(head).length;
    let part;
    if (linkStart) {
        part = links.length ? '' : 'No more links.';
    } else if (offset === null) {
        const bottom = Math.max(0, (document.scrollingElement || document.documentElement).scrollHeight - innerHeight);
        part = 'View ' + Math.round(scrollY) + '/' + bottom + ' px';
    } else {
        const t = document.body.innerText;
        if (offset > 0 && /[\uDC00-\uDFFF]/.test(t[offset])) offset--;
        let stop = Math.min(t.length, offset + space);
        if (stop < t.length && /[\uDC00-\uDFFF]/.test(t[stop])) stop--;
        part = 'next_offset=' + (stop < t.length ? stop : 'end') + '\n' + t.slice(offset,stop);
    }
    return [head + part, links];
}"""


class Browser:
    def __init__(self, used_seconds: float = 0, limit_seconds: float = 0):
        self._used = used_seconds
        self.request_attempts = 0
        self.document_number = 0
        self.limit_seconds = limit_seconds
        self.public_web = public_web_enabled()
        self._cookies = None
        self._worker = None
        self._started = time.monotonic()
        self._busy = False
        self._playing_until = 0.0
        self._driver = self._page = None
        self._url = ""
        self._links = {}

    @property
    def used_seconds(self) -> float:
        now = time.monotonic()
        elapsed = (now if self._busy else min(self._playing_until, now)) - self._started
        # 한도를 낮춰도 이미 쓴 시간은 되돌리지 않는다.
        return max(self._used, min(self.limit_seconds or float("inf"), self._used + elapsed))

    def _remaining(self) -> float:
        return max(0.0, (self.limit_seconds or float("inf")) - self.used_seconds)

    @property
    def has_tab(self) -> bool:
        return self._page is not None

    @property
    def playing(self) -> bool:
        return self.has_tab and time.monotonic() < self._playing_until

    @property
    def seconds_to_limit(self) -> float:
        """쉬는 동안에는 재생 중인 시간만 한도를 소진한다."""
        if self.limit_seconds and self.has_tab:
            remaining = self._remaining()
            if not remaining or self.playing:
                return remaining
        return float("inf")

    def _mark(self, busy: bool):
        # 동작과 재생이 겹친 시간은 한 번만 센다. 탭을 열어만 두면 시간이 늘지 않는다.
        self._used = self.used_seconds
        self._busy = busy
        self._started = time.monotonic()

    def _call(self, operation, *args):
        # Playwright가 유지하는 이벤트 루프와 Windows OCR의 asyncio.run을 분리한다.
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="play-browser")
        return self._worker.submit(operation, *args).result()

    def close(self):
        if self._worker is not None:
            try:
                self._call(self._dispose)
            finally:
                self._worker.shutdown()
                self._worker = None

    def _dispose(self):
        self._mark(False)
        driver = self._driver
        self._driver = self._page = None
        self._url = ""
        self._links = {}
        self._playing_until = 0.0
        if driver:
            driver.stop()

    def _start(self):
        try:
            from playwright.sync_api import sync_playwright
        except (ImportError, OSError) as exc:
            raise BrowserUnavailable(
                "Browser unavailable. The user needs to update the environment.",
                "Playwright를 불러오지 못했어요. 앱을 종료하고 README의 ‘구동 환경 세팅’에서 업데이트 절차를 따르세요.",
            ) from exc
        try:
            self._driver = sync_playwright().start()
            browser = self._driver.chromium.launch(chromium_sandbox=True, timeout=12000)
            context = browser.new_context(offline=True, accept_downloads=False, service_workers="block")
            context.route("**/*", lambda route: route.abort())
            self._page = context.new_page()
            self._page.set_default_timeout(5000)
        except Exception as exc:
            self._dispose()
            if "Executable doesn't exist" in str(exc):
                raise BrowserUnavailable(
                    "Browser unavailable. The user needs to install Chromium.",
                    "현재 Playwright에 맞는 Chromium이 없어요. 상태 → 모델 파일과 브라우저 → 브라우저 준비를 누르세요.",
                    missing=True,
                ) from exc
            log.info("놀이방 브라우저 시작 실패", exc_info=True)
            raise BrowserUnavailable(
                "Browser unavailable. Sandboxed startup failed.",
                "Chromium을 격리된 환경에서 실행하지 못했어요. 실행 권한과 technical_logs/baby.log를 확인하세요.",
            ) from exc

    def _count_request(self):
        # 전송 도중 끊겨도 주소가 이미 나갔을 수 있다. 도메인 조회와 TLS 연결은 세지 않는다.
        self.request_attempts += 1

    def _check_web(self):
        if not self.public_web or not public_web_enabled():
            raise PermissionError("Public web is disabled for this session.")

    def _document(self, url: str, *, as_text: bool = False, should_stop: _StopCheck = None) -> tuple[str, str]:
        if not isinstance(url, str) or not url or len(url) > 4096:
            raise ValueError("Supply a URL up to 4096 characters.")
        try:
            if self._cookies is None:
                self._cookies = load_cookies()
            deadline = time.monotonic() + min(10, self._remaining())
            return _fetch(url, deadline, self._cookies, on_request=self._count_request,
                          as_text=as_text, should_stop=should_stop)
        except PermissionError:
            raise
        except (HTTPException, OSError, LookupError) as error:
            raise RuntimeError(f"Could not load page ({type(error).__name__}).") from error

    def web_read(self, url: str, *, should_stop: _StopCheck = None) -> str:
        """자작 도구도 같은 쿠키와 남은 시간으로 본문만 읽는다. 열린 탭은 바꾸지 않는다."""
        return self._call(self._web_read, url, should_stop)

    def _web_read(self, url: str, should_stop: _StopCheck) -> str:
        self._check_web()
        with self._meter():
            return self._document(url, as_text=True, should_stop=should_stop)[1]

    def _open(self, url: str, should_stop: _StopCheck = None):
        local = isinstance(url, str) and url in _PAGES
        if not local:
            self._check_web()
        if self._page is None:
            self._start()
        if local:
            body = _PAGES[url]
            if url != _HOME:
                body += '<video muted width="720" height="360"></video><p><a href="/">놀이방</a></p>'
            elif self.public_web:
                body += '<p>공개 웹 검색(search)에는 query로 검색어를, 주소 열기(open)에는 url로 HTTPS 주소를 입력하세요.</p>'
        else:
            # 새 자료가 도착하기 전에 연결이 끊겨도 기존 페이지와 관찰은 유효하다.
            url, body = self._document(url, should_stop=should_stop)
        # 고정된 내부 주소만 Chromium에 전달한다. HTML 속 URL은 곧바로 접속하지 않는다.
        # 외부 문서의 자동 새로고침은 오프라인 탭도 오류 화면으로 바꿀 수 있다.
        policy = _CSP if local else _CSP + "; sandbox"
        self._page.route(_HOME, lambda route: route.fulfill(
            content_type="text/html; charset=utf-8", headers={"Content-Security-Policy": policy}, body=body,
        ), times=1)
        self._page.goto(_HOME, wait_until="domcontentloaded")
        # 같은 주소를 다시 열어도 새 문서다. 목차를 따라 화면 안에서 이동할 때는 그대로 둔다.
        self.document_number += 1
        self._page.evaluate("""() => document.querySelectorAll('audio,video').forEach(v => {
            v.autoplay = false; v.loop = false; v.pause();
        })""")
        self._url = url
        self._links = {}
        self._playing_until = 0.0
        if url in _PAGES and url != _HOME:
            self._page.evaluate(_DEMO, url.endswith("sky"))

    def _move_to_section(self, fragment: str) -> bool:
        return self._page.evaluate("""id => {
            const target = document.getElementById(id) || document.getElementsByName(id)[0];
            if (target) target.scrollIntoView({behavior:'instant'});
            else if (!id || id.toLowerCase() === 'top') scrollTo({top:0,behavior:'instant'});
            else return false;
            return true;
        }""", unquote(fragment))

    @contextmanager
    def _meter(self):
        if self._remaining() <= 0:
            self._dispose()
            raise PermissionError("Browser time used up.")
        self._mark(True)
        try:
            yield
            if self._remaining() <= 0:
                raise PermissionError("Browser time used up.")
        except (ValueError, TypeError, OverflowError, PermissionError, RuntimeError):
            raise
        except Exception as exc:
            self._dispose()
            raise RuntimeError(f"Browser operation failed ({type(exc).__name__}).") from exc
        finally:
            self._mark(False)
            if self._remaining() <= 0 or not self._url:
                self._dispose()

    def screenshot(self) -> bytes:
        return self._call(self._screenshot)

    def _screenshot(self) -> bytes:
        if not self._page or not self._url:
            raise ValueError("No browser tab is open. Open a page before observing it.")
        with self._meter():
            return self._page.screenshot()

    def run(self, action: str = "read", value: str | int = "", *, url: str | None = None,
            query: str | None = None, should_stop: _StopCheck = None) -> str:
        # 주소와 검색어가 섞이면 전송할 곳을 추측하지 않는다. 기존 value도 같은 경로로 검사한다.
        if url is not None or query is not None:
            if value != "" or (url is not None and action != "open") or (query is not None and action != "search"):
                raise TypeError(BROWSER_ARGS)
            value = url if url is not None else query
        if action in ("open", "search"):
            if not isinstance(value, str) or not value.strip():
                raise TypeError(BROWSER_ARGS)
        elif action in ("click", "scroll", "links", "read"):
            if value != "" or action in ("click", "scroll"):
                try:
                    if type(value) not in (str, int):
                        raise ValueError
                    value = int(value)
                except ValueError:
                    raise ValueError("Set value to an integer link number, text offset or scroll distance.") from None
        elif action not in ("home", "play", "pause", "close") or value != "":
            raise TypeError(BROWSER_ARGS)
        if action == "close":
            # 추론 도중 한도가 끝나 이미 멈춘 경우와 직접 닫은 경우를 구별한다.
            was_open = self.has_tab
            self.close()
            if self._remaining() <= 0:
                return "Browser time used up. Tab closed."
            return "Closed." if was_open else "Already closed."
        return self._call(self._run, action, value, should_stop)

    def _run(self, action: str, value: str | int, should_stop: _StopCheck) -> str:
        if action == "pause" and (self._page is None or self._remaining() <= 0):
            self._dispose()
            return "Browser time used up. Already stopped." if self._remaining() <= 0 else "Stopped."
        with self._meter():
            document = self.document_number
            offset = value if action == "read" and value != "" else 0
            link_start = (value if value != "" else 1) if action == "links" else None
            if not 0 <= offset <= 2**31 - 1 or (link_start is not None and not 1 <= link_start <= 2**31 - 1):
                raise ValueError("Use the returned text offset or link number.")
            if action == "search":
                self._open("https://html.duckduckgo.com/html/?q=" + quote(value), should_stop)
            elif action == "open":
                self._open(value, should_stop)
            elif action == "home" or (action == "read" and not self._url and not offset):
                self._open(_HOME)
            elif not self._url:
                raise ValueError("Open a page first.")
            elif action == "click":
                if value not in self._links:
                    raise ValueError("Choose a link number shown on this page. Use links to see more.")
                url = self._links[value]
                base, separator, fragment = url.partition("#")
                if separator and base == self._url.partition("#")[0]:
                    # 목차에서 같은 문서 안으로 옮길 때는 웹 요청을 반복하지 않는다.
                    if not self._move_to_section(fragment):
                        raise ValueError("Section not found on this page.")
                    self._url = url
                    offset = None
                else:
                    self._open(url, should_stop)
            elif action == "scroll":
                self._page.evaluate("n => scrollBy({top:n,behavior:'instant'})", value)
                offset = None
            elif action in ("play", "pause"):
                # 앱이 다른 생각을 하고 있어도 재생 한도에 도달하면 탭 안에서 멈춘다.
                if not self._page.locator("video").count():
                    raise ValueError("No playable video.")
                seconds = self._page.evaluate("""async ms => {
                    const v = document.querySelector('video');
                    clearTimeout(window.stopAt);
                    if (!ms) { v.pause(); return 0; }
                    v.muted = true;
                    if (ms > 0) window.stopAt = setTimeout(() => v.pause(), ms);
                    const result = await Promise.race([
                        v.play().then(() => true, () => false),
                        new Promise(resolve => setTimeout(() => resolve(false), 3000))
                    ]);
                    if (!result || v.paused) { v.pause(); return null; }
                    return Number.isFinite(v.duration) ? v.duration - v.currentTime : -1;
                }""", 0 if action == "pause" else (self._remaining() * 1000 if self.limit_seconds else -1))
                if seconds is None:
                    self._playing_until = 0.0
                    raise ValueError("Video unavailable. Open a direct video link first.")
                self._playing_until = time.monotonic() + seconds if seconds >= 0 else float("inf")
            # Chromium은 내부 주소만 보므로 새 문서의 원래 링크가 가리킨 위치로 직접 옮긴다.
            # 위치가 사라졌어도 방금 연 문서는 처음부터 읽을 수 있다.
            if self.document_number != document and "#" in self._url:
                if self._move_to_section(self._url.partition("#")[2]):
                    offset = None
            text, links = self._page.evaluate(_VIEW, [self._url, offset, link_start])
            # 본문을 다시 읽거나 스크롤해도 이 문서에서 이미 본 번호는 쓸 수 있다.
            self._links.update((index, _link(self._url, href)) for index, href in links)
            return text
