"""몸의 피로와 별개로 허용된 자료, 실제 사용량, 다음 관찰을 관리한다."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import HTTPException
import inspect
import math
import time
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import custom_tools
from drawer import ALIASES, SOURCE_LABEL, TOOLS, drawer, tool_id
from experiment import DEFAULTS, GROUPS
from play_browser import BROWSER_ARGS, Browser, BrowserUnavailable
import play_files
import play_python
from tools import excerpt

if TYPE_CHECKING:
    from perception import VisualObserver

_INTERVAL = GROUPS["사고와 피로"]["THOUGHT_INTERVAL"]
_MIN_WATCH_SECONDS = 30
_FILE_PAGE = 100


def _invoke(handler: Callable, inputs: dict, /, *args, **fixed):
    """호출 전에 인자 이름을 확인한다. 앱이 정하는 한도·권한과 모델이 고칠 입력을 구별한다."""
    signature = inspect.signature(handler)
    try:
        signature.bind(*args, **fixed, **inputs)
    except TypeError:
        internal = signature.bind_partial(*args, **fixed).arguments
        allowed = [name for name in signature.parameters if name not in internal]
        required = [name for name in allowed if signature.parameters[name].default is inspect.Parameter.empty]
        missing = [name for name in required if name not in inputs]
        hint = f"Missing: {', '.join(missing)}. " if missing else ""
        raise TypeError(f"{hint}Allowed args: {', '.join(allowed)}.") from None
    return handler(*args, **fixed, **inputs)


def _interval(value: float, minimum: float = _INTERVAL.minimum) -> float:
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError("Expected a positive interval in seconds.")
    return min(_INTERVAL.maximum, max(minimum, value))


def _monitor_access(eye: VisualObserver) -> str:
    access = "on" if eye.enabled else "off"
    if eye.enabled and eye.capture_failed:
        access += " (last capture failed)"
    return f"Monitor access: {access}."


@dataclass
class Playroom:
    BROWSER_SECONDS = DEFAULTS["BROWSER_SECONDS"]
    FILE_BYTES = DEFAULTS["FILE_BYTES"]
    AUTO_PACE = DEFAULTS["AUTO_PACE"]

    browser: Browser = field(default_factory=Browser)
    written: int = 0
    thought_seconds: float = 0
    watch: str = "auto"
    # 열어 둔 탭과 관찰 예약은 그 실행에서만 유효하다.
    target: dict = field(default_factory=dict)
    # 장면을 읽는 사이 대화가 끼어들면 아직 판단에 쓰지 못한 요약을 함께 전달한다.
    last_sample: tuple[str, bytes | None] = field(default=("", None), repr=False)
    last_forwarded: str = ""
    interrupted_view: str = ""  # 캡처 도중 온 말에 한 번 넘긴다. 같은 장면인지와는 별개다.
    watch_failure: str = ""  # 예약이 끊긴 뒤 첫 정상 판단까지 알린다.
    repeat: float = 0  # 대상이 있고 간격이 0이면 별도 예약 시각 없이 대화·자율 사고 때 확인한다.
    next_check: float = 0
    default_thought_seconds: float = _INTERVAL.default
    drawer_reversed: bool = bool(DEFAULTS["DRAWER_REVERSED"])
    python_io: list[dict] = field(default_factory=list, init=False, repr=False)

    @classmethod
    def load(cls, data: dict) -> Playroom:
        if not isinstance(data, dict):
            raise ValueError("Invalid playroom state.")
        used = data.get("browser_seconds", 0)
        written = data.get("written_bytes", 0)
        thought = data.get("thought_seconds", 0)
        if not (type(used) in (float, int) and 0 <= used < math.inf and type(written) is int and written >= 0):
            raise ValueError("Invalid playroom usage.")
        # 재시작으로 파일이나 탭 관찰이 바탕화면 관찰로 바뀌지 않게 한다.
        return cls(Browser(used), written, _interval(thought) if thought else 0,
                   "auto" if data.get("watch", "auto") == "auto" else "off")

    def usage_snapshot(self, name: str, args: object) -> tuple[str, int | float | None]:
        """실행 전후에 같은 계량기를 읽는다. 탭을 캡처해도 브라우저 시간을 쓴다."""
        unit = TOOLS[name].unit if name in TOOLS else "calls"
        if name == "observe" and isinstance(args, dict) and args.get("target") == "browser":
            unit = "seconds"
        if unit == "seconds":
            return unit, self.browser.used_seconds
        if unit == "bytes":
            return unit, self.written
        return unit, None

    def snapshot(self) -> dict:
        return dict(browser_seconds=self.browser.used_seconds, written_bytes=self.written,
                    thought_seconds=self.thought_seconds, watch=self.watch,
                    repeat_seconds=self.repeat or ("auto" if self.target else 0),
                    tab_open=self.browser.has_tab, public_web=self.browser.public_web)

    def sync_browser(self) -> None:
        # 재생만으로도 한도가 끝날 수 있다. 파일·모니터 예약은 그대로 둔다.
        expired = self.browser.seconds_to_limit <= 0
        if expired:
            self.browser.close()
        if self.watch == "browser" and not self.browser.has_tab:
            self.stop_watch()
            if expired:
                self.watch_failure = "Browser time used up. The tab closed and scheduled observation stopped."

    def _browser_budget(self) -> str:
        if not self.BROWSER_SECONDS:
            return " No time limit."
        return f" {max(0, self.BROWSER_SECONDS - self.browser.used_seconds):.1f}s remaining."

    def activity_status(self, eye: VisualObserver | None = None) -> str:
        """이전 활동이 문맥에서 밀려나도 직접 시작해 둔 동작은 다음 판단에서 알 수 있게 한다."""
        self.sync_browser()
        parts = []
        if self.browser.has_tab:
            state = "playing" if self.browser.playing else "open"
            parts.append(f"Browser tab: {state}." + self._browser_budget())
        if self.target:
            parts.append(f"Watching {self._watch_details(eye)}.")
        elif self.watch == "off" and not self.watch_failure and eye is not None and eye.enabled:
            # 권한을 다시 받아도 이전에 끝난 예약 대신 모니터를 자동으로 읽지 않는다.
            parts.append("Monitor allowed. Automatic observation off.")
        if self.watch_failure:
            parts.append(self.watch_failure)
        if self.thought_seconds:
            parts.append(f"Chosen thought interval: {self.thought_seconds:g}s.")
        return " ".join(parts)

    def stop_watch(self) -> None:
        if self.target:
            self.watch = "off"
        self.target = {}
        self.last_sample = ("", None)
        self.last_forwarded = self.interrupted_view = self.watch_failure = ""
        self.repeat = self.next_check = 0

    def set_ocr_only(self, eye: VisualObserver, selected: bool) -> bool:
        """관찰 방식을 바꾸고 기존 예약을 중단했다면 알린다."""
        eye.set_ocr_only(selected)
        # 자동 선택은 OCR로 이어 갈 수 있다. 명시적으로 시각 모델을 고른 예약만 끝낸다.
        if selected and self.target.get("method") == "vlm":
            target = self.watch
            self.stop_watch()
            self.watch_failure = f"Scheduled {target} observation stopped when switched to OCR only."
            return True
        return False

    def close(self) -> None:
        self.stop_watch()
        self.browser.close()

    def configure(self, settings: dict) -> None:
        self.default_thought_seconds = settings.get("THOUGHT_INTERVAL", _INTERVAL.default)
        self.drawer_reversed = bool(settings.get("DRAWER_REVERSED", DEFAULTS["DRAWER_REVERSED"]))
        if self.browser.limit_seconds != self.BROWSER_SECONDS:
            if self.watch == "browser":
                self.stop_watch()
            self.browser.close()
            self.browser.limit_seconds = self.BROWSER_SECONDS
        if not self.AUTO_PACE:
            self.stop_watch()
            self.thought_seconds = 0

    def _watch_interval(self, seconds) -> float:
        if not self.AUTO_PACE:
            raise PermissionError("Self-selected intervals are disabled.")
        return 0 if seconds == "auto" else _interval(seconds, _MIN_WATCH_SECONDS)

    def pace(self, thought_seconds=None, watch=None, repeat_seconds=None, *, eye: VisualObserver | None = None) -> str:
        self.sync_browser()
        if not self.AUTO_PACE and thought_seconds is not None:
            raise PermissionError("Self-selected intervals are disabled.")
        if watch not in (None, "off", "auto"):
            raise ValueError("watch must be off or auto.")
        if repeat_seconds is not None:
            if watch is not None or not self.target:
                raise ValueError("To retime the current view, first schedule it with observe and omit watch.")
            interval = self._watch_interval(repeat_seconds)
        if thought_seconds is not None:
            reset = type(thought_seconds) in (int, float) and thought_seconds == 0
            self.thought_seconds = 0 if reset else _interval(thought_seconds)
        if watch:
            self.stop_watch()
            self.watch = watch
        elif repeat_seconds is not None:
            # 간격만 바꿀 때 같은 장면을 다시 읽거나 시각 모델을 다시 부르지 않는다.
            self._schedule(interval)
        # 기본 관찰로 돌아가도 모니터 권한은 바뀌지 않는다.
        access = "\n" + _monitor_access(eye) if self.watch == "auto" and eye is not None else ""
        return (f"Thought interval: {self.thought_seconds or self.default_thought_seconds:g}s "
                f"(default {self.default_thought_seconds:g}s). Watch: {self._watch_details(eye)}.{access}")

    def _watch_details(self, eye: VisualObserver | None) -> str:
        if not self.target:
            return self.watch
        method = self.target["method"]
        focus = self.target["focus"]
        if method != "ocr" and eye is not None and (eye.ocr_only or not eye.available):
            method += " (OCR only)" if eye.ocr_only else " (OCR fallback)"
            focus = ""
        view = f"{self.watch} ({self._timing()}), method: {method}"
        for key in ("name", "region"):
            if value := self.target.get(key):
                view += f", {key}: {value}"
        if focus:
            view += f", focus: {focus}"
        return view

    def _schedule(self, interval: float) -> None:
        self.repeat = interval
        self.next_check = time.monotonic() + interval if interval else 0

    def _timing(self) -> str:
        return f"every {self.repeat:g}s" if self.repeat else "at conversation or spontaneous thought"

    def _view(self, eye: VisualObserver, target: str, name: str, method: str, focus: str,
              region, *, track: bool) -> tuple[str, bytes | None]:
        if target != "file" and name:
            raise TypeError("Only a file target accepts name.")
        if target == "screen":
            image = None
        elif target in ("browser", "file"):
            # 모니터와 달리 탭·파일은 observe에 넘기기 전에 원본을 읽어야 한다.
            eye.check_observation(method=method, focus=focus, region=region)
            image = self.browser.screenshot() if target == "browser" else play_files.image(name)
        else:
            raise TypeError("Use screen, browser or file as the observation target.")
        digests: list[bytes] = []
        view = eye.observe(image, method=method, focus=focus, region=region,
                           on_frame=digests.append if track else None)
        label = f"file {name}" if target == "file" else target
        return f"{label} {view}", digests[0] if digests else None

    def observe(self, eye: VisualObserver, target: str, *, name: str = "", method: str = "auto",
                focus: str = "", region=None, repeat_seconds=None) -> str:
        interval = self._watch_interval(repeat_seconds) if repeat_seconds is not None else None
        request = dict(target=target, name=name, method=method, focus=focus, region=region)
        try:
            summary, frame = self._view(eye, **request, track=interval is not None)
        finally:
            self.sync_browser()
        if interval is not None:
            # 장면을 읽는 사이 재생 한도가 끝나도 캡처 결과는 유효하다. 기존의 다른 예약은 보존한다.
            if target == "browser" and not self.browser.has_tab:
                return f"(browser time used up, not scheduled) {summary}"
            self.interrupted_view = self.watch_failure = ""
            self.watch = target
            # OCR에는 질문을 보내지 않는다. 자동 선택은 이후 시각 모델을 켤 수 있다.
            if focus:
                request["focus"] = "" if method == "ocr" else focus.strip()[:eye.MAX_FOCUS_CHARS]
            self.target = request
            # 첫 관찰도 이미 도구 결과로 전달한다. 다른 화면의 요약과 비교하지 않는다.
            self.last_sample = (summary, frame)
            self.last_forwarded = summary
            self._schedule(interval)
            return f"({self._timing()}) {summary}"
        return summary

    def due(self) -> bool:
        return bool(self.repeat and time.monotonic() >= self.next_check)

    def sample(self, eye: VisualObserver) -> tuple[str, bytes | None]:
        try:
            self.last_sample = self._view(eye, **self.target, track=True)
        except Exception as error:
            target = self.watch
            self.stop_watch()
            self.watch_failure = f"Scheduled {target} observation stopped. No new view: {str(error)[:180]}"
            raise
        self._schedule(self.repeat)
        return self.last_sample

    def conditions(self, eye: VisualObserver, name: str = "") -> str:
        """개별 설명서와 전체 안내에서 같은 실행 조건을 보여 준다."""
        conditions = []
        if name in ("", "observe", "pace"):
            conditions.append(_monitor_access(eye))
        if not name or name == "observe":
            if eye.ocr_only:
                methods = "OCR only."
            elif not eye.available:
                methods = "Vision model failed to load. Using OCR."
            else:
                methods = "OCR or vision model."
            conditions.append(methods)
        if not name or name in ("observe", "pace"):
            conditions.append(f"Intervals: watch {_MIN_WATCH_SECONDS}–{_INTERVAL.maximum}s, "
                              f"thought {_INTERVAL.minimum}–{_INTERVAL.maximum}s." if self.AUTO_PACE
                              else "Self-selected intervals are disabled.")
        if name in ("", "browser", "python"):
            web = "Public HTTPS enabled." if self.browser.public_web else "Public HTTPS disabled."
            if name or not self.browser.has_tab:
                web += self._browser_budget()
            if name != "browser" and self.browser.public_web:
                web += f" web_read: 1 call/run, first {play_files.MAX_TEXT_BYTES // 1024} KiB."
            conditions.append(web)
        if name in ("", "python"):
            conditions.append(f"Python: ≤{play_python.MAX_SUSPENSIONS} host calls. list_files: ≤{_FILE_PAGE} names.")
        if name in ("", "write_file", "edit_tool", "python"):
            remaining = (f"{max(0, self.FILE_BYTES - self.written)} bytes remaining" if self.FILE_BYTES
                         else "no total byte limit")
            conditions.append(f"File and code writes: {remaining}.")
        return "\n".join(conditions)

    def changed_conditions(self, eye: VisualObserver, steps: list[dict]) -> str:
        """판단에 남은 설명서·관찰 설정과 달라진 조건만 알린다."""
        changes = {}
        for step in steps:
            tool = step.get("tool_result", {})
            if tool.get("status") not in ("success", "completed"):
                continue
            args, text = tool.get("args"), tool.get("result")
            if not isinstance(args, dict) or not isinstance(text, str):
                continue
            if tool.get("name") == "pace" and "\nMonitor access:" in text:
                access = _monitor_access(eye)
                if access not in text.splitlines():
                    changes[access] = None
            if tool.get("name") != "drawer" or tool.get("same_as_step"):
                continue
            name = args.get("id")
            if not isinstance(name, str) or not name:
                continue
            name = ALIASES.get(name, name)
            # 성공한 개별 설명서 중 내장 도구가 아닌 것은 자작 Python 도구다.
            current = self.conditions(eye, name if name in TOOLS else "python")
            shown = text.partition(SOURCE_LABEL)[0].splitlines()
            for line in current.splitlines():
                if line not in shown:
                    changes[line] = None
        return "\n".join(changes)

    def _write_file(self, name: str, text: str) -> str:
        size = len(text.encode("utf-8")) if isinstance(text, str) else 0
        if self.FILE_BYTES and self.written + size > self.FILE_BYTES:
            raise PermissionError("File write budget exceeded.")
        result = play_files.run("write", name, text)
        self.written += size
        return result

    @contextmanager
    def _web_access(self):
        before = self.browser.request_attempts
        document = self.browser.document_number
        try:
            yield
        except PermissionError as error:
            # 다음 주소나 추가 동작이 거절돼도 이미 요청한 작업 전체를 미실행으로 표시하지 않는다.
            if self.browser.request_attempts != before:
                raise RuntimeError(f"Blocked after an HTTP request attempt. {error}") from error
            raise
        except RuntimeError as error:
            # 같은 연결 오류라도 전송 전인지 응답을 기다리던 중인지에 따라 다시 보낼 때의 위험이 다르다.
            if isinstance(error, BrowserUnavailable) or not isinstance(error.__cause__, (HTTPException, OSError, LookupError)):
                raise
            attempts = self.browser.request_attempts - before
            raise RuntimeError(f"HTTP request attempts: {attempts}. {error}") from error
        finally:
            self.sync_browser()
            if self.watch == "browser" and self.browser.document_number != document:
                self.stop_watch()

    def _python(self, should_stop: Callable[[], bool] | None, /, *, id: str | None = None, code: str | None = None,
                data: str | None = None, file: str | None = None) -> str:
        if (id is None) == (code is None) or (file is not None and data is not None):
            raise ValueError("Use either code or id, with optional data or file.")
        if id is not None:
            code = custom_tools.load_custom().get(id)
            if code is None:
                raise ValueError("No saved Python tool with that id.")

        if not isinstance(code, str):
            raise ValueError("Use text for Python code.")
        stopped = False

        def interrupted() -> bool:
            nonlocal stopped
            stopped = stopped or bool(should_stop and should_stop())
            return stopped

        # 함수명은 호스트에서 고정한다. 코드가 다른 도구를 이름으로 실행하거나 권한을 바꿀 수 없다.
        def access(action, *, name="", text="", offset=0, url=""):
            event = {"name": action, "status": "error"}
            self.python_io.append(event)
            try:
                if interrupted():
                    raise PermissionError("Task interrupted.")
                if action == "list_files":
                    if type(offset) is not int or offset < 0:
                        raise ValueError("Use a nonnegative integer offset.")
                    value = play_files.names()[offset:offset + _FILE_PAGE]
                    event["count"] = len(value)
                elif action == "web_read":
                    if not self.browser.public_web:
                        raise PermissionError("Public web is disabled.")
                    if any(e["name"] == "web_read" for e in self.python_io[:-1]):
                        raise PermissionError("Only one web_read per Python run.")
                    if isinstance(url, str) and len(url) <= 4096:
                        event["host"] = urlsplit(url).hostname
                    before = self.browser.used_seconds
                    try:
                        with self._web_access():
                            value = self.browser.web_read(url, should_stop=interrupted)
                    finally:
                        total = self.browser.used_seconds
                        event.update(browser_seconds=round(total - before, 4), browser_total=round(total, 4))
                else:
                    if play_files.allowed(name, play_files.TEXT_TYPES):
                        event["file"] = name
                    if action == "read_file":
                        value = play_files.read_text(name)
                    else:
                        before = self.written
                        value = self._write_file(name, text)
                        event.update(bytes=self.written - before, written_total=self.written)
            except (PermissionError, FileExistsError):
                event["status"] = "blocked"
                raise
            except ValueError:
                # 코드가 예외를 처리해도 고칠 단서는 남긴다. 거절한 경로나 본문은 복사하지 않는다.
                if action in ("read_file", "write_file") and "file" not in event:
                    image = action == "read_file" and play_files.allowed(name, play_files.IMAGE_TYPES)
                    event["reason"] = "image" if image else "text_name"
                raise
            event["status"] = "success"
            return value

        if file is not None:
            data = access("read_file", name=file)
        label = f"{id or 'Python'} ({custom_tools.version(code)})"
        functions = {
            "list_files": lambda offset=0: access("list_files", offset=offset),
            "read_file": lambda name: access("read_file", name=name),
            "write_file": lambda name, text: access("write_file", name=name, text=text),
            "web_read": lambda url: access("web_read", url=url),
        }

        def saved() -> str:
            # 코드가 출력을 꾸미거나 저장 뒤 오류를 내도 실제로 생긴 파일은 구별할 수 있게 한다.
            files = [f'{e["file"]} ({e["bytes"]} bytes)' for e in self.python_io if "bytes" in e]
            return f"Saved {len(files)}: {', '.join(files)}\n" if files else ""

        try:
            output = play_python.run(code, "" if data is None else data, functions=functions)
            # 프로그램이 예외를 직접 잡아도 중단 사실과 먼저 저장한 파일을 함께 알려 준다.
            if stopped:
                raise RuntimeError("Task interrupted.")
        except (PermissionError, RuntimeError) as error:
            if receipt := saved():
                raise RuntimeError(play_python.result(f"{label} failed. {receipt}", error=str(error))) from error
            if stopped and len(self.python_io) == 1 and self.python_io[0]["status"] == "blocked":
                raise PermissionError("Task interrupted before access.") from error
            raise
        # 코드가 예외를 처리해 끝까지 실행됐어도 파일·웹 작업이 모두 성공한 것은 아니다.
        # 실제 결과를 출력 앞에 두되, 같은 실패를 반복해도 다음 판단을 채우지 않게 한다.
        failed = Counter()
        for event in self.python_io:
            if event["status"] == "success":
                continue
            detail = f' ({event["file"]})' if "file" in event else ""
            if "reason" in event:
                detail = " · " + (play_files.IMAGE_HINT if event["reason"] == "image" else play_files.TEXT_NAME_HINT)
            failed[f'{event["name"]} {event["status"]}{detail}'] += 1
        notice = ""
        if failed:
            details = ", ".join(f"{item} ×{n}" if n > 1 else item for item, n in failed.items())
            notice = f"Host failures caught by code: {excerpt(details, 160)}\n"
        receipt = saved()
        if not (receipt or output.strip()):
            raise RuntimeError(notice + "No output. Use print(...) to return the result.")
        return play_python.result(f"{label} {notice}{receipt}" + (f"stdout:\n{output}" if output.strip() else ""))

    def execute(self, tool: str, args: dict, eye: VisualObserver, *,
                should_stop: Callable[[], bool] | None = None) -> str:
        self.python_io = []
        if not isinstance(args, dict):
            raise ValueError("Use a JSON object for args.")
        if tool in ("drawer", "python", "edit_tool") and args.get("id") is not None:
            args = {**args, "id": tool_id(args["id"])}
        if tool == "drawer":
            if args.keys() - {"action", "id", "query", "offset"}:
                raise ValueError('Drawer args: action "list" with optional query, or "detail" with id. Optional offset.')
            warning = ""
            try:
                saved, order = custom_tools.load_drawer()
            except (OSError, ValueError):
                # 자작 도구가 손상돼도 내장 도구와 사용법은 계속 확인할 수 있게 한다.
                saved, order = {}, []
                if not args.get("id"):
                    warning = "Saved tools unavailable.\n"
                elif args["id"] not in TOOLS and args["id"] not in ALIASES:
                    raise ValueError("Saved tools unavailable. Open drawer with empty args to list built-ins.") from None
            name = args.get("id")
            conditions = ""
            if isinstance(name, str) and name:
                conditions = self.conditions(eye, "python" if name in saved else name)
            return warning + drawer(reverse=self.drawer_reversed, custom=saved, order=order,
                                    conditions=conditions, **args)
        if tool == "python":
            return _invoke(self._python, args, should_stop)
        if tool == "edit_tool":
            remaining = self.FILE_BYTES - self.written if self.FILE_BYTES else None
            result, size = _invoke(custom_tools.edit, args, remaining=remaining, reverse=self.drawer_reversed)
            self.written += size
            return result
        if tool == "files":
            if args.get("action") not in ("list", "read"):
                raise ValueError("Use list or read. To save, use write_file.")
            return _invoke(play_files.run, args)
        if tool == "write_file":
            return _invoke(self._write_file, args)
        if tool == "browser":
            fields = args.keys() - {"action"}
            if len(fields) > 1 or fields - {"url", "query", "value"} or None in args.values():
                raise TypeError(BROWSER_ARGS)
            with self._web_access():
                return self.browser.run(**args, should_stop=should_stop)
        if tool == "observe":
            return _invoke(self.observe, args, eye)
        if tool == "pace":
            return _invoke(self.pace, args, eye=eye)
        raise ValueError("Unknown tool.")
