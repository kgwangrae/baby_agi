from contextlib import contextmanager
import json
from pathlib import Path
import sys
import threading
from typing import NamedTuple

from tools import excerpt, remove_forbidden_han

RECENT_CONTEXT_PATH = Path("recent_context.json")
RECENT_CONTEXT_MAX_TURNS = 8
RECENT_CONTEXT_FIELD_CHARS = 200


class RecentSelection(NamedTuple):
    """문답 번호는 시작 화면에서 확인한 대화 목록 안에서만 유효하다."""
    turns: list[dict[str, str]]
    omitted: tuple[int, ...]


def load_recent_context(file_path: Path = RECENT_CONTEXT_PATH) -> list[dict[str, str]]:
    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Cannot read state file {file_path}: {error}") from error

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {file_path}.")

    cleaned_turns: list[dict[str, str]] = []
    for item in data[-RECENT_CONTEXT_MAX_TURNS:]:
        if not isinstance(item, dict):
            continue
        cleaned_turns.append(
            {
                "time": str(item.get("time", ""))[:40],
                "reply_time": str(item.get("reply_time", ""))[:19],
                "reply_end": str(item.get("reply_end", ""))[:19],
                "dad": excerpt(remove_forbidden_han(str(item.get("dad", ""))), RECENT_CONTEXT_FIELD_CHARS),
                "baby": excerpt(remove_forbidden_han(str(item.get("baby", ""))), RECENT_CONTEXT_FIELD_CHARS),
                "notice": excerpt(remove_forbidden_han(str(item.get("notice", ""))), RECENT_CONTEXT_FIELD_CHARS),
                "thought": excerpt(remove_forbidden_han(str(item.get("thought", ""))), RECENT_CONTEXT_FIELD_CHARS),
            }
        )
    return cleaned_turns


@contextmanager
def single_runtime():
    """같은 폴더의 두 실행이 기억·상태 파일을 덮어쓰지 않게 한다. 종료 시 OS가 잠금을 푼다."""
    with Path(".baby.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("실행 폴더를 잠글 수 없습니다. 이미 실행 중인 Baby가 있는지 확인해 주세요.") from error
        yield


class InputQueue:
    """입력이 오면 휴식을 끝낸다. 종료 전까지 받은 입력은 먼저 처리한다."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._messages: list[tuple[str, str]] = []
        self.input_time = ""
        self._closed = False

    def requested_settings(self) -> dict | None:
        return None

    def chat_presence(self) -> str:
        """메시지와 별개로, 대화창에서 최근 확인한 상태만 돌려준다."""
        return ""

    def requested_model(self) -> dict[str, str] | None:
        """작업 사이에 적용할 화면 관찰 상태별 로컬 모델명. 빈 문자열은 원래 선택 기준이다."""
        return None

    def report(self, kind: str, value: object) -> None:
        """앱은 대화·진단을 구분해 받는다."""

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _take_message(self) -> str:
        message, self.input_time = self._messages.pop(0)
        return message

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def get_and_clear(self) -> str | None:
        """대기 중인 입력을 가져온다. 입력이 없으면 빈 문자열, 입력이 끝났으면 None을 반환한다."""
        with self._condition:
            if self._messages:
                return self._take_message()
            if self._closed:
                return None
            return ""

    def cancellation_requested(self) -> bool:
        """새 메시지와 구분해 현재 작업만 중단하는 명시적 요청이다."""
        return False

    def interruption(self, *, autonomous: bool) -> str:
        """대기열을 소비하지 않고, 같은 시점에 확인한 중단 사유 하나를 돌려준다."""
        with self._condition:
            if self.cancellation_requested():
                return "cancel"
            if self._messages:
                # 화면 명령은 다음 판단에 들어가는 대화가 아니다.
                return "command" if self._messages[0][0].startswith("/") else "input"
            return "closed" if autonomous and self._closed else ""

    def should_interrupt_idle(self) -> bool:
        return bool(self.interruption(autonomous=True))

    def wait(self, timeout: float) -> bool:
        with self._condition:
            return self._condition.wait_for(self.should_interrupt_idle, timeout)
