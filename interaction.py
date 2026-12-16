from contextlib import contextmanager
from pathlib import Path
import sys
import threading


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
        self._messages: list[str] = []
        self._closed = False

    def requested_settings(self) -> dict | None:
        return None

    def report(self, kind: str, value: object) -> None:
        """앱은 대화·진단을 구분해 받는다."""

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _take_message(self) -> str:
        return self._messages.pop(0)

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

    def has_pending_input(self) -> bool:
        """새 사용자 입력을 소비하지 않고 확인한다."""
        with self._condition:
            return bool(self._messages)

    def should_interrupt_idle(self) -> bool:
        """새 입력이 있거나 입력이 종료되면 자율 작업을 시작하지 않는다."""
        with self._condition:
            return bool(self._messages) or self._closed

    def wait(self, timeout: float) -> bool:
        with self._condition:
            return self._condition.wait_for(self.should_interrupt_idle, timeout)
