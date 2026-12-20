from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import sys
import threading
import unicodedata

from tools import clean_record_text, excerpt, has_forbidden_han

RECENT_CONTEXT_PATH = Path("recent_context.json")
RECENT_CONTEXT_MAX_TURNS = 8
RECENT_CONTEXT_FIELD_CHARS = 200


def speaker_name(value: str, *, baby: bool = False) -> str:
    """직접 입력한 말의 출처와 대화방의 Baby 이름에는 같은 표기 규칙을 쓴다."""
    if isinstance(value, str):
        name = unicodedata.normalize("NFC", value.strip())
        if len(name) <= 24 and name.isprintable() and not has_forbidden_han(name) and "(" not in name and ")" not in name:
            return name
    field = "Baby 이름은" if baby else "말한 이는"
    raise ValueError(f"{field} 괄호와 한자 없이 한 줄로 24자 이내로 적어 주세요.")


def spoken_by(speaker: str, text: str) -> str:
    return f"({speaker}) {text}" if speaker else text


@dataclass
class RecentSelection:
    """문답 번호는 시작 화면에서 확인한 대화 목록 안에서만 유효하다."""
    turns: list[dict[str, str]]
    omitted: tuple[int, ...]
    offset: int = 0

    def drop_first(self, count: int) -> None:
        """작업 중 문답이 밀려나도 화면과 실행 기록에서는 시작할 때 고른 번호를 쓴다."""
        if count > 0:
            self.turns = self.turns[count:]
            self.omitted = tuple(i - count for i in self.omitted if i > count)
            self.offset += count


def recent_field(text: str) -> str:
    return excerpt(clean_record_text(text), RECENT_CONTEXT_FIELD_CHARS)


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
                **({"speaker": speaker_name(item["speaker"])} if item.get("speaker") else {}),
                "reply_time": str(item.get("reply_time", ""))[:19],
                "reply_end": str(item.get("reply_end", ""))[:19],
                "dad": recent_field(str(item.get("dad", ""))),
                "baby": recent_field(str(item.get("baby", ""))),
                "notice": recent_field(str(item.get("notice", ""))),
                "thought": recent_field(str(item.get("thought", ""))),
            }
        )
    return cleaned_turns


@contextmanager
def single_runtime(path: Path = Path(".baby.lock")):
    """실행 폴더나 대화 이름을 한 번에 한 실행만 쓴다. 종료 시 OS가 잠금을 푼다."""
    with path.open("a+b") as lock:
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


class Control(Enum):
    """대화 내용으로 실행할 수 없는 앱 조작. 화면 권한 회수는 대기 중인 대화에 앞선다."""
    sleep = "재우기"
    wake = "깨우기"
    screen_on = "화면 관찰 켜기"
    screen_off = "화면 관찰 끄기"
    stop_playroom = "열린 탭과 예약 관찰 종료"
    refresh_model = "설치 모델 확인"


class DeliveryUnknown(OSError):
    """상대가 이미 받은 말일 수도 있어 자동으로 다시 보내지 않는다."""


class InputQueue:
    """입력이 오면 휴식을 끝낸다. 종료 전까지 받은 입력은 먼저 처리한다."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._messages: list[tuple[str | Control, str, str]] = []
        self.input_speaker = ""
        self.input_channel = "app"
        self.input_time = ""
        self._closed = False

    def requested_settings(self) -> dict | None:
        return None

    def screen_off_pending(self) -> bool:
        """이미 꺼낸 말에 화면을 덧붙이기 전에 뒤이어 도착한 권한 회수를 확인한다."""
        with self._condition:
            return any(message is Control.screen_off for message, _, _ in self._messages)

    def chat_presence(self) -> str:
        """메시지와 별개로, 대화창에서 최근 확인한 상태만 돌려준다."""
        return ""

    def chat_options(self) -> dict:
        """지금 말을 보낼 수 있는 상대와 전송 조건. 대화창을 보는지와는 별개다."""
        return {}

    def deliver(self, recipient: str, text: str) -> bool:
        """상대의 수신함에 넣었을 때만 참이다. 앱 안의 발화는 그대로 표시한다."""
        return False

    def requested_model(self) -> dict[str, str] | None:
        """작업 사이에 적용할 시각 모델 상태별 로컬 모델명. 빈 문자열은 원래 선택 기준이다."""
        return None

    def report(self, kind: str, value: object) -> None:
        """앱은 대화·진단을 구분해 받는다."""

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _take_message(self) -> str | Control:
        message, self.input_time, self.input_speaker = self._messages.pop(0)
        return message

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def get_and_clear(self) -> str | Control | None:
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
                # 화면 권한부터 회수하더라도 뒤에 새 말이 있으면 작성 중이던 답을 보내지 않는다.
                return "input" if any(isinstance(m, str) for m, _, _ in self._messages) else "control"
            return "closed" if autonomous and self._closed else ""

    def should_interrupt_idle(self) -> bool:
        return bool(self.interruption(autonomous=True))

    def wait(self, timeout: float) -> bool:
        with self._condition:
            return self._condition.wait_for(self.should_interrupt_idle, timeout)
