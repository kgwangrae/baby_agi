"""같은 기기의 신뢰하는 실행끼리 쓰는 우편함. 이름은 주소이며 인증 수단이 아니다."""

from contextlib import ExitStack, closing, contextmanager
import hashlib
from pathlib import Path
import sqlite3
import threading
import unicodedata

from interaction import single_runtime, speaker_name


class ChatRoom:
    """실행이 끝나도 등록한 이름과 아직 꺼내지 않은 말은 공동 파일에 남는다."""

    @classmethod
    def join(cls, room: str, name: str) -> "ChatRoom | None":
        """방과 내 이름을 둘 다 비우면 기존처럼 이 앱 안에서만 대화한다."""
        if not isinstance(room, str):
            raise ValueError("방 이름을 확인하세요.")
        room = unicodedata.normalize("NFC", room.strip())
        name = speaker_name(name, baby=True)
        if not room and not name:
            return None
        if not room or not name:
            raise ValueError("방 이름과 Baby 이름을 함께 지정하세요.")
        if len(room) > 64 or not room.isprintable():
            raise ValueError("방 이름은 한 줄로 64자 이내로 적어 주세요.")
        directory = Path.home() / ".baby-agi" / "rooms"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = hashlib.sha256(room.encode()).hexdigest()
        return cls(directory / f"{key}.sqlite3", name)

    def __init__(self, path: str | Path, name: str):
        self.name = speaker_name(name, baby=True)
        if not self.name:
            raise ValueError("대화에 쓸 내 이름을 지정하세요.")
        if self.name.casefold() == "here":
            raise ValueError("here는 이 앱을 가리키는 말입니다. 다른 이름을 사용하세요.")
        path = Path(path).expanduser().resolve()
        # 이름에 경로 구분자가 들어 있어도 파일 이름에 그대로 쓰지 않는다.
        key = hashlib.sha256(f"{path.name}\0{self.name}".encode()).hexdigest()[:24]
        self._lock = threading.Lock()
        with ExitStack() as stack:
            try:
                stack.enter_context(single_runtime(path.with_name(f".baby-peer-{key}.lock")))
            except RuntimeError as error:
                raise RuntimeError(f"이 대화에서 '{self.name}' 이름을 다른 실행이 사용 중입니다.") from error
            try:
                db = sqlite3.connect(path, timeout=1, check_same_thread=False)
            except sqlite3.Error as error:
                raise OSError("공동 대화 파일을 열 수 없습니다.") from error
            self._db = stack.enter_context(closing(db))
            with self._transaction() as db:
                db.execute("CREATE TABLE IF NOT EXISTS baby_peers (name TEXT PRIMARY KEY)")
                db.execute("CREATE TABLE IF NOT EXISTS baby_inbox (id INTEGER PRIMARY KEY, "
                           "recipient TEXT NOT NULL, sender TEXT NOT NULL, body TEXT NOT NULL)")
                db.execute("CREATE INDEX IF NOT EXISTS baby_recipient ON baby_inbox(recipient, id)")
                db.execute("INSERT OR IGNORE INTO baby_peers VALUES (?)", (self.name,))
            self._resources = stack.pop_all()

    @contextmanager
    def _transaction(self):
        # 수신을 기다리는 스레드와 말을 보내는 스레드가 같은 트랜잭션을 공유하지 않게 한다.
        try:
            with self._lock, self._db:
                yield self._db
        except sqlite3.Error as error:
            raise OSError("공동 대화 파일을 읽거나 쓸 수 없습니다.") from error

    def peers(self) -> list[str]:
        """내가 말을 보낼 수 있는 이름들이다. 상대가 지금 듣고 있다는 뜻은 아니다."""
        with self._transaction() as db:
            rows = db.execute("SELECT name FROM baby_peers WHERE name != ? ORDER BY name", (self.name,))
            return [row[0] for row in rows]

    def send(self, to: str, text: str) -> None:
        """한 상대의 우편함에 원문만 넣는다. 없는 이름으로 보낸 말을 다른 곳에 돌리지 않는다."""
        to = speaker_name(to)
        if not to or to == self.name:
            raise ValueError("말을 건넬 다른 상대를 지정하세요.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("보낼 내용을 입력하세요.")
        with self._transaction() as db:
            sent = db.execute("INSERT INTO baby_inbox(recipient, sender, body) "
                              "SELECT name, ?, ? FROM baby_peers WHERE name = ?", (self.name, text, to))
            if not sent.rowcount:
                raise ValueError(f"'{to}' 이름으로 등록한 상대가 없습니다.")

    def receive(self) -> tuple[str, str] | None:
        """내게 온 가장 오래된 말 한 건만 꺼낸다. 선택과 삭제를 한 문장으로 처리한다."""
        with self._transaction() as db:
            return db.execute("DELETE FROM baby_inbox WHERE id = "
                              "(SELECT id FROM baby_inbox WHERE recipient = ? ORDER BY id LIMIT 1) "
                              "RETURNING sender, body", (self.name,)).fetchone()

    def close(self) -> None:
        with self._lock:
            self._resources.close()
