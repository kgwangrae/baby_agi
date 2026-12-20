"""한 번의 초대로 두 실행만 연결한다. 앱의 HTTP 서버와 기억·도구에는 접근 경로가 없다."""

from collections.abc import Callable
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv4Network
import json
import re
import secrets
import socket
import ssl
import threading
import time

from interaction import DeliveryUnknown, speaker_name

_NETWORKS = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")))
_INVITE_SECONDS = 180
_MAX_FRAME = 65536


def _ip(value: str) -> str:
    try:
        address = IPv4Address(value if isinstance(value, str) else "")
        if str(address) == "127.0.0.1" or any(address in network for network in _NETWORKS):
            return str(address)
    except ValueError:
        pass
    raise ValueError("같은 네트워크의 사설 IPv4 또는 Tailscale IPv4를 입력하세요.")


def _name(value: str) -> str:
    name = speaker_name(value, baby=True)
    if not name or name.casefold() == "here":
        raise ValueError("기기 간 대화에 쓸 Baby 이름을 정하세요. here는 이 앱을 가리킵니다.")
    return name


def _tls(key: bytes, server: bool) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    # TLS에 노출되는 식별자에는 이름이나 키를 넣지 않는다. 매번 새 초대로만 연결한다.
    if server:
        ctx.num_tickets = 0
        ctx.set_psk_server_callback(lambda identity: key if identity == "baby-chat-1" else b"")
    else:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.set_psk_client_callback(lambda hint: ("baby-chat-1", key))
    return ctx


def _frame(**data) -> bytes:
    line = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
    if len(line) > _MAX_FRAME:
        raise ValueError("한 번에 보낼 말이 너무 길어요.")
    return line


def _read_frame(conn: ssl.SSLSocket, buffer: bytearray) -> dict | None:
    """한 줄을 다 읽기 전에도 송신·중단을 확인할 기회를 돌려준다."""
    if b"\n" not in buffer:
        try:
            chunk = conn.recv(8192)
        except TimeoutError:
            return None
        if not chunk:
            raise ConnectionError
        buffer.extend(chunk)
    end = buffer.find(b"\n")
    if end < 0 and len(buffer) < _MAX_FRAME:
        return None
    if end < 0 or end >= _MAX_FRAME:
        raise ValueError
    row = json.loads(buffer[:end].decode("utf-8"))
    del buffer[:end + 1]
    if not isinstance(row, dict) or len(row) != 1:
        raise ValueError
    return row


@dataclass
class _Link:
    name: str
    ip: str
    id: str = field(default_factory=lambda: secrets.token_hex(12))
    approved: bool = False
    active: bool = False
    outgoing: bytes = b""
    receipt: threading.Event = field(default_factory=threading.Event)
    received: bool | None = None

    def cancel_send(self):
        # 아직 소켓에 넘기지 않은 말은 확실히 취소할 수 있다.
        if self.outgoing:
            self.outgoing = b""
            self.received = False
            self.receipt.set()


class LanRoom:
    """초대할 때만 지정한 주소를 연다. 연결마다 한 스레드가 TLS 송수신을 모두 담당한다."""

    def __init__(self, name: str, enqueue: Callable[[str, str, str], bool]):
        self.name = _name(name)
        if not getattr(ssl, "HAS_PSK", False) or not ssl.HAS_TLSv1_3:
            raise ValueError("기기 간 연결에는 TLS 1.3 공유 키를 지원하는 Python이 필요해요. baby_agi 환경을 확인하세요.")
        self._lock = threading.Lock()
        self._links: dict[str, _Link] = {}
        self._enqueue = enqueue
        self._closed = self._paused = False
        self._invite = self._address = self._connecting = self._notice = ""

    def snapshot(self) -> dict:
        # 초대 키와 송수신 중인 내용은 상태 조회·활동 기록에 넣지 않는다.
        with self._lock:
            return dict(invite=self._invite, address=self._address, connecting=bool(self._connecting),
                        notice=self._notice, links=[
                            dict(id=p.id, name=p.name, ip=p.ip, approved=p.approved, active=p.active)
                            for p in self._links.values()
                        ])

    def _check_start(self):
        if self._closed or self._paused:
            raise ValueError("연결을 재개한 뒤 시도하세요.")
        if self._invite or self._connecting:
            raise ValueError("진행 중인 초대나 연결 요청을 먼저 마쳐 주세요.")
        if len(self._links) >= 16:
            raise ValueError("한 번에 16명까지 연결할 수 있어요.")

    def invite(self, ip: str) -> dict:
        ip = _ip(ip)
        with self._lock:
            self._check_start()
            try:
                listener = socket.create_server((ip, 0), backlog=2)
            except OSError:
                raise ValueError("이 기기에서 사용할 수 없는 주소예요. 내 IPv4와 방화벽 설정을 확인하세요.") from None
            self._address = f"{ip}:{listener.getsockname()[1]}"
            self._invite, self._notice = secrets.token_hex(12), ""
            key = secrets.token_bytes(32)
            threading.Thread(target=self._accept, args=(listener, self._invite, key), daemon=True).start()
            return dict(id=self._invite, code=f"{self._address}/{key.hex()}")

    def connect(self, code: str):
        match = re.fullmatch(r"([0-9.]{7,15}):([0-9]{1,5})/([0-9a-f]{64})", code.strip() if isinstance(code, str) else "")
        if not match or not 1024 <= int(match[2]) <= 65535:
            raise ValueError("상대가 보낸 초대 코드를 처음부터 끝까지 붙여 넣으세요.")
        address = (_ip(match[1]), int(match[2]))
        with self._lock:
            self._check_start()
            self._connecting, self._notice = secrets.token_hex(12), ""
            threading.Thread(target=self._dial, args=(address, self._connecting, bytes.fromhex(match[3])),
                             daemon=True).start()

    def _accept(self, listener, invitation, key):
        end = time.monotonic() + _INVITE_SECONDS
        with listener:
            listener.settimeout(0.25)
            while time.monotonic() < end:
                with self._lock:
                    if self._invite != invitation:
                        return
                try:
                    sock, (ip, _) = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    with sock:
                        _ip(ip)
                        sock.settimeout(3)
                        conn = _tls(key, True).wrap_socket(sock, server_side=True)
                except (OSError, ValueError):
                    # 키를 확인하지 못한 요청은 초대를 소진하지 않는다.
                    continue
                with self._lock:
                    if self._invite != invitation or time.monotonic() >= end:
                        conn.close()
                        break
                    self._invite = self._address = ""
                    self._connecting = invitation
                listener.close()
                self._serve(conn, ip, invitation)
                return
        with self._lock:
            if self._invite == invitation:
                self._invite = self._address = ""
                self._notice = "초대 시간이 지났어요. 새로 초대해 주세요."

    def _dial(self, address, request, key):
        try:
            with socket.create_connection(address, timeout=4) as sock:
                conn = _tls(key, False).wrap_socket(sock, server_side=False)
                # 공유 키로 합의하지 않고 일반 인증서를 제시한 서버에는 이름도 보내지 않는다.
                if not conn.session_reused or conn.getpeercert(binary_form=True):
                    conn.close()
                    raise OSError
        except (OSError, ValueError):
            with self._lock:
                if self._connecting == request:
                    self._connecting = ""
                    self._notice = "연결하지 못했어요. 새 초대 코드와 두 기기의 네트워크·방화벽을 확인하세요."
            return
        self._serve(conn, address[0], request)

    def _serve(self, conn: ssl.SSLSocket, ip: str, request: str):
        link = None

        def current() -> bool:
            # 잠금 안에서 이름 확인 전에는 요청을, 그 뒤에는 승인 대기·연결 목록을 확인한다.
            # 멈췄다가 재개해도 이전 요청이나 같은 이름으로 끊은 연결이 되살아나지 않는다.
            return link.id in self._links if link else self._connecting == request

        reason = "상대와 연결이 끊어졌어요."
        try:
            with conn:
                with self._lock:
                    if not current():
                        return
                conn.sendall(_frame(hello=self.name))
                conn.settimeout(0.15)
                last = ping = start = time.monotonic()
                buffer = bytearray()
                local = remote = False
                while True:
                    now = time.monotonic()
                    if not link and now - start >= 5:
                        return
                    if link and not link.active and now - start >= _INVITE_SECONDS:
                        reason = "승인 시간이 지났어요."
                        return
                    with self._lock:
                        if not current():
                            return
                        approve = link and link.approved and not local
                        if link and link.outgoing:
                            outgoing, link.outgoing = link.outgoing, b""
                        else:
                            outgoing = b""
                    if approve:
                        conn.sendall(_frame(approve=True))
                        local = True
                        with self._lock:
                            link.active = remote
                    if outgoing:
                        conn.sendall(outgoing)
                    if now - last >= 65:
                        return
                    if now - ping >= 20:
                        conn.sendall(_frame(ping=True))
                        ping = now
                    row = _read_frame(conn, buffer)
                    if row is None:
                        continue
                    last = time.monotonic()
                    with self._lock:
                        if not current():
                            return
                        if not link:
                            name = _name(row.get("hello"))
                            if name == self.name or any(p.name == name for p in self._links.values()):
                                reason = "이미 사용 중인 이름이에요. 서로 다른 이름으로 시작하세요."
                                return
                            link = _Link(name, ip)
                            self._links[link.id] = link
                            self._connecting = self._notice = ""
                            continue
                        if row.get("ping") is True:
                            continue
                        if row.get("approve") is True:
                            remote = True
                            link.active = local
                            continue
                        if not link.active:
                            return
                        if type(row.get("received")) is bool and not link.receipt.is_set() and not link.outgoing:
                            link.received = row["received"]
                            link.receipt.set()
                            continue
                        text = row.get("say")
                        if not isinstance(text, str) or not text.strip():
                            return
                        text.encode("utf-8")
                    # 앱의 입력 대기열에 들어간 뒤에만 상대에게 도착을 알린다.
                    received = self._enqueue(link.name, text, link.id)
                    conn.sendall(_frame(received=received))
        except (OSError, ValueError, RecursionError):
            pass
        finally:
            with self._lock:
                if not link and self._connecting == request:
                    self._connecting = ""
                    self._notice = reason
                if link:
                    if self._links.pop(link.id, None):
                        self._notice = f"{link.name} · {reason}"
                    link.cancel_send()
                    link.receipt.set()

    def decide(self, action: str, link_id: str):
        with self._lock:
            if action == "lan_cancel" and self._invite and link_id == self._invite:
                self._invite = self._address = ""
                self._notice = "초대를 취소했어요."
                return
            link = self._links.get(link_id) if isinstance(link_id, str) else None
            if not link:
                raise ValueError("이미 끝난 요청이에요. 현재 연결을 확인하세요.")
            if action == "lan_drop":
                self._links.pop(link_id)
                link.cancel_send()
                link.receipt.set()
                self._notice = f"{link.name} · 연결을 종료했어요."
            elif action == "lan_approve" and not self._paused:
                link.approved = True
            else:
                raise ValueError("현재 승인할 수 없는 요청이에요.")

    def routes(self) -> dict[str, str]:
        with self._lock:
            return {p.name: p.id for p in self._links.values() if p.active}

    def peers(self) -> list[str]:
        return sorted(self.routes())

    def send(self, to: str, text: str, route: str):
        """단일 판단 루프가 한 번에 한 말만 보낸다. 확인을 잃으면 연결을 닫고 재전송하지 않는다."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("보낼 내용을 입력하세요.")
        frame = _frame(say=text)
        with self._lock:
            link = self._links.get(route)
            if not link or not link.active or link.name != to or self._paused:
                raise ValueError("현재 연결된 상대가 아니에요.")
            link.received = None
            link.receipt.clear()
            link.outgoing = frame
        if not link.receipt.wait(5):
            with self._lock:
                self._links.pop(link.id, None)
                link.cancel_send()
        if link.received is None:
            raise DeliveryUnknown("상대 쪽 접수 여부를 확인하지 못했어요.")
        if not link.received:
            raise ValueError("연결이 중단됐거나 상대 수신함이 가득 찼어요.")

    def pause(self, paused: bool):
        with self._lock:
            self._paused = paused
            if paused:
                self._invite = self._address = self._connecting = ""
                self._links = {k: v for k, v in self._links.items() if v.active}
                for link in self._links.values():
                    link.cancel_send()

    def close(self):
        with self._lock:
            self._closed = True
            self._invite = self._address = self._connecting = ""
            for link in self._links.values():
                link.cancel_send()
                link.receipt.set()
            self._links.clear()
