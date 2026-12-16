"""브라우저에서 선택한 GGUF를 로컬 Ollama에 등록한다. 사용자 경로는 열지 않는다."""

from contextlib import closing
import errno
import hashlib
from http.client import HTTPConnection
import json
import os
import re
from shutil import disk_usage
from tempfile import TemporaryFile, gettempdir
from urllib.parse import urlsplit

import model_profiles

CHUNK = 4 * 1024 * 1024
SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)


def local_url() -> str:
    server = model_profiles.local_server(os.getenv("AGI_OLLAMA_CHAT_URL", model_profiles.CHAT_URL))
    if not server:
        raise ValueError("GGUF는 이 컴퓨터의 Ollama에서만 등록할 수 있어요.")
    return server


def request(server, method, path, body=None, *, size=None, timeout=8):
    # 로컬 파일을 프록시나 다른 호스트로 보내지 않는다. 리디렉션도 따라가지 않는다.
    url = urlsplit(server)
    headers = {}
    if size is not None:
        headers = {"Content-Length": str(size), "Content-Type": "application/octet-stream"}
    elif body is not None:
        headers = {"Content-Type": "application/json"}
        body = json.dumps(body).encode()
    with closing(HTTPConnection(url.hostname, url.port, timeout=timeout, blocksize=CHUNK)) as conn:
        try:
            conn.request(method, path, body=body, headers=headers)
        except ConnectionRefusedError as error:
            raise ValueError("이 컴퓨터에서 Ollama를 실행하고 다시 시도하세요.") from error
        with conn.getresponse() as response:
            if method == "HEAD" and response.status == 404:
                return False
            raw = response.read()
            if response.status not in (200, 201):
                detail = raw[:512].decode("utf-8", errors="replace")
                if path == "/api/create":
                    detail = "모델 형식과 Ollama 버전, 디스크 여유 공간을 확인하세요. " + detail
                raise ValueError(f"Ollama가 요청을 처리하지 못했어요({response.status}). {detail}")
            if method == "HEAD" or size is not None:
                return True
            result = json.loads(raw)
            if result.get("error"):
                raise ValueError(str(result["error"]))
            return result


def models(server: str) -> dict[str, bool]:
    """이름 충돌은 전체 목록에서 확인하고 로컬 GGUF만 선택지로 표시한다."""
    entries = request(server, "GET", "/api/tags")["models"]
    return {
        row["name"]: ((row.get("details") or {}).get("format") == "gguf"
                      and not row.get("remote_host") and not row.get("remote_model"))
        for row in entries
    }


def verify_model(server: str, name: str, tags: dict[str, bool] | None = None) -> None:
    """tags는 방금 읽은 설치 목록이다. 없으면 다시 읽는다."""
    if tags is None:
        tags = models(server)
    if not {tag.lower(): local for tag, local in tags.items()}.get(name.lower()):
        raise ValueError("로컬 GGUF 목록에 없는 모델이에요. 목록을 다시 확인해 주세요.")
    info = request(server, "POST", "/api/show", {"model": name})
    if info.get("remote_model") or info.get("remote_host") or "completion" not in (info.get("capabilities") or []):
        raise ValueError("로컬에서 대화할 수 있는 모델을 선택하세요. Ollama 버전과 모델 종류를 확인해 주세요.")


def manifest(stream, length: int) -> tuple[str, dict[str, int]]:
    # 첫 줄은 이름·파일별 길이, 이후는 선택 순서대로 이어진 파일 본문이다.
    line = stream.readline(min(length, 65536))
    if not line.endswith(b"\n"):
        raise ValueError("선택한 파일 목록을 읽지 못했어요.")
    data = json.loads(line)
    name = data.get("name", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,62}", name):
        raise ValueError("모델 이름은 영문 소문자나 숫자로 시작하고 마침표, 밑줄, 붙임표만 추가할 수 있어요.")
    files = {}
    parts = set()
    series = set()
    for filename, size in data["files"]:
        if (not re.fullmatch(r'[^/\\:\x00-\x1f]{1,250}\.gguf', filename, re.IGNORECASE)
                or filename in files or type(size) is not int or size < 24):
            raise ValueError("이름이 겹치거나 올바른 GGUF 파일이 아니에요.")
        files[filename] = size
        if match := SPLIT.fullmatch(filename):
            base, index, total = match.groups()
            series.add((base, int(total)))
            parts.add(int(index))
    if not files or sum(files.values()) != length - len(line):
        raise ValueError("파일 크기를 확인할 수 없어요. 파일을 다시 선택해 주세요.")
    if parts or len(files) > 1:
        if len(series) != 1 or next(iter(series))[1] != len(files) or parts != set(range(1, len(files) + 1)):
            raise ValueError("같은 모델과 양자화 방식의 분할 파일을 첫 조각부터 마지막까지 모두 선택하세요.")
    return f"baby-{name}:latest", files


def upload(server, stream, size, progress, stopped):
    # Ollama는 전송 전에 SHA-256을 요구한다. 한 번에 한 조각만 임시 보관한다.
    digest = hashlib.sha256()
    remaining = size
    with TemporaryFile() as part:
        while remaining:
            if stopped():
                raise InterruptedError("앱을 종료하고 있어요.")
            block = stream.read(min(remaining, CHUNK))
            if not block:
                raise ValueError("파일을 모두 받기 전에 연결이 끊겼어요.")
            if remaining == size and not block.startswith(b"GGUF"):
                raise ValueError("GGUF 파일 내용이 맞지 않아요. 다운로드가 끝난 원본 파일을 선택하세요.")
            digest.update(block)
            part.write(block)
            remaining -= len(block)
            progress(f"파일 확인 {1 - remaining / size:.0%}")
        key = "sha256:" + digest.hexdigest()
        path = "/api/blobs/" + key
        if not request(server, "HEAD", path):
            progress("Ollama에 저장 중")
            part.seek(0)
            request(server, "POST", path, part, size=size, timeout=600)
        return key


def register(server: str, stream, length: int, progress, stopped) -> str:
    name, files = manifest(stream, length)

    def check_name():
        if name in {tag.lower() for tag in models(server)}:
            raise ValueError(f"{name}은 이미 있어요. 설치된 모델에서 선택하거나 다른 이름을 입력하세요.")

    check_name()
    digests = {}
    for i, (filename, size) in enumerate(files.items(), 1):
        def report(note, index=i):
            progress(f"{name} · {index}/{len(files)} · {note}")

        try:
            # Ollama와 임시 폴더가 같은 디스크라면 앞 조각을 저장한 뒤 여유 공간이 줄어든다.
            free = disk_usage(gettempdir()).free
            if size > free:
                raise ValueError(f"임시 공간이 부족해요. {filename}에 {size / 1e9:.2f} GB가 필요하고 "
                                 f"{free / 1e9:.2f} GB가 남아 있어요.")
            digests[filename] = upload(server, stream, size, report, stopped)
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise ValueError("임시 파일을 저장할 공간이 부족해요. 여유 공간을 확보하고 다시 시도하세요.") from error
            raise
    if stopped():
        raise InterruptedError("앱을 종료하고 있어요.")
    check_name()
    progress(f"{name} · 모델 등록 중")
    result = request(server, "POST", "/api/create", {"model": name, "files": digests, "stream": False}, timeout=600)
    if result.get("status") != "success":
        raise ValueError("등록 완료를 확인하지 못했어요. Ollama의 설치 목록을 확인해 주세요.")
    verify_model(server, name)
    return name
