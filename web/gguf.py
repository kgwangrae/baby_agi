"""브라우저에서 선택한 모델을 로컬 Ollama에 등록한다. 사용자 경로는 열지 않는다."""

from contextlib import closing
import errno
import hashlib
from http.client import HTTPConnection, HTTPException
import time
import json
import os
import re
from shutil import disk_usage
from tempfile import TemporaryFile, gettempdir
from urllib.parse import urlsplit

import model_profiles
from technical_log import log

CHUNK = 4 * 1024 * 1024
SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)


# 한 폴더의 표준 Hugging Face 모델만 받는다. 경로·스크립트·다른 체크포인트는 보내지 않는다.
WEIGHT = re.compile(r"model(?:-(\d{5})-of-(\d{5}))?\.safetensors")
SUPPORT = {"config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja",
           "generation_config.json", "special_tokens_map.json", "added_tokens.json",
           "model.safetensors.index.json", "vocab.json", "merges.txt"}


def local_url() -> str:
    server = model_profiles.local_server(os.getenv("AGI_OLLAMA_CHAT_URL", model_profiles.CHAT_URL))
    if not server:
        raise ValueError("모델은 이 컴퓨터의 Ollama에서만 등록할 수 있어요.")
    return server


def failure(path, detail):
    reason = str(detail)[:512]
    lower = reason.lower()
    if "no space" in lower or "disk full" in lower:
        hint = "Ollama 저장 공간을 확보하세요."
    elif "out of memory" in lower or "system memory" in lower:
        hint = "메모리를 확보하거나 더 작은 모델을 선택하세요."
    elif path == "/api/create":
        hint = "원본 파일과 분할 구성을 확인하고 Ollama가 이 모델을 지원하는지 확인하세요."
    else:
        hint = "Ollama 실행 상태와 설치 목록을 확인하세요."
    return ValueError(f"{hint} ({reason})")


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
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        detail = parsed.get("error") or detail
                except ValueError:
                    pass
                raise failure(path, detail or f"HTTP {response.status}")
            if method in ("HEAD", "DELETE") or size is not None:
                return True
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError(f"Ollama의 {path} 응답 형식을 확인할 수 없어요. 설치 목록을 다시 확인하세요.")
            if result.get("error"):
                raise failure(path, result["error"])
            return result


def inventory(server: str) -> dict[str, dict]:
    entries = request(server, "GET", "/api/tags").get("models")
    # 목록을 잘못 읽은 경우 빈 목록으로 간주하면 기존 모델을 덮어쓸 수 있다.
    if not isinstance(entries, list):
        raise ValueError("Ollama의 설치 목록을 읽지 못했어요.")
    rows = {}
    for row in entries:
        name = (row.get("name") or row.get("model")) if isinstance(row, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("Ollama의 설치 목록에서 모델 이름을 확인할 수 없어요.")
        rows[name] = row
    return rows


def local_model(row: dict) -> bool:
    return (isinstance(row.get("details"), dict) and row["details"].get("format") in ("gguf", "safetensors")
            and not row.get("remote_host") and not row.get("remote_model"))


def models(server: str) -> dict[str, bool]:
    """이름 충돌은 전체 목록에서 확인하고 로컬에서 지원하는 형식만 선택지로 표시한다."""
    return {name: local_model(row) for name, row in inventory(server).items()}


def verify_model(server: str, name: str, tags: dict[str, bool] | None = None) -> None:
    """tags는 방금 읽은 설치 목록이다. 없으면 다시 읽는다."""
    if tags is None:
        tags = models(server)
    by_name = {model_profiles.installed_name(tag): local for tag, local in tags.items()}
    if not by_name.get(model_profiles.installed_name(name)):
        raise ValueError("로컬 모델 목록에 없는 모델이에요. 목록을 다시 확인해 주세요.")
    info = request(server, "POST", "/api/show", {"model": name}, timeout=model_profiles.SHOW_TIMEOUT)
    capabilities = info.get("capabilities")
    if (info.get("remote_model") or info.get("remote_host")
            or not isinstance(capabilities, list) or "completion" not in capabilities):
        raise ValueError("로컬에서 대화할 수 있는 모델을 선택하세요. Ollama 버전과 모델 종류를 확인해 주세요.")


def manifest(stream, length: int) -> tuple[str, dict[str, int]]:
    # 첫 줄은 이름·파일별 길이, 이후는 선택 순서대로 이어진 파일 본문이다.
    line = stream.readline(min(length, 65536))
    if not line.endswith(b"\n"):
        raise ValueError("선택한 파일 목록을 읽지 못했어요.")
    data = json.loads(line)
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise ValueError("모델 파일 목록을 확인하세요.")
    name = data.get("name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,62}", name):
        raise ValueError("모델 이름은 영문 소문자나 숫자로 시작하고 마침표, 밑줄, 붙임표만 추가할 수 있어요.")
    files = {}
    parts = set()
    series = set()
    for item in data["files"]:
        if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
            raise ValueError("모델 파일 이름과 크기를 확인하세요.")
        filename, size = item
        if filename in files or type(size) is not int or size <= 0:
            raise ValueError("이름이 겹치거나 빈 파일이 있어요.")
        files[filename] = size
        if re.fullmatch(r'[^/\\:\x00-\x1f]{1,250}\.gguf', filename, re.IGNORECASE):
            if size < 24:
                raise ValueError("GGUF 파일이 너무 작아요. 다운로드가 완료됐는지 확인하세요.")
            if match := SPLIT.fullmatch(filename):
                base, index, total = match.groups()
                series.add((base, int(total)))
                parts.add(int(index))
        elif filename not in SUPPORT and not WEIGHT.fullmatch(filename):
            raise ValueError("GGUF 파일이나 Safetensors 모델 폴더를 선택하세요.")
    if not files or sum(files.values()) != length - len(line):
        raise ValueError("파일 크기를 확인할 수 없어요. 파일을 다시 선택해 주세요.")
    weights = {f for f in files if WEIGHT.fullmatch(f)}
    if weights or SUPPORT.intersection(files):
        if not weights or files.keys() - weights - SUPPORT:
            raise ValueError("한 폴더의 Safetensors 모델과 설정 파일만 함께 등록하세요.")
        if "config.json" not in files or not {"tokenizer.json", "tokenizer.model"}.intersection(files):
            raise ValueError("config.json과 토크나이저가 있는 원본 모델 폴더를 선택하세요.")
        n = len(weights)
        if weights != {"model.safetensors"} and weights != {
            f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)
        }:
            raise ValueError("Safetensors 조각이 빠졌거나 여러 모델이 섞여 있어요.")
    elif parts or len(files) > 1:
        if len(series) != 1 or next(iter(series))[1] != len(files) or parts != set(range(1, len(files) + 1)):
            raise ValueError("같은 모델과 양자화 방식의 분할 파일을 첫 조각부터 마지막까지 모두 선택하세요.")
    return f"baby-{name}:latest", files


def upload(server, stream, size, progress, stopped, filename):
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
            if remaining == size and WEIGHT.fullmatch(filename):
                header = int.from_bytes(block[:8], "little")
                if not 2 <= header <= size - 8 or block[8:9] != b"{":
                    raise ValueError(f"{filename}의 Safetensors 헤더를 읽을 수 없어요.")
            if remaining == size and filename.lower().endswith(".gguf") and not block.startswith(b"GGUF"):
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

    # :latest를 생략한 이름도 같은 모델이다. 등록 후 선택에는 설치 목록의 표기를 쓴다.
    def listed_name(tags):
        return next((tag for tag in tags if model_profiles.installed_name(tag) == name), None)

    def check_name():
        if listed_name(models(server)):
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
            digest = upload(server, stream, size, report, stopped, filename)
            log.info("모델 파일 · %s · %s · %s", name, filename, digest)
            if filename not in SUPPORT and digest in digests.values():
                raise ValueError("내용이 같은 조각이 있어요. 원본 분할 파일을 다시 확인하세요.")
            digests[filename] = digest
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise ValueError("임시 파일을 저장할 공간이 부족해요. 여유 공간을 확보하고 다시 시도하세요.") from error
            raise
    if stopped():
        raise InterruptedError("앱을 종료하고 있어요.")
    check_name()
    progress(f"{name} · 모델 등록 중")
    try:
        result = request(server, "POST", "/api/create", {"model": name, "files": digests, "stream": False}, timeout=600)
    except (OSError, HTTPException) as error:
        raise ValueError("등록 결과를 받지 못했어요. 다시 등록하기 전에 설치 목록을 확인하세요.") from error
    if result.get("status") != "success":
        raise ValueError("등록 완료를 확인하지 못했어요. Ollama의 설치 목록을 확인해 주세요.")
    # 등록 요청을 반복하면 기존 모델을 덮을 수 있다. 목록만 다시 읽는다.
    try:
        tags = models(server)
        for delay in (0.2, 0.5):
            if listed_name(tags) or stopped():
                break
            time.sleep(delay)
            tags = models(server)
        installed = listed_name(tags) or name
        verify_model(server, installed, tags)
    except (OSError, HTTPException, ValueError) as error:
        raise ValueError(f"{name} 등록 후 확인에 실패했어요. 목록을 다시 확인하고 적용하세요. {error}") from error
    return installed
