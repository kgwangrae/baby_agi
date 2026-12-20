"""놀이방에서 직접 고른 자료를 읽고 새 작업물만 저장한다."""

from __future__ import annotations

import ntpath
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import unicodedata


ROOT = Path("playroom")
TEXT_TYPES = {".txt", ".md", ".csv", ".json", ".xml"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
TEXT_NAME_HINT = f"Use a file name without a path ({', '.join(sorted(TEXT_TYPES))})."
IMAGE_HINT = 'For images, use observe with target "file" and name.'
MAX_TEXT_BYTES = 16_384
MAX_IMAGE_BYTES = 8 * 1024 * 1024
PAGE_CHARS = 540  # 다음 판단에 전달되는 600자 중 이어 읽을 위치를 표시할 자리를 남긴다.


def file_key(name: str) -> str:
    """다른 OS로 옮겼을 때 대소문자나 자모 결합 방식만 다른 경로가 겹치지 않게 한다."""
    return unicodedata.normalize("NFC", name).casefold()


def name_in_use(name: str) -> bool:
    """목록에 보이지 않는 폴더나 링크도 같은 이름으로 덮어쓰지 않는다."""
    root = _root()
    key = file_key(name)
    return root.exists() and any(file_key(item.name) == key for item in root.iterdir())


def windows_reserved(name: str) -> bool:
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    return PureWindowsPath(name).is_reserved()


def allowed(name: str, types: set[str]) -> bool:
    # 경로 대신 단일 이름만 받는다. Windows 장치명과 대체 데이터 스트림도 제외한다.
    # UTF-8로 변환할 수 없는 이름 하나가 전체 목록과 활동 기록을 깨뜨리지 않게 한다.
    return (
        isinstance(name, str) and 0 < len(name) <= PAGE_CHARS and not name.startswith(".")
        and not re.search(r'[\\/:*?"<>|\x00-\x1f\ud800-\udfff]', name)
        and (os.name != "nt" or not windows_reserved(name)) and Path(name).suffix.lower() in types
    )


def _root(root: Path = ROOT) -> Path:
    if root.is_symlink() or root.is_junction():
        raise PermissionError("Use a local playroom folder, not a link.")
    return root


def byte_limit(name: str) -> int:
    """크기를 검사할 때 지원하지 않는 이름은 빈 파일도 거절한다."""
    if allowed(name, TEXT_TYPES):
        return MAX_TEXT_BYTES
    if allowed(name, IMAGE_TYPES):
        return MAX_IMAGE_BYTES
    return -1


def _regular(path: Path, limit: int | None = None) -> bool:
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and (limit is None or info.st_size <= limit)


def names(root: Path = ROOT) -> list[str]:
    """코드와 도구, 백업에 같은 작업 파일만 노출한다. 조회만으로 폴더를 만들지 않는다."""
    if not _root(root).exists():
        return []
    return sorted(
        p.name for p in root.iterdir() if (limit := byte_limit(p.name)) >= 0 and _regular(p, limit)
    )


def _read(name: str, types: set[str], limit: int) -> bytes:
    if not allowed(name, types):
        if types == TEXT_TYPES and allowed(name, IMAGE_TYPES):
            raise ValueError(IMAGE_HINT)
        if types == TEXT_TYPES:
            raise ValueError(TEXT_NAME_HINT)
        raise ValueError(f"Use a playroom file name without a path ({', '.join(sorted(types))}).")
    path = _root() / name
    try:
        regular = _regular(path)
    except FileNotFoundError:
        # 다른 기기에서 온 한글 파일은 자모가 분리돼 있을 수 있다. 원래 이름은 바꾸지 않는다.
        key = unicodedata.normalize("NFC", name)
        matches = [item for item in names() if unicodedata.normalize("NFC", item) == key]
        if not matches:
            raise
        if len(matches) > 1:
            raise ValueError("Multiple files match. Use an exact name from the file list.") from None
        path = path.with_name(matches[0])
        regular = _regular(path)
    if not regular:
        raise PermissionError("Only unlinked regular files can be opened.")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File exceeds {limit} bytes.")
    return data


def read_text(name: str) -> str:
    return _read(name, TEXT_TYPES, MAX_TEXT_BYTES).decode("utf-8-sig")


def image(name: str) -> bytes:
    return _read(name, IMAGE_TYPES, MAX_IMAGE_BYTES)


def run(action: str, name: str = "", text: str = "", offset: int = 0) -> str:
    """실제 추론에 전달되는 분량에 맞춰 다음 파일 번호 또는 문자 위치를 돌려준다."""
    if type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative integer offset.")
    if action == "list" and not name and not text:
        entries = names()
        stop, remaining = offset, PAGE_CHARS
        while stop < len(entries) and len(entries[stop]) <= remaining:
            remaining -= len(entries[stop]) + 1
            stop += 1
        return f"next_offset={stop if stop < len(entries) else 'end'}\n" + "\n".join(entries[offset:stop])
    if action == "read" and not text:
        content = read_text(name)
        stop = offset + PAGE_CHARS
        return f"next_offset={stop if stop < len(content) else 'end'}\n" + content[offset:stop]
    if action != "write":
        raise ValueError('Use "list" without a name or "read" with a name. Both accept offset. To save text, use write_file.')
    if offset or not allowed(name, TEXT_TYPES) or not isinstance(text, str):
        raise ValueError(f"Supply text and a new name. {TEXT_NAME_HINT}")
    # 기존 자료는 계속 읽되 새 이름 때문에 전체 ZIP 백업이 막히지 않게 한다.
    if windows_reserved(name):
        raise ValueError("Choose a file name that is not reserved on Windows.")
    data = text.encode("utf-8")
    if not data or len(data) > MAX_TEXT_BYTES:
        raise ValueError(f"Write 1 to {MAX_TEXT_BYTES} UTF-8 bytes.")
    path = _root() / name
    # 재시도도 같은 이름으로 새 파일을 만들지 못한다. 실패한 이번 쓰기만 치운다.
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if name_in_use(name):
        raise FileExistsError("Choose a new file name. This name already exists after Unicode and case normalization.")
    stream = path.open("xb")
    try:
        with stream:
            stream.write(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return f"Saved {name} ({len(data)} bytes)."
