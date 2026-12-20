"""Baby가 만든 도구는 코드 그대로 보관한다. 읽거나 복원하는 동안에는 실행하지 않는다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

from drawer import ALIASES, TOOLS, example_call, instructions as guide_text, ordered_names, tool_id
from play_files import MAX_TEXT_BYTES
from tools import parse_complete_json_object, replace_state_file

CUSTOM_PATH = Path("custom_tools.json")
_ORDER = "$order"  # 도구 식별자로 쓸 수 없는 키. 순서와 소스를 한 번에 교체한다.


def _check_id(key: str) -> None:
    if not isinstance(key, str) or len(key) > 48 or not key.isidentifier():
        raise ValueError("Use a Python identifier up to 48 characters.")
    canonical = unicodedata.normalize("NFKC", key).casefold()
    if canonical in TOOLS or canonical in ALIASES or canonical == "drawer":
        raise PermissionError("Built-in tools and aliases cannot be edited.")


def _size(code: str) -> int:
    size = len(code.encode("utf-8")) if isinstance(code, str) and code.strip() else 0
    if not 0 < size <= MAX_TEXT_BYTES:
        raise ValueError(f"Provide nonempty Python code up to {MAX_TEXT_BYTES} UTF-8 bytes.")
    return size


def load_drawer(path: Path = CUSTOM_PATH) -> tuple[dict[str, str], list[str]]:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("직접 만든 도구는 일반 파일에서만 읽을 수 있어요.")
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, []
    records = parse_complete_json_object(content)
    if records is None:
        raise ValueError("직접 만든 도구 목록을 읽을 수 없어요. custom_tools.json을 확인하세요.")
    order = records.pop(_ORDER, [])
    normalized = {tool_id(key): code for key, code in records.items()}
    if len(normalized) != len(records):
        raise ValueError("자작 도구 이름이 자모를 합치면 겹칩니다. custom_tools.json에서 이름을 구분해 주세요.")
    records = normalized
    if not isinstance(order, list) or any(not isinstance(name, str) for name in order):
        raise ValueError("서랍 순서는 도구 이름 목록으로 지정하세요.")
    order = [tool_id(name) for name in order]
    if any(name not in TOOLS and name not in records for name in order) or len(set(order)) != len(order):
        raise ValueError("서랍 순서에 중복되거나 없는 도구가 있어요.")
    try:
        for key, code in records.items():
            _check_id(key)
            _size(code)
    except (ValueError, PermissionError) as error:
        raise ValueError("자작 도구의 이름이나 코드를 확인하세요. 내장 도구와 같은 이름은 쓸 수 없어요.") from error
    return records, order


def load_custom(path: Path = CUSTOM_PATH) -> dict[str, str]:
    return load_drawer(path)[0]


def instructions(guide: int, *, reverse: bool = False) -> str:
    order = []
    if guide == 2:
        try:
            _, order = load_drawer()
        except (OSError, ValueError):
            pass  # 저장 파일이 손상돼도 기본 순서로 내장 도구의 안내를 읽을 수 있다.
    return guide_text(guide, reverse=reverse, order=order)


def version(code: str) -> str:
    # 같은 이름을 고쳐 쓴 뒤에도 실제 실행한 코드를 저장 기록과 대조할 수 있게 한다.
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]


def edit(id: str, *, code: str | None = None, delete: bool = False, position: str | int | None = None,
         remaining: int | None, reverse: bool = False) -> tuple[str, int]:
    if type(delete) is not bool or sum((code is not None, delete, position is not None)) != 1:
        raise ValueError("Supply id with one of code, delete=true or position.")
    if position is None:
        _check_id(id)
    records, order = load_drawer()
    size = 0
    if position is not None:
        # 뒤집기 실험에서도 Baby가 실제로 본 목록의 앞과 뒤를 기준으로 옮긴다.
        names = ordered_names(records, order, reverse)
        if not isinstance(id, str) or id not in names:
            raise ValueError("Move an existing tool using its drawer id.")
        if isinstance(position, str):
            position = {"front": 1, "back": len(names)}.get(position)
        if type(position) is not int or not 1 <= position <= len(names):
            raise ValueError(f'Use position "front", "back" or 1 to {len(names)}.')
        if names[position - 1] == id:
            return f"{id} already at position {position}.", 0
        names.remove(id)
        names.insert(position - 1, id)
        order = names[::-1] if reverse else names
        result = f"Moved {id} to position {position} of {len(names)}."
    elif delete:
        if id not in records:
            raise ValueError("No saved tool with that id.")
        result = f"Discarded {id} ({version(records.pop(id))})."
        if id in order:
            order.remove(id)
    else:
        size = _size(code)
        if remaining is not None and size > remaining:
            raise PermissionError("File write budget exceeded.")
        result = f"{'Updated' if id in records else 'Saved'} {id} ({version(code)}). Not run."
        result += "\n" + example_call("python", {"id": id})
        records[id] = code

    # 실행 폴더의 단일 작성자 잠금 아래서 완성된 사본으로만 교체한다.
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=".", prefix=".custom-", delete=False)
    path = Path(temp.name)
    try:
        with temp:
            payload = {_ORDER: order, **records} if order else records
            json.dump(payload, temp, ensure_ascii=False, indent=2)
        replace_state_file(path, CUSTOM_PATH)
    finally:
        path.unlink(missing_ok=True)
    return result, size
