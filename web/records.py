"""진단 화면의 조회·내보내기·정리. 조회 때문에 모델을 부르거나 빈 DB·수첩을 만들지 않는다."""

import hashlib
import json
from pathlib import Path

from custom_tools import load_drawer, version
from drawer import TOOLS, ordered_names
from experiment import DEFAULTS
from notes import load_notes
import play_files

COLLECTIONS = {
    "hot": ("./memory_db", "hot_episodic"),
    "cold": ("./memory_db", "cold_archive"),
    "emotion": ("./emotion_db", "emotion_space"),
}
PAGE_SIZE = 30


def read_object(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}의 저장 형식을 확인해 주세요.")
    # JSON을 읽은 뒤 화면 응답을 보낼 수 없는 수치(예: 1e400)도 교체 전에 발견한다.
    try:
        json.dumps(data, allow_nan=False)
    except ValueError as error:
        raise ValueError(f"{path}에 표시할 수 없는 수치가 있습니다.") from error
    return data


def collection_for(key: str, db_root: Path | None = None):
    folder, name = COLLECTIONS[key]
    if db_root is not None:
        folder = str(db_root / folder)
    if not Path(folder).exists():
        return None
    from web.diagnostics import existing_collection

    return existing_collection(folder, name)


def drawer_snapshot(settings: dict | None) -> tuple[dict[str, str], list[str], bool]:
    tools, order = load_drawer()
    applied = settings if isinstance(settings, dict) else {}
    reverse = bool(applied.get("DRAWER_REVERSED", DEFAULTS["DRAWER_REVERSED"]))
    return tools, ordered_names(tools, order, reverse), reverse


def _read_rows(collection, expected: int, include: list[str], **bounds) -> dict:
    # 기억 정리 중에 일부만 읽혔을 때 빈 목록이나 삭제 대상 전체로 오인하지 않게 한다.
    data = collection.get(include=include, **bounds)
    if any(len(data.get(field) or []) != expected for field in ("ids", *include)):
        raise ValueError("요청한 기록 수와 받은 수가 다릅니다. 잠시 뒤 다시 확인해 주세요.")
    return data


def read_page(key: str, page: int, *, db_root: Path | None = None, settings: dict | None = None) -> dict:
    if key == "playroom":
        names = play_files.names()
        rows = []
        for name in names[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]:
            # 자료를 실행하거나 이미지로 해석하지 않는다. 깨진 파일 하나가 목록 전체를 가리지 않게 한다.
            try:
                if Path(name).suffix.lower() in play_files.IMAGE_TYPES:
                    text = "이미지 · " + format((play_files.ROOT / name).lstat().st_size, ",") + "바이트"
                else:
                    text = play_files.read_text(name)
            except (ValueError, OSError):
                text = "내용을 읽을 수 없어요. UTF-8 텍스트인지, 16 KiB 이하인지 확인하세요."
            rows.append({"id": name, "text": text})
        if not names:
            text_types = ", ".join(sorted(play_files.TEXT_TYPES))
            image_types = ", ".join(sorted(play_files.IMAGE_TYPES))
            return {"total": 0, "rows": [], "hint": (
                "playroom/ 폴더 바로 아래에 열 수 있는 작업 파일이 없어요.\n"
                f"텍스트({text_types})는 {play_files.MAX_TEXT_BYTES // 1024} KiB, "
                f"이미지({image_types})는 {play_files.MAX_IMAGE_BYTES // 1024**2} MiB까지 지원해요."
            )}
        return {"total": len(names), "rows": rows}
    if key == "custom":
        tools, names, reverse = drawer_snapshot(settings)
        positions = [(i, name) for i, name in enumerate(names, 1) if name in tools]
        rows = [{"id": name, "position": i, "version": version(tools[name]), "text": tools[name]}
                for i, name in positions[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]]
        titles = [TOOLS[name].title(name) if name in TOOLS else f"{name} · 자작 도구" for name in names]
        return {"total": len(tools), "rows": rows, "drawer": titles, "reversed": reverse}
    if key == "notes":
        # 버린 메모도 백업에 남으므로 보관 상태를 구분해 보여 준다.
        notes = sorted(load_notes().items(), key=lambda item: item[1]["updated"], reverse=True)
        rows = []
        for note_id, note in notes[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]:
            label = " · ".join(filter(None, (
                "휴지통" if note["discarded"] else "", note["group"], note["title"], note["updated"], note_id,
            )))
            rows.append({"id": label, "text": note["text"]})
        return {"total": len(notes), "rows": rows}
    if key == "facts":
        try:
            facts = read_object("facts.json")
        except json.JSONDecodeError as error:
            raise ValueError(f"facts.json의 {error.lineno}행 {error.colno}열 부근을 확인해 주세요.") from error
        rows = []
        for name, text in facts.items():
            if not isinstance(text, str):
                raise ValueError(f"facts.json에서 ‘{name}’ 항목의 내용을 문자열로 저장해 주세요.")
            rows.append({"id": name, "text": text})
        return {"total": len(rows), "rows": rows[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]}
    collection = collection_for(key, db_root)
    total = collection.count() if collection is not None else 0
    end = total - page * PAGE_SIZE
    if end <= 0:
        return {"total": total, "rows": []}
    size = min(end, PAGE_SIZE)
    data = _read_rows(collection, size, ["documents", "metadatas"], offset=end - size, limit=size)
    rows = [
        {"id": key, "text": doc or "", "meta": meta or {}}
        for key, doc, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
    ]
    return {"total": total, "rows": rows[::-1]}


def export_records(review: bool = False, *, db_root: Path | None = None) -> Path:
    from web.diagnostics import export_collections

    collections = [collection_for(key, db_root) for key in ("hot", "cold", "emotion")]
    return export_collections(*collections, review=review)


def cleanup_preview(*, db_root: Path | None = None) -> dict:
    from web.diagnostics import matching_ideographs

    rows = []
    for key in COLLECTIONS:
        collection = collection_for(key, db_root)
        if collection is not None:
            rows.extend(matching_ideographs(key, _read_rows(collection, collection.count(), ["documents"])))
    rows.sort(key=lambda row: (row["label"], row["id"]))
    revision = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return {"rows": rows, "revision": revision}


def remove_reviewed(revision: str, confirmation: str) -> int:
    from web.diagnostics import delete_and_check

    if confirmation != "삭제":
        raise ValueError("삭제하려면 ‘삭제’를 입력해 주세요.")
    preview = cleanup_preview()
    if not preview["rows"] or revision != preview["revision"]:
        raise ValueError("대상이 달라졌어요. 목록을 다시 확인해 주세요.")
    # 다른 종류의 기억까지 한꺼번에 되돌릴 수 없으므로 삭제 후 실제 남은 ID를 확인한다.
    removed = 0
    for key in COLLECTIONS:
        ids = [row["id"] for row in preview["rows"] if row["label"] == key]
        if ids:
            try:
                delete_and_check(collection_for(key), ids)
            except Exception as error:
                raise RuntimeError(
                    f"{removed}건까지 삭제를 확인했어요. 일부만 지워졌을 수 있으니 목록을 다시 확인해 주세요. {error}"
                ) from error
            removed += len(ids)
    return removed
