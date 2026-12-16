"""진단 화면의 조회·내보내기·정리. 조회 때문에 모델을 부르거나 빈 DB·수첩을 만들지 않는다."""

import hashlib
import json
from pathlib import Path

from notes import load_notes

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


def read_page(key: str, page: int, *, db_root: Path | None = None) -> dict:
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
        facts = read_object("facts.json")
        rows = [{"id": k, "text": str(v)} for k, v in facts.items()]
        return {"total": len(rows), "rows": rows[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]}
    collection = collection_for(key, db_root)
    total = collection.count() if collection is not None else 0
    end = total - page * PAGE_SIZE
    if end <= 0:
        return {"total": total, "rows": []}
    data = collection.get(offset=max(0, end - PAGE_SIZE), limit=min(end, PAGE_SIZE), include=["documents", "metadatas"])
    rows = [
        {"id": key, "text": doc or "", "meta": meta or {}}
        for key, doc, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
    ]
    return {"total": total, "rows": rows[::-1]}


def export_records(*, db_root: Path | None = None) -> Path:
    from web.diagnostics import export_collections

    collections = [collection_for(key, db_root) for key in ("hot", "cold", "emotion")]
    return export_collections(*collections)


def cleanup_preview(*, db_root: Path | None = None) -> dict:
    from web.diagnostics import matching_ideographs

    rows = []
    for key in COLLECTIONS:
        collection = collection_for(key, db_root)
        if collection is not None:
            rows.extend(matching_ideographs(key, collection.get(include=["documents"])))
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
