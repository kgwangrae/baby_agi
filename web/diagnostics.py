"""웹에서 사용하는 기억 조회와 진단 내보내기."""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO

from activity_log import source_identity
from body import BodyState

RUNTIME_STATE_PATH = Path("runtime_state.json")

DUMP_DIR = Path("debug_dumps")
ACTIVITY_LOG_DIR = Path("activity_logs")
CHROMA_RETRY_COUNT = 3
CHROMA_RETRY_BASE_DELAY = 0.5
CJK_IDEOGRAPH_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")


def _collection_data(collection):
    if collection is None:
        return None
    for attempt in range(CHROMA_RETRY_COUNT):
        try:
            return collection.get(include=["documents", "metadatas"])
        except Exception:
            if attempt == CHROMA_RETRY_COUNT - 1:
                raise
            time.sleep(CHROMA_RETRY_BASE_DELAY * (2 ** attempt))


def export_collections(hot: Any, cold: Any, emotion: Any) -> Path:
    """기억이 보관함으로 이동하는 동안 일부만 읽었다면 파일을 완성본으로 남기지 않는다."""
    collections = (hot, cold, emotion)
    counts = [c.count() if c is not None else None for c in collections]
    tables = [_collection_data(collection) for collection in collections]
    for collection, data, count in zip(collections, tables, counts, strict=True):
        if collection is None:
            continue
        if collection.count() != count or any(
            len(data[field] or []) != count for field in ("ids", "documents", "metadatas")
        ):
            raise ValueError("기억을 모두 읽지 못했어요. 잠시 뒤 다시 저장해 주세요.")
    return write_text_dump(*tables)


def _snapshot_latest_activity() -> dict[str, Any]:
    """최신 저장 세션의 파일 목록과 크기를 먼저 고정해 내보내는 중의 추가 기록을 섞지 않는다."""
    snapshot: dict[str, Any] = {"session": None, "segments": [], "header": {}, "started_at": None}
    if not ACTIVITY_LOG_DIR.exists():
        return snapshot
    sessions = sorted(
        path for path in ACTIVITY_LOG_DIR.iterdir()
        if path.is_dir() and re.fullmatch(r"\d{8}_\d{6}_\d{6}", path.name)
    )
    if not sessions:
        return snapshot
    session = sessions[-1]
    paths = sorted(session.glob("*.jsonl"), key=lambda path: (
        not path.stem.isdigit(), int(path.stem) if path.stem.isdigit() else path.stem,
    ))
    snapshot.update(session=session, segments=[(path, path.stat().st_size) for path in paths])
    if paths:
        with paths[0].open("rb") as source:
            first_line = source.readline(snapshot["segments"][0][1])
        try:
            row = json.loads(first_line)
            if not isinstance(row, dict) or row.get("kind") not in {"session_start", "segment_start"}:
                raise ValueError("첫 행에 실행 헤더가 없습니다.")
            if not isinstance(row.get("value"), dict):
                raise ValueError("실행 헤더의 형식을 읽지 못했습니다.")
            snapshot.update(header=row["value"], started_at=row.get("time"))
        except (ValueError, UnicodeError) as error:
            snapshot["header_error"] = str(error)
    return snapshot


def _snapshot_diagnostic_state() -> list[dict[str, Any]]:
    records = []
    for path in (Path("facts.json"), RUNTIME_STATE_PATH, Path("recent_context.json")):
        record: dict[str, Any] = {"name": path.name}
        try:
            record["text"] = path.read_bytes().decode("utf-8")
        except FileNotFoundError:
            record["status"] = "없음"
        except (OSError, UnicodeError) as error:
            record.update(status="읽기 오류", error=str(error))
        else:
            try:
                json.loads(record["text"])
                record["status"] = "읽음"
            except ValueError as error:
                record.update(status="JSON 형식 오류 · 원문 포함", error=str(error))
        records.append(record)
    return records


def _write_activity_snapshot(file: TextIO, snapshot: dict[str, Any]) -> None:
    segments = snapshot["segments"]
    if not segments:
        file.write("저장된 실행 기록이 없습니다. 모델 호출 원문도 포함되지 않았습니다.\n")
        return
    requests = responses = 0
    for path, size in segments:
        file.write(f"\n[실행 기록 원문: {path.parent.name}/{path.name} · 시작 시점 {size}바이트]\n")
        remaining = size
        line_number = invalid_count = 0
        invalid_examples = []
        final_newline = True
        with path.open("rb") as source:
            while remaining:
                line = source.readline(remaining)
                if not line:
                    raise OSError(f"내보내는 중 실행 기록이 줄어들었습니다: {path.name}")
                remaining -= len(line)
                line_number += 1
                # UTF-8 자체가 손상되면 원문을 바꿔 저장하지 않고 이번 내보내기를 실패시킨다.
                text = line.decode("utf-8")
                file.write(text)
                final_newline = line.endswith(b"\n")
                try:
                    row = json.loads(text)
                    if not isinstance(row, dict) or not {"time", "sequence", "work", "kind", "value"} <= row.keys():
                        raise ValueError("기록 필드 누락")
                    value = row.get("value")
                    if isinstance(value, dict):
                        requests += row["kind"] == "model_request" and "messages" in value
                        responses += row["kind"] == "model_response" and "message" in value
                except ValueError:
                    invalid_count += 1
                    if len(invalid_examples) < 10:
                        invalid_examples.append(line_number)
        if not final_newline:
            file.write("\n[읽기 확인: 마지막 행이 줄바꿈 전에 끝났습니다. 작성 중이거나 불완전한 기록입니다.]\n")
        if invalid_count:
            examples = ", ".join(map(str, invalid_examples))
            file.write(f"[읽기 확인: JSON 또는 기록 형식 오류 {invalid_count}행 · 해당 행 번호: {examples}. 원문은 위에 그대로 포함했습니다.]\n")
        file.write(f"[실행 기록 원문 끝: {path.name}]\n")
    file.write(f"\n포함된 모델 호출 원문: 요청 {requests}건, 응답 {responses}건.\n")
    if not requests and not responses:
        file.write("이 실행 기록에는 모델 요청·응답 원문이 없습니다. 요약 설정이나 실제 호출 여부를 확인하세요.\n")


def _source_label(identity: dict[str, Any]) -> str:
    """첫머리에서는 버전을 짧게 읽고, 전체 값은 이어지는 진단 헤더에서 확인한다."""
    commit = str(identity.get("commit") or "확인 불가")[:12]
    fingerprint = str(identity.get("source_sha256") or "확인 불가")[:12]
    dirty = identity.get("dirty")
    modified = "코드 수정 있음" if dirty is True else "코드 수정 없음" if dirty is False else "수정 여부 확인 불가"
    return f"{commit} · {modified} · 소스 지문 {fingerprint}"


def write_text_dump(hot_data: dict | None, cold_data: dict | None, emo_data: dict | None) -> Path:
    """같은 시각의 이전 파일은 덮어쓰지 않는다."""
    table_sizes = []
    for data in (hot_data, cold_data, emo_data):
        if data is None:
            table_sizes.append("DB 없음")
            continue
        count = len(data["ids"])
        if any(len(data.get(field) or []) != count for field in ("documents", "metadatas")):
            raise ValueError("기억 원문과 메타데이터를 모두 읽지 못했습니다.")
        table_sizes.append(str(count))
    hot_count, cold_count, emo_count = table_sizes
    captured_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    activity = _snapshot_latest_activity()
    state_records = _snapshot_diagnostic_state()
    if all(table is None for table in (hot_data, cold_data, emo_data)) and not activity["session"] and all(
        record["status"] == "없음" for record in state_records
    ):
        raise ValueError("아직 내보낼 기억·실행 상태·활동 기록이 없어요.")
    export_source = source_identity()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    DUMP_DIR.mkdir(exist_ok=True)
    export_path = DUMP_DIR / f"full_agi_text_dump_{timestamp}.txt"
    with NamedTemporaryFile(dir=DUMP_DIR, suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as f:
            f.write(f"=== BABY-AGI FULL DATA TEXT DUMP ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
            f.write(f"내보내기 시작: {captured_at}\n")
            f.write(f"덤프 작성 버전: {_source_label(export_source)}\n")
            header = activity["header"]
            if activity["session"] is not None:
                f.write(f"최근 저장 실행: 시작 모델 {header.get('model', '확인 불가')} · 기록 {header.get('level', '확인 불가')}\n")
                f.write(f"그 실행의 버전: {_source_label(header)}\n")
                f.write("기억과 상태는 내보낼 때 읽습니다. 복원·초기화 뒤에는 마지막 실행 당시와 다를 수 있습니다.\n")
            else:
                f.write("최근 저장 실행: 없음 · 모델 호출 원문이 없습니다.\n")
            f.write(f"Summary -> Memory HOT: {hot_count} | Memory COLD: {cold_count} | Emotion Nodes: {emo_count}\n")
            f.write("\n포함 범위: 저장 기억·정서와 메타데이터, 사실 수첩, 실행 상태, 최근 대화, 가장 최근 저장된 실행 기록 전체.\n")
            f.write("실행 기록은 시작 시점의 파일 크기까지 포함하며, 이전 실행들과 합치지 않습니다.\n")
            f.write("\n[진단 헤더]\n")
            f.write("덤프 작성 코드(JSON): " + json.dumps(export_source, ensure_ascii=False, sort_keys=True) + "\n")
            f.write("이 코드는 내보낸 시점의 버전입니다. 과거 기억의 생성 버전으로 해석하지 않습니다.\n")
            if activity["session"] is not None:
                f.write(f"가장 최근 저장된 실행: {activity['session'].name} · 시작 {activity['started_at'] or '확인 불가'}\n")
                f.write(f"실행 기록 수준: {header.get('level', '확인 불가')} · 파일 {len(activity['segments'])}개\n")
                f.write("해당 실행 헤더(JSON): " + json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
                if activity.get("header_error"):
                    f.write(f"실행 헤더 읽기 오류: {activity['header_error']}\n")
                if header.get("level") == "summary":
                    f.write("요약 기록에는 모델 요청·응답 원문이 저장되지 않습니다. 남아 있는 기록만 포함합니다.\n")
                elif header.get("level") != "detail":
                    f.write("호출 원문의 기록 여부를 헤더로 확인할 수 없습니다. 마지막 실행 기록의 포함 건수를 확인하세요.\n")
            else:
                f.write("저장된 실행 기록 없음: 이 파일에는 모델 호출 원문이 없습니다.\n")
            if os.getenv("AGI_ACTIVITY_LOG", "detail").lower() == "off":
                f.write("현재 실행 환경은 기록 끄기(off) 설정입니다. 위에 실행 기록이 있다면 이전에 저장된 기록일 수 있습니다.\n")
            f.write("=" * 100 + "\n\n")

            f.write("--- PART 1. EMOTION SPACE (SYSTEM 0) ---\n")
            if isinstance(emo_data, dict) and emo_data.get("ids"):
                for idx, (doc_id, doc, meta) in enumerate(zip(emo_data["ids"], emo_data.get("documents", []), emo_data.get("metadatas", []))):
                    meta = meta or {}
                    f.write(f"[{idx + 1}] NODE_ID: {doc_id} | Valence Tint: {_read_numeric_field(meta, 'valence', 0.0):+.4f}\n")
                    f.write("Metadata JSON: " + json.dumps(meta, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                    f.write(f"Raw Text Context:\n{doc}\n")
                    f.write("-" * 60 + "\n")

            f.write("\n" + "=" * 100 + "\n\n")
            f.write("--- PART 2. HOT EPISODIC MEMORY (LEVEL 3) ---\n")
            if isinstance(hot_data, dict) and hot_data.get("ids"):
                for idx, (doc_id, doc, meta) in enumerate(zip(hot_data["ids"], hot_data.get("documents", []), hot_data.get("metadatas", []))):
                    meta = meta or {}
                    f.write(f"[{idx + 1}] ID: {doc_id} | Kind: {meta.get('kind', '')} | Time: {meta.get('time', '')}\n")
                    f.write(
                        f"Affective State: Emotion={meta.get('emotion', '')} | "
                        f"ARO={_read_numeric_field(meta, 'arousal', 0.0):.2f} | "
                        f"VAL={_read_numeric_field(meta, 'valence', 0.0):+.2f} | "
                        f"RPE={_read_numeric_field(meta, 'surprise', 0.0)}\n"
                    )
                    f.write("Metadata JSON: " + json.dumps(meta, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                    f.write(f"Raw Document:\n{doc}\n")
                    f.write("-" * 60 + "\n")

            f.write("\n" + "=" * 100 + "\n\n")
            f.write("--- PART 3. COLD ARCHIVE MEMORY (LEVEL 3) ---\n")
            if isinstance(cold_data, dict) and cold_data.get("ids"):
                for idx, (doc_id, doc, meta) in enumerate(zip(cold_data["ids"], cold_data.get("documents", []), cold_data.get("metadatas", []))):
                    meta = meta or {}
                    f.write(f"[{idx + 1}] ID: {doc_id} | Kind: {meta.get('kind', '')} | Time: {meta.get('time', '')}\n")
                    f.write(
                        f"Affective State: Emotion={meta.get('emotion', '')} | "
                        f"ARO={_read_numeric_field(meta, 'arousal', 0.0):.2f} | "
                        f"VAL={_read_numeric_field(meta, 'valence', 0.0):+.2f} | "
                        f"RPE={_read_numeric_field(meta, 'surprise', 0.0)}\n"
                    )
                    f.write("Metadata JSON: " + json.dumps(meta, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                    f.write(f"Raw Document:\n{doc}\n")
                    if meta.get("review_text"):
                        f.write(
                            f"Current Recollection (interpretation):\n{meta['review_text']}\n"
                            f"Last review: {meta.get('reviewed_at', '')} | Later experience: {meta.get('review_evidence_id', '')}\n"
                        )
                        if meta.get("review_evidence_excerpt"):
                            f.write(f"Evidence excerpt used for this recollection:\n{meta['review_evidence_excerpt']}\n")
                    f.write("-" * 60 + "\n")
            f.write("\n" + "=" * 100 + "\n\n--- PART 4. FACTS AND RUNTIME FILES ---\n")
            for record in state_records:
                f.write(f"\n[{record['name']} · {record['status']}]\n")
                if record.get("error"):
                    f.write(record["error"] + "\n")
                if "text" in record:
                    f.write(record["text"])
                    if not record["text"].endswith("\n"):
                        f.write("\n")
            f.write("\n" + "=" * 100 + "\n\n--- PART 5. LATEST RECORDED SESSION ---\n")
            _write_activity_snapshot(f, activity)
        if export_path.exists():
            raise FileExistsError(export_path)
        temp_path.replace(export_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return export_path


def delete_and_check(collection: Any, ids: list[str]) -> None:
    collection.delete(ids=ids)
    if collection.get(ids=ids, include=[])["ids"]:
        raise RuntimeError("일부 항목이 남았습니다.")


@cache
def _existing_client(path: str) -> Any:
    # 같은 프로세스에서 반복 조회할 때마다 Chroma 연결을 추가하지 않는다.
    import chromadb

    return chromadb.PersistentClient(path=path)


def existing_collection(path: str, name: str) -> Any | None:
    if not Path(path).exists():
        return None
    if not (Path(path) / "chroma.sqlite3").is_file():
        raise ValueError(f"{path}에서 기억 DB를 찾지 못했습니다.")
    return _existing_client(path).get_collection(name=name)


def matching_ideographs(label: str, data: dict) -> list[dict[str, str]]:
    ids = data.get("ids") or []
    documents = data.get("documents") or []
    return [
        {"label": label, "id": doc_id, "document": str(document or "")}
        for doc_id, document in zip(ids, documents, strict=True)
        if CJK_IDEOGRAPH_RE.search(str(document or ""))
    ]


def _read_numeric_field(source: dict[str, Any] | None, key: str, fallback: float = 0.0) -> float:
    if not source:
        return fallback
    return BodyState.coerce_float(source.get(key, fallback), fallback)
