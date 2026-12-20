"""웹에서 사용하는 기억 조회와 진단 내보내기."""
from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO
from zipfile import ZIP_DEFLATED, ZipFile

from activity_log import SEGMENT_NAME, SESSION_NAME, source_identity
import custom_tools
from drawer import ALIASES, TOOLS
from tools import excerpt
from web import archive
from web.records import drawer_snapshot

RUNTIME_STATE_PATH = Path("runtime_state.json")

DUMP_DIR = Path("debug_dumps")
ACTIVITY_LOG_DIR = Path("activity_logs")
REVIEW_ACTIVITY_BYTES = 16 * 1024 * 1024
REVIEW_WORKS = 10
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


def export_collections(hot: Any, cold: Any, emotion: Any, *, review: bool = False) -> Path:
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
    return _write_review(tables) if review else write_text_dump(*tables)


def _check_source(path: Path) -> None:
    archive.check_local(path)
    if path.is_file() and path.stat().st_nlink != 1:
        raise ValueError(f"다른 경로와 연결된 파일은 내보낼 수 없어요. {path}")


@contextmanager
def _dump_file(name: str):
    """기록과 기억을 모두 읽은 뒤에만 다운로드할 파일을 남긴다."""
    archive.check_local(DUMP_DIR)
    DUMP_DIR.mkdir(mode=0o700, exist_ok=True)
    export_path = DUMP_DIR / name
    with NamedTemporaryFile(dir=DUMP_DIR, suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        yield temp_path, export_path
        if export_path.exists():
            raise FileExistsError(export_path)
        temp_path.replace(export_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _snapshot_latest_activity() -> dict[str, Any]:
    """최신 저장 세션의 파일 목록과 크기를 먼저 고정해 내보내는 중의 추가 기록을 섞지 않는다."""
    snapshot: dict[str, Any] = {"session": None, "segments": [], "header": {}, "started_at": None, "warnings": []}
    _check_source(ACTIVITY_LOG_DIR)
    if not ACTIVITY_LOG_DIR.exists():
        return snapshot
    sessions = sorted(
        path for path in ACTIVITY_LOG_DIR.iterdir()
        if path.is_dir() and SESSION_NAME.fullmatch(path.name)
    )
    if not sessions:
        return snapshot
    session = sessions[-1]
    _check_source(session)
    # 활동 기록만 읽는다. 폴더 안에서 복사한 JSONL까지 합치면 같은 작업 번호가 두 번 나온다.
    files = list(session.glob("*.jsonl"))
    paths = sorted(
        (path for path in files if SEGMENT_NAME.fullmatch(path.name)),
        key=lambda path: int(path.stem),
    )
    if excluded := len(files) - len(paths):
        snapshot["warnings"].append(
            f"실행 기록 이름(000.jsonl, 001.jsonl 등)과 다른 파일 {excluded}개를 제외했습니다. 이름을 바꿨다면 원본을 확인하세요."
        )
    if any(int(path.stem) != i for i, path in enumerate(paths)):
        snapshot["warnings"].append("실행 기록 파일 번호가 일부 빠졌습니다. 작업 중간에 누락된 기록이 있을 수 있습니다.")
    for path in paths:
        _check_source(path)
    snapshot.update(session=session, segments=[(path, path.stat().st_size) for path in paths])
    if paths:
        with paths[0].open("rb") as source:
            # 손상된 첫 줄이 기록 파일 전체를 메모리에 올리지 않도록 헤더 읽기만 제한한다.
            first_line = source.readline(min(snapshot["segments"][0][1], 1024 * 1024))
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
            _check_source(path)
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
        file.write("이 파일에 포함한 실행 기록과 모델 호출 원문이 없습니다.\n")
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


def _display_score(value: Any) -> str:
    # 원래 수치는 바로 아래의 메타데이터에 남는다. 작은 값이 0처럼 보이지 않도록 유효 숫자로 표시한다.
    return f"{value:.4g}" if type(value) in (int, float) else "기록 없음"


def _memory_state(meta: dict) -> str:
    # 장기 보관할 때 정서 표시는 마지막 기록에서 가져오고 세 수치는 각각 평균을 낸다.
    values = " · ".join(f"{label} {_display_score(meta[key])}" for label, key in (
        ("각성도", "arousal"), ("유쾌도", "valence"), ("놀람", "surprise"),
    ) if meta.get(key) is not None)
    emotion = meta.get("emotion") or "기록 없음"
    if meta.get("kind") == "consolidated":
        return f"마지막 정서 {emotion} | 묶은 기록의 평균 {values or '기록 없음'}"
    return f"정서 {emotion} | {values or '수치 기록 없음'}"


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
    with _dump_file(f"full_agi_text_dump_{timestamp}.txt") as (temp_path, export_path):
        with temp_path.open("w", encoding="utf-8", newline="") as f:
            f.write(f"=== BABY-AGI FULL DATA TEXT DUMP ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
            f.write('PART 5에서 대화 내용이나 작업 번호를 찾으세요. 예를 들어 작업 3은 ‘"work": 3,’으로 검색합니다.\n')
            f.write("복원에는 전체 ZIP 백업을 사용하세요.\n")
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
                for warning in activity["warnings"]:
                    f.write(warning + "\n")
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
                    f.write(f"[{idx + 1}] NODE_ID: {doc_id} | 유쾌도 {_display_score(meta.get('valence'))}\n")
                    f.write("Metadata JSON: " + json.dumps(meta, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                    f.write(f"Raw Text Context:\n{doc}\n")
                    f.write("-" * 60 + "\n")

            f.write("\n" + "=" * 100 + "\n\n")
            f.write("--- PART 2. HOT EPISODIC MEMORY (LEVEL 3) ---\n")
            f.write("비교할 예측이 없어도 놀람(surprise)은 0으로 저장됩니다. "
                    "PART 5에 해당 평가가 있다면 입력(assessment)이나 도구 결과(tool_assessment)의 error를 보세요.\n"
                    "예측 오차를 계산하지 않으면 null, 계산한 차이가 없으면 0입니다.\n")
            if isinstance(hot_data, dict) and hot_data.get("ids"):
                for idx, (doc_id, doc, meta) in enumerate(zip(hot_data["ids"], hot_data.get("documents", []), hot_data.get("metadatas", []))):
                    meta = meta or {}
                    f.write(f"[{idx + 1}] ID: {doc_id} | Kind: {meta.get('kind', '')} | Time: {meta.get('time', '')}\n")
                    f.write(_memory_state(meta) + "\n")
                    f.write("Metadata JSON: " + json.dumps(meta, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                    f.write(f"Raw Document:\n{doc}\n")
                    f.write("-" * 60 + "\n")

            f.write("\n" + "=" * 100 + "\n\n")
            f.write("--- PART 3. COLD ARCHIVE MEMORY (LEVEL 3) ---\n")
            if isinstance(cold_data, dict) and cold_data.get("ids"):
                for idx, (doc_id, doc, meta) in enumerate(zip(cold_data["ids"], cold_data.get("documents", []), cold_data.get("metadatas", []))):
                    meta = meta or {}
                    f.write(f"[{idx + 1}] ID: {doc_id} | Kind: {meta.get('kind', '')} | Time: {meta.get('time', '')}\n")
                    f.write(_memory_state(meta) + "\n")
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
    return export_path


def _python_receipts(usage: Any) -> str:
    """코드가 출력한 문장이 저장 내역으로 오인되지 않게 실제 처리 결과를 요약한다."""
    calls = usage.get("python_io") if isinstance(usage, dict) else None
    if not isinstance(calls, list):
        return ""
    saved, missed = [], []
    for call in calls:
        if not isinstance(call, dict):
            continue
        if call.get("name") == "write_file" and call.get("status") == "success":
            saved.append(call.get("file"))
        elif call.get("status") in ("blocked", "error"):
            missed.append(call.get("file") or call.get("host"))
    summary = []
    for items, label in ((saved, f"파일 {len(saved)}개 저장"), (missed, f"처리하지 못한 요청 {len(missed)}건")):
        if items:
            if len(items) == 1 and isinstance(items[0], str):
                label += f"({excerpt(items[0], 24)})"
            summary.append(label)
    return " · ".join(summary)


def _review_step(group: dict, kind: str, value: Any, sequence: int) -> None:
    """첫 파일에서 찾아볼 작업을 고를 수 있도록 발화와 실제 결과만 짧게 잇는다."""
    data = value if isinstance(value, dict) else {}
    if kind == "inference":
        # 추론 도중 새 말이 들어와도 시작할 때의 선택 범위는 달라지지 않는다. 실패한 응답은 구별한다.
        group["last_inference_ok"] = data.get("status") == "ok"
        if data.get("retry_of"):
            group["retry"] = f"추론 {data['retry_of']} 실패 후 {data.get('index', '?')}에서 재시도"
        if "facts" in data:
            group["topics"].add("changed_facts")
    if kind == "activity":
        group["activity"] = "scheduled" if value == "observation" else str(value)
        return
    if kind == "inference" and "recent_limit" in data:
        group["topics"].add("recent_limit")
        if "recent_used" in data:
            group["topics"].add("recent_used")
            if data.get("omitted_recent"):
                group["topics"].add("omitted_recent")
            if data["recent_limit"] == 0 and (data.get("recent_steps") or data.get("recent_step_indices")):
                group["topics"].add("recent_zero")
    if kind in {"memory_archived", "digest_result"}:
        # 보관 직후에 로그가 끊겨도 완료된 이동은 확인할 수 있다. 정리 결과가 있으면 그쪽을 안내한다.
        group["digest"] = sequence, data
        if data.get("id"):
            group["topics"].add("archived")
            group["topics"].update(k for k in ("archive_text", "archive_excerpt", "archive_sources") if data.get(k))
        return
    if kind == "cycle_start":
        # 생각할 차례가 와도 실제로는 꿈·회상·바뀐 장면으로 판단을 시작할 수 있다.
        origin = data.get("origin")
        if origin in ("dream", "recall", "observation") and group.get("activity") != "scheduled":
            group["activity"] = origin
        return
    wake = data.get("wake") if kind == "state" else data.get("sleep") if kind == "session_end" else None
    body = data.get("body_state" if kind == "state" else "body")
    if isinstance(wake, dict) and isinstance(body, dict):
        group["topics"].add("wake")
        how = "직접 깨움" if wake.get("source") == "manual" else "자동 기상"
        if kind == "session_end":
            how = "수면 중 종료"
        line = (f"{how} · 피로 {body.get('fatigue')} · 몸의 각성 {body.get('arousal')} · "
                f"실제 휴식 {wake.get('idle_seconds')}초 · 배속 반영 {wake.get('recovery_seconds')}초")
        if "fatigue_recovered" in wake:
            line += (f"\n  피로 변화 · 시작 {wake.get('start_fatigue')} − 회복 {wake['fatigue_recovered']} "
                     f"+ 활동 {wake.get('fatigue_added')}")
        last = wake.get("last_activity")
        if isinstance(last, dict):
            origin = "꿈" if last.get("origin") == "dream" else "대화"
            line += (f"\n  마지막 {origin} 전후의 각성 {last.get('arousal_before')} → {last.get('arousal_after')}"
                     f" · 이후 휴식 {last.get('rest_since')}초(배속 반영)")
        group["flow"].append(f"#{sequence}  " + line)
        return
    elif kind == "input" and data:
        channel = {"app": "직접 입력", "room": "같은 기기", "direct": "기기 간 연결"}.get(str(data.get("channel")), "받은 말")
        speaker = f" · {data['speaker']}" if data.get("speaker") else ""
        line = f"{channel}{speaker} · {data.get('text', '')}"
    elif kind in {"input", "control", "screen", "error"}:
        label = {"input": "받은 말", "control": "앱 조작", "screen": "본 장면", "error": "오류"}[kind]
        line = f"{label} · {value}"
    elif kind == "scheduled_observation":
        target = {"browser": "브라우저", "screen": "모니터", "file": "파일"}.get(str(data.get("target")), "관찰")
        status = {"same_summary": "요약 같음", "new_summary": "새 요약", "stopped": "관찰 중단"}
        view = data.get("same_frame")
        frame = ("이미지 같음 · " if view else "이미지 바뀜 · ") if isinstance(view, bool) else ""
        line = f"{target} · {frame}{status.get(str(data.get('status')), '결과 미확인')}"
    elif kind == "delivery" and isinstance(data.get("explicit"), bool):
        # 이어지는 발화에 수신자와 실제 전송 결과가 이미 표시된다.
        group["choice"] = " (수신자 직접 지정)" if data["explicit"] else " (수신자 생략)"
        return
    elif kind == "baby":
        separator = " " if str(value).startswith("→ ") else " · "
        line = f"Baby{group.pop('choice', '')}{separator}{value}"
    elif kind == "recall":
        states = {"ok": "완료", "empty": "결과 없음", "partial": "일부 실패", "error": "실패",
                  "blocked": "미실행", "invalid": "잘못된 요청"}
        status = states.get(str(data.get("status")), "결과 미확인")
        ids = data.get("source_ids")
        count = f" {len(ids)}건" if isinstance(ids, list) and ids else ""
        cached = " · 앞선 결과 재사용" if data.get("cached") else ""
        line = f"기억 추가 조회 · {status}{count}{cached} · {data.get('query', '')}"
    elif kind == "inference" and data.get("drawer_input") and data.get("status") == "ok":
        # 결과가 생긴 뒤 새 말이 들어오거나 추론이 실패할 수 있다. 정상 응답이 남은 입력만 잇는다.
        row = group.pop("drawer_row", None)
        if row is not None:
            flow = group["flow"]
            repeats = data.get("drawer_repeats")
            module = data.get("python_importable")
            if type(repeats) is int and repeats > 1:
                # 같은 조회가 설명서·실행을 요약 밖으로 밀어내지 않게 한다. 02에는 모든 요청이 남는다.
                if row and group.get("last_drawer") == (row - 1, module):
                    flow.pop(row - 1)
                    row -= 1
                flow[row] += f" · 같은 요청과 결과 {repeats}회 연속"
            group["last_drawer"] = row, module
            flow[row] += f" → 추론 {data.get('index', '?')}에 입력"
            sleep = {"manual": "직접 재워서 도구 사용 중지", "rest": "수면 중 여력이 부족해 도구 사용 중지",
                     "calculator": "수면 중 계산기만 가능"}.get(str(data.get("sleep_tools")))
            if sleep:
                flow[row] += " · " + sleep
            if isinstance(module, bool):
                flow[row] += " · 파이썬 모듈 " + ("불러옴" if module else "불러오기 실패")
        return
    elif kind in {"tool", "previous_tool"}:
        name, status = str(data.get("name", "")), str(data.get("status", ""))
        label = TOOLS[name].label if name in TOOLS else "도구 서랍" if name == "drawer" else name
        outcome = {"success": "완료", "error": "실패", "blocked": "미실행", "unknown": "결과 미확인"}
        result = data.get("result", "")
        if name == "browser" and isinstance(data.get("usage"), dict):
            result = data["usage"].get("setup_hint") or result
        args = data.get("args")
        if name == "calculate_math" and status == "success":
            expression = args.get("expression") if isinstance(args, dict) else args
            if expression:
                result = f"{expression} → {result}"
        if name == "python":
            if receipts := _python_receipts(data.get("usage")):
                result = receipts if status == "success" else f"{receipts} · 원인은 02에서 확인"
            elif kind == "previous_tool":
                # 넘겨받은 결과에는 파일별 처리 내역이 없어 코드의 출력만으로 저장 여부를 알 수 없다.
                result = "상세 내용은 02에서 확인"
            elif status == "success" and isinstance(result, str) and "stdout:\n" in result:
                result = "코드 출력 · " + result.partition("stdout:\n")[-1]
        line = f"{label} · {outcome.get(status, status)} · {result}"
        if name == "drawer" and status == "success" and isinstance(args, dict):
            if tool := str(args.get("id") or ""):
                manual = TOOLS.get(ALIASES.get(tool, tool))
                lookup = f"{manual.label if manual else tool} 설명서 조회"
            elif query := args.get("query"):
                lookup = f"‘{query}’ 검색"
            else:
                lookup = "목록 조회"
            line = f"{label} · {lookup} 완료"
            group["drawer_row"] = len(group["flow"])
        if kind == "previous_tool":
            line = "이전 작업에서 넘겨받은 결과 · " + line
    elif kind == "finish":
        reason = str(data.get("interruption") or data.get("reason", ""))
        reasons = {"answered": "꿈속 발화" if data.get("dream_response") else "답변 완료",
                   "quiet": "추가 발화 없이 마침", "input": "새 말이 들어와 중단",
                   "cancel": "사용자 중단", "control": "앱 조작", "closed": "종료 요청", "budget": "실행 한도",
                   "time_limit": "시간 한도", "timeout": "응답 지연", "rest": "휴식", "error": "응답 오류",
                   "after_tool": "도구 처리 후 중단", "state_error": "상태 저장 실패",
                   "token_repeat": "응답 생성 중 반복", "overloaded": "서버 일시 오류",
                   "invalid": "응답 형식 오류", "truncated": "응답 잘림"}
        limit = data.get("finish_only_reason") if group.get("last_inference_ok") else None
        outcome = "다음 말 대기" if reason == limit == "input" else reasons.get(reason, reason)
        line = f"추론 {data.get('calls', '?')}회 · {outcome}"
        if group.get("retry"):
            line += " · " + group["retry"]
        if limit == "input":
            line += " · 초안만 가능"
        elif limit:
            why = {"budget": "호출·토큰 한도", "rest": "여력 부족", "control": "앱 조작 대기",
                   "after_tool": "도구 처리 후 중단"}
            line += f" · 마지막 추론은 마무리만 가능({why.get(str(limit), limit)})"
    else:
        return
    group["flow"].append(f"#{sequence}  " + excerpt(" ".join(line.split()), 96, marker=" … "))


def _digest_overview(group: dict, cold: dict | None) -> list[str]:
    """정리 당시의 결과와 내보낼 때의 장기기억을 구분한다. 모델 응답만으로 보관을 판단하지 않는다."""
    if "digest" not in group:
        return ["기억 정리 · 결과 기록 없음"]
    sequence, data = group["digest"]
    parts = ["기억 정리"]
    if type(data.get("scanned")) is int:
        parts.append(f"{data['scanned']}건 확인")
    key = data.get("id")
    ids = data.get("source_ids")
    if not key and data.get("candidates"):
        parts.append(f"보관 후보 {data['candidates']}건")
    if data.get("failed"):
        parts.append("정리 중 오류")
    elif data.get("resumed"):
        parts.append("중단된 보관 마무리")
    elif key and isinstance(ids, list) and ids:
        parts.append(f"{len(ids)}건을 1건으로 요약" if len(ids) > 1 else "1건을 그대로 보관")
    elif key:
        parts.append("장기 보관 완료")
    else:
        parts.append("보관 후보 없음" if data.get("candidates") == 0 else "새로 보관한 기억 없음")
    if data.get("deleted"):
        parts.append(f"{data['deleted']}건 삭제")
    line = " · ".join(parts) + f" → 01 #{sequence}"
    if key:
        text = data.get("archive_text")
        if not text:
            line += " (발췌만 남음)" if data.get("archive_excerpt") else " (당시 본문 없음)"
        if cold is None:
            line += " · 09 없음"
        elif key not in cold["ids"]:
            line += " · 09에 같은 ID 없음"
        else:
            index = cold["ids"].index(key)
            line += f" · 09의 {index + 1}행"
            if text and text != cold["documents"][index]:
                line += " (보관 당시와 내용이 다름)"
    if request := group.get("digest_input"):
        return [line, f"  요약 입력 → 같은 실행의 텍스트 파일 PART 5 #{request}"]
    return [line]


def _review_activity(bundle: ZipFile, snapshot: dict, guide: list[str], cold: dict | None) -> tuple[list[str], set[str]]:
    """원래 작업 번호를 두 파일에 보존한다. 반복되는 모델 요청·응답 원문은 TXT에서 확인한다."""
    tool_events = {"tool", "previous_tool", "tool_assessment", "vision_attempt", "scheduled_observation", "screen"}
    decisions = {
        "activity", "input", "control", "cycle_start", "seed", "inference", "recall", "thought_assessment",
        "delivery", "baby", "quiet", "finish", "stopped", "cycle_end", "state", "settings_changed",
        "model_selection", "model_runtime", "model_error", "memory_retrieval", "recall_seed_candidates",
        "memory_saved", "memory_archived", "memory_forgotten", "emotion_saved",
        "digest_result", "cold_review_done", "notice", "error", "record_error", "retrieval_error", "session_end",
    }
    groups = deque(maxlen=REVIEW_WORKS)
    total = sum(size for _, size in snapshot["segments"])
    skip = max(0, total - REVIEW_ACTIVITY_BYTES)
    if skip:
        guide.append(f"긴 기록에서 앞의 {skip:,}바이트를 생략했습니다. 첫 작업은 일부만 남았을 수 있습니다.")
    bad = 0
    ended = False
    digest_input = None
    for path, size in snapshot["segments"]:
        if skip >= size:
            skip -= size
            continue
        with path.open("rb") as source:
            if skip:
                # 일부만 남은 첫 행은 내보내지 않는다. 정확히 행 경계라면 첫 행을 살린다.
                source.seek(skip - 1)
                if source.read(1) != b"\n":
                    source.readline(size - skip)
                skip = 0
            while source.tell() < size:
                line = source.readline(size - source.tell())
                if not line:
                    raise OSError(f"내보내는 중 실행 기록이 줄어들었습니다. {path.name}")
                try:
                    row = json.loads(line.decode("utf-8"))
                    if not isinstance(row, dict) or not line.endswith(b"\n") or "value" not in row:
                        raise ValueError
                    work, kind = row["work"], row["kind"]
                    if (type(work) is not int or not isinstance(kind, str)
                            or type(row["sequence"]) is not int or not isinstance(row["time"], str)):
                        raise ValueError
                except (KeyError, ValueError, RecursionError):
                    bad += 1
                    continue
                data = row["value"] if isinstance(row["value"], dict) else {}
                if kind == "model_request" and data.get("purpose") == "consolidation":
                    # 요약 수준 로그에는 요청 본문이 없다. 실제 입력이 있는 경우에만 TXT의 순번을 연결한다.
                    messages = data.get("messages")
                    if isinstance(messages, list) and any(
                        isinstance(m, dict) and m.get("role") == "user" and m.get("content") for m in messages
                    ):
                        digest_input = work, row["sequence"]
                if kind not in decisions and kind not in tool_events:
                    continue
                if kind in {"memory_saved", "memory_archived"}:
                    # 현재 기억과 연결할 ID는 남기되 검색에 쓴 원문까지 복사하지 않는다.
                    if data.pop("embedding_view", None) is not None:
                        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                if not groups or groups[-1]["work"] != work:
                    groups.append(dict(work=work, time=row["time"][:19].replace("T", " "), flow=[],
                                       decisions=bytearray(), tools=bytearray(), topics=set()))
                groups[-1]["topics"].add(kind)
                if digest_input and digest_input[0] == work:
                    groups[-1]["digest_input"] = digest_input[1]
                if kind in {"tool", "previous_tool"} and isinstance(row["value"], dict):
                    groups[-1]["topics"].add("tool:" + str(row["value"].get("name")))
                groups[-1]["tools" if kind in tool_events else "decisions"].extend(line)
                _review_step(groups[-1], kind, row["value"], row["sequence"])
                ended = kind == "session_end"
    if groups:
        first, last = groups[0]["work"], groups[-1]["work"]
        guide.append(f"포함한 작업 번호 {first}" + (f"~{last}" if first != last else "")
                     + (" · 0번은 실행 준비 기록입니다." if first == 0 else ""))
        if first > 1:
            guide.append("앞선 작업의 설정 변경은 이 범위에서 빠집니다. 11의 설정은 실행을 시작했을 때의 값입니다.")
        if not ended:
            hint = " 마지막 판단이 끝났는지는 01의 cycle_end에서 확인하세요." if "cycle_start" in groups[-1]["topics"] else ""
            guide.append("앱 종료 기록이 없습니다." + hint)
    else:
        guide.append("이 범위에 저장된 대화·판단·도구 기록이 없습니다.")
    if bad:
        guide.append(f"작성 중이거나 형식이 잘못된 기록 {bad}행을 건너뛰었습니다.")
    bundle.writestr("01_대화와_판단.jsonl", b"".join(group["decisions"] for group in groups))
    bundle.writestr("02_도구와_관찰.jsonl", b"".join(group["tools"] for group in groups))
    overview = []
    labels = {"thought": "자율 사고", "scheduled": "예약 관찰", "observation": "관찰",
              "dream": "꿈", "recall": "회상", "cold_review": "장기기억 재정리"}
    for group in groups:
        steps = group["flow"]
        if "digest" in group or group.get("activity") == "digest":
            steps = [*_digest_overview(group, cold), *steps]
        elif activity := group.get("activity"):
            steps = [labels.get(activity, activity), *steps]
        if steps:
            overview.extend(["", f"[작업 {group['work']} · {group['time']}]"])
            if len(steps) > 6:
                steps = [*steps[:2], f"… 중간 기록 {len(steps) - 5}건 생략 …", *steps[-3:]]
            overview.extend(steps)
    return overview, set().union(*(group["topics"] for group in groups))


def _write_review(tables: list) -> Path:
    """짧은 행동 기록과 현재 저장 자료를 구분하고, 실행 가능한 파일을 만들지 않는다."""
    now = datetime.now().astimezone()
    activity = _snapshot_latest_activity()
    records = _snapshot_diagnostic_state()
    _check_source(custom_tools.CUSTOM_PATH)
    files = archive.work_files()
    if (not any(tables) and not activity["session"] and not files and not custom_tools.CUSTOM_PATH.exists()
            and all(record["status"] == "없음" for record in records)):
        raise ValueError("아직 검토할 기억·실행 기록·작업물이 없어요.")
    guide = [
        "검토용 ZIP입니다. 복원에는 전체 ZIP 백업으로 받은 상태 ZIP을 사용하세요.",
        "공유 전 개인 대화·화면·도구에 입력한 내용과 결과·자작 코드를 확인하세요.",
        "",
        f"가장 최근 저장된 실행 {activity['session'].name if activity['session'] else '없음'}"
        f" · 기록 수준 {activity['header'].get('level', '확인 불가')}",
        *activity["warnings"],
    ]
    if activity["segments"]:
        guide.append(f"실행 기록의 끝 {REVIEW_ACTIVITY_BYTES // 1024**2} MiB에서 최근 {REVIEW_WORKS}개 작업까지 추렸습니다.")
    if activity.get("header_error"):
        guide.append("실행 정보 읽기 오류 · " + activity["header_error"])
    if os.getenv("AGI_ACTIVITY_LOG", "detail").lower() == "off":
        guide.append("지금은 활동 기록을 꺼 두었습니다. 마지막으로 기록한 실행은 이전 실행일 수 있습니다.")
    name = f"baby_review_{now:%Y%m%d_%H%M%S_%f}.zip"
    with _dump_file(name) as (temp, output), ZipFile(temp, "w", ZIP_DEFLATED) as bundle:
        overview, topics = _review_activity(bundle, activity, guide, tables[1])
        if overview:
            guide.extend([
                "", "아래에서 작업을 골라 01(대화와 판단)과 02(도구와 관찰)에서 같은 작업 번호(work)를 찾으세요.",
                '기록 순서가 #17이면 ‘"sequence": 17,’을 검색하세요. 같은 실행의 텍스트 파일에서도 같은 번호를 씁니다.',
                *overview,
                "", "[작업별로 확인할 항목]",
                "JSONL은 한 줄이 한 건입니다. 모델 요청·응답 원문은 상세 기록으로 실행한 뒤 텍스트 파일에서 확인하세요.",
            ])
            if "wake" in topics:
                guide.extend([
                    "- 수면 · 01의 wake는 기상 직후, session_end의 sleep은 수면 중 앱을 종료한 시점의 기록입니다.",
                    "  마지막 꿈이나 대화 전후에 각성이 얼마나 바뀌었는지 last_activity에서 확인하세요.",
                    "  자동 기상은 판정 당시 수면 압력(pressure_before_waking)이 0보다 작을 때 일어납니다.",
                    "  경과 시간(elapsed_seconds) 중 실제로 쉰 시간(idle_seconds)에만 배속을 적용합니다.",
                    "  회복에 반영한 시간은 recovery_seconds입니다. 앱을 다시 열었다면(resumed) 그 뒤부터 계산합니다.",
                ])
            if "scheduled_observation" in topics:
                guide.append("- 예약 관찰 · 02에서 확인한 장면 중 각 추론에 새로 보낸 요약은 01의 observed에서 확인하세요.")
            if "recent_limit" in topics:
                guide.extend([
                    "- 최근 대화 · 05는 내보낼 때 저장된 문답입니다. 01에서 추론별로 보낸 문답 수(recent_count)를 보세요.",
                    "  최근 기록 한도(recent_limit)는 이번 작업의 앞선 단계와 이전 활동, 문답이 함께 씁니다.",
                ])
                if "recent_used" in topics:
                    guide.append("  recent_used는 한도에서 사용한 건수입니다. 같은 판단의 대화와 활동은 한 건으로 셉니다.")
                if "omitted_recent" in topics:
                    guide.append("  이번 추론에서 제외한 문답(omitted_recent)은 시작 화면의 번호로 표시합니다.")
                if "recent_zero" in topics:
                    guide.append("  한도가 0건이어도 방금 한 말이나 새로 받은 결과는 이번 입력에 포함될 수 있습니다.")
            if "changed_facts" in topics:
                guide.append("- 사실 수첩 · 07은 내보낼 때의 수첩입니다. 01에서 첫 추론의 initial_context.facts와 이후 내용이 바뀐 추론의 facts를 대조하세요.")
            if "delivery" in topics:
                guide.extend([
                    "- 수신자(delivery) · explicit은 직접 지정 여부입니다(null은 형식 불명).",
                    "  queued는 수신함 도착(true)·앱에만 표시(false)·접수 미확인(null)을 구분합니다.",
                ])
            if topics & {"tool", "previous_tool"}:
                guide.append("- 도구(tool) · 02에서 요청 인자(args)·처리 결과(status, result)·사용량(usage)을 보세요.")
            if topics & {"tool:browser", "tool:python"}:
                guide.append("  web_requests는 서버에 GET 전송을 시도한 횟수입니다.")
            if "tool:python" in topics:
                guide.append("  저장이 거절돼도 코드는 끝까지 실행될 수 있습니다. 코드 출력(stdout)과 실제 처리 내역(usage.python_io)을 대조하세요.")
            if "tool:drawer" in topics:
                guide.extend([
                    "- 서랍 · 목록·검색·설명서 조회만으로는 해당 도구가 실행되지 않습니다. 02에서 그 도구 이름으로 요청한 기록을 찾으세요.",
                    "  조회 뒤 01에서 추론(inference)의 정상 응답(status가 ok)과 앱이 보낸 안내(decision_hint)를 확인하세요.",
                    "  drawer_items는 그때 입력에 들어간 도구 이름입니다. ‘마무리만 가능’한 단계에서는 새 도구를 실행할 수 없습니다.",
                ])
            if "recall" in topics:
                guide.extend([
                    "- 기억 추가 조회 · 01에서 조회 결과(recall의 source_ids)와 같은 작업의 다음 추론(inference)을 대조하세요.",
                    "  상세 기록은 memories에서 보낸 내용을, 요약 기록은 memory_ids에서 ID를 확인하세요.",
                    "  다음 추론이 없으면 이 작업에서 조회 결과가 모델에 전달됐는지 확인할 수 없습니다.",
                ])
            if topics & {"memory_saved", "emotion_saved", "memory_archived", "memory_forgotten"}:
                guide.append("- 기억 · 01의 저장(memory_saved, emotion_saved)·장기 보관(memory_archived)·삭제(memory_forgotten) ID를 08~10과 대조하세요.")
            if "archived" in topics:
                guide.append("- 기억 정리 · 01은 보관 당시의 기록이고 09는 내보낼 때의 장기 보관 기억입니다.")
                if "archive_text" in topics:
                    guide.append("  01의 digest_result에서 보관한 내용(archive_text)을 읽으세요.")
                if "archive_excerpt" in topics:
                    guide.append("  발췌(archive_excerpt)만 있는 기록에서는 보관한 내용을 모두 확인하기 어렵습니다.")
                if "archive_sources" in topics:
                    guide.append("  함께 요약한 사건(archive_sources)은 모델에 보낸 순서입니다. source_ids 순서와 다를 수 있습니다.")
                guide.append("  08은 현재 사건 기억입니다. 요약이 끝난 원본은 남아 있지 않을 수 있습니다.")
        guide.extend([
            "", "[내보낼 때의 상태]",
            f"03~10은 내보낼 때({now.isoformat(timespec='seconds')}) 읽은 자료입니다. 실행 당시와 다를 수 있습니다.",
            "04는 백업할 수 있는 놀이방 파일의 목록입니다. 웹 쿠키 파일, 일기·메모 원본과 DB 파일은 제외했습니다.",
        ])
        state_files = {
            "recent_context.json": "05_최근_대화.json", RUNTIME_STATE_PATH.name: "06_몸_상태와_실험_설정.json",
            "facts.json": "07_사실_수첩.json",
        }
        settings = None
        for record in records:
            filename = state_files[record["name"]]
            if record["status"] != "읽음":
                guide.append(f"{filename} 생략 · {record['status'].split(' · ')[0]}")
                continue
            bundle.writestr(filename, record["text"])
            if record["name"] == RUNTIME_STATE_PATH.name:
                runtime = json.loads(record["text"])
                settings = runtime.get("settings") if isinstance(runtime, dict) else None
        try:
            tools, names, _ = drawer_snapshot(settings)
        except (OSError, ValueError) as error:
            guide.append(f"03 자작 도구와 서랍 생략 · {error}")
        else:
            lines = ["현재 서랍 순서", " → ".join(names), "", f"자작 도구 {len(tools)}개"]
            for key in names:
                if key not in tools:
                    continue
                code = tools[key]
                lines.extend(["", f"[{key} · {custom_tools.version(code)}]", code])
            bundle.writestr("03_자작_도구와_서랍.txt", "\n".join(lines))
        inventory = [{"name": path.name, "bytes": path.stat().st_size} for path in files]
        bundle.writestr("04_놀이방_파일_목록.json", json.dumps(inventory, ensure_ascii=False, indent=2))
        names = ("08_사건_기억.jsonl", "09_장기_보관_기억.jsonl", "10_정서_기억.jsonl")
        for filename, table in zip(names, tables, strict=True):
            if table is None:
                guide.append(f"{filename} 생략 · DB 없음")
                continue
            guide.append(f"{filename} · {len(table['ids']):,}건")
            with bundle.open(filename, "w", force_zip64=True) as target:
                for key, doc, meta in zip(table["ids"], table["documents"] or [], table["metadatas"] or [], strict=True):
                    item = {"id": key, "document": doc, "metadata": meta}
                    target.write((json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        source = {"export": source_identity(), "started_at": activity["started_at"], "session": activity["header"]}
        bundle.writestr("11_실행과_내보내기_정보.json", json.dumps(source, ensure_ascii=False, indent=2))
        bundle.writestr("00_읽는법.txt", "\n".join(guide) + "\n")
    return output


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
