"""연구용 실행 기록. 사건 기억·프롬프트·화면 표시와 별도로 보관합니다."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SESSION_NAME = re.compile(r"\d{8}_\d{6}_\d{6}")
SEGMENT_NAME = re.compile(r"(?:[0-9]{3}|[1-9][0-9]{3,})\.jsonl")


def source_revision(source_root: Path | str | None = None) -> str | None:
    root = Path(source_root) if source_root is not None else Path(__file__).resolve().parent
    # 별도 실행 폴더가 다른 저장소 안에 있더라도 상위 저장소의 커밋을 쓰지 않는다.
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _is_runtime_source(path: Path) -> bool:
    if len(path.parts) == 1:
        return path.suffix == ".py" or path.name == "pyproject.toml" or (
            path.name.startswith("environment") and path.suffix == ".yml"
        )
    return path.parts[0] == "web" and path.suffix in {".py", ".js", ".css", ".html"}


def source_identity(source_root: Path | str | None = None) -> dict[str, Any]:
    """Git 이력과 실제 실행 파일을 함께 식별한다. 사용자 기억·상태는 해시에 넣지 않는다."""
    root = Path(source_root) if source_root is not None else Path(__file__).resolve().parent
    identity: dict[str, Any] = {
        "commit": source_revision(root), "dirty": None, "modified_files": None,
        "source_sha256": None, "source_file_count": 0,
    }
    try:
        paths = [path for path in root.iterdir() if path.is_file() and _is_runtime_source(Path(path.name))]
        web = root / "web"
        if web.is_dir():
            paths.extend(path for path in web.rglob("*") if path.is_file() and _is_runtime_source(path.relative_to(root)))
        digest = hashlib.sha256()
        for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
            file_digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(64 * 1024), b""):
                    file_digest.update(chunk)
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0" + file_digest.digest())
        identity.update(source_sha256=digest.hexdigest(), source_file_count=len(paths))
    except (OSError, UnicodeError) as error:
        identity["source_error"] = str(error)
    if identity["commit"] is None:
        return identity
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all", "--",
             "*.py", "web/*.js", "web/*.css", "web/*.html", "environment*.yml", "pyproject.toml"],
            cwd=root, stderr=subprocess.DEVNULL, timeout=2,
        ).decode("utf-8")
        entries = iter(status.split("\0"))
        changed = set()
        for entry in entries:
            if not entry:
                continue
            names = [entry[3:]]
            if "R" in entry[:2] or "C" in entry[:2]:
                names.append(next(entries, ""))
            changed.update(name for name in names if name and _is_runtime_source(Path(name)))
        identity.update(dirty=bool(changed), modified_files=sorted(changed))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return identity


class ActivityLog:
    """실제 작업만 순서대로 남깁니다. 기록 실패가 Baby의 행동을 바꾸지 않습니다."""

    SEGMENT_BYTES = 8 * 1024 * 1024

    def __init__(self, header: dict[str, Any], directory: Path | str = "activity_logs") -> None:
        self.mode = os.getenv("AGI_ACTIVITY_LOG", "detail").lower()
        if self.mode not in {"off", "summary", "detail"}:
            print("[System] AGI_ACTIVITY_LOG 값은 off, summary, detail 중 하나여야 합니다. summary로 기록합니다.", file=sys.stderr)
            self.mode = "summary"
        self.header = {"schema": 1, "level": self.mode, **header}
        self.directory = Path(directory) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.segment = 0
        self.size = 0
        self.sequence = 0
        self.work = 0
        self.last_state = None
        self.failed = False
        if self.mode != "off":
            self.event("session_start", self.header)

    def event(self, kind: str, value: Any) -> None:
        if self.mode == "off" or self.failed or kind in {"history", "controls", "settings_done"}:
            return
        if kind == "activity" and value == "rest":
            return
        if kind == "state":
            if not isinstance(value, dict) or not isinstance(value.get("body_state"), dict):
                return
            body = value["body_state"]
            # 누적 초가 바뀔 때마다 쓰지 않고, 탭·예약·사고 간격과 한도 도달 여부가 바뀔 때 남긴다.
            room = value.get("playroom", {})
            limit = value.get("settings", {}).get("BROWSER_SECONDS", 0)
            exhausted = bool(limit and room.get("browser_seconds", 0) >= limit)
            state = (body.get("asleep"), body.get("sleep_source"), value.get("eyes_enabled"),
                     value.get("capture_failed"), value.get("vision_unavailable"), value.get("model_choices"),
                     value.get("model_info"), exhausted, room.get("tab_open"), room.get("watch"),
                     room.get("repeat_seconds"), room.get("thought_seconds"))
            if state == self.last_state:
                return
            self.last_state = state
            wake = value.get("wake")
            value = {key: value.get(key) for key in (
                "body_state", "eyes_enabled", "capture_failed", "vision_unavailable", "model_choices",
                "model_info", "arousal", "valence", "mood", "settings", "playroom",
            )}
            if wake:
                value["wake"] = wake
        if kind in {"input", "user", "control"} or (kind == "activity" and value in ("thought", "digest", "cold_review", "observation")):
            self.work += 1
        if kind == "recall" and isinstance(value, dict):
            # 조회 화면용 사본은 저장하지 않는다. 실제 모델 입력은 다음 inference에서 확인한다.
            value = {k: v for k, v in value.items() if k != "matches"}
        if self.mode == "summary" and isinstance(value, dict):
            if kind == "model_request":
                value = {k: v for k, v in value.items() if k != "messages"}
            elif kind == "model_response":
                value = {k: v for k, v in value.items() if k != "message"}
            elif kind in {"emotion_candidates", "emotion_evaluation", "memory_saved", "memory_archived"}:
                # 원문 모드에서는 같은 대화·회상이 여러 번 복사된다. 실행 헤더의 모드 이름은 남긴다.
                value = {k: v for k, v in value.items() if k != "embedding_view"}
            elif kind == "inference":
                value = dict(value)
                memories = value.pop("memories", [])
                value.pop("initial_context", None)
                value.pop("facts", None)
                value.pop("earlier_activity", None)
                value.pop("earlier_experience", None)
                value.pop("recent", None)
                # 앞선 추론에 이미 남긴 속생각은 다시 쓰지 않고, 이번 입력에 포함한 번호만 잇는다.
                if steps := value.pop("recent_steps", None):
                    value["recent_step_indices"] = [
                        i for step in steps for i in range(step["index"], step.get("end_index", step["index"]) + 1)
                    ]
                sources = [
                    item for item in memories
                    if isinstance(item, dict) and item.get("memory_id")
                ] if isinstance(memories, list) else []
                value["memory_ids"] = [item["memory_id"] for item in sources]
                value["memory_storage"] = [item.get("storage") for item in sources]
            elif kind == "digest_result":
                # 원본이 이미 삭제된 뒤에도 요약 로그에는 정리 결과와 ID만 남긴다.
                value = {k: v for k, v in value.items() if k in {
                    "id", "source_ids", "resumed", "scanned", "candidates", "deleted", "changed", "failed", "body",
                }}
            elif kind == "cold_review_done":
                value = {k: v for k, v in value.items() if k not in {
                    "archive_excerpt",
                    "original_text", "original_excerpt", "evidence_excerpt", "evidence_summary",
                    "review_evidence_excerpt", "review_input",
                }}
        elif kind == "digest_result" and isinstance(value, dict) and isinstance(value.get("archive_sources"), list):
            # 사건 전문에 있는 상대의 말·생각·답은 화면에서 읽기 편하게 나눈 사본이다.
            value = dict(value, archive_sources=[
                {k: v for k, v in source.items() if k in {"id", "time", "text"}}
                for source in value["archive_sources"] if isinstance(source, dict)
            ])
        # 검색 원문은 상세 기록의 emotion_candidates에 있어 평가 화면에서 다시 복사하지 않는다.
        # 앱에도 같은 평가를 보내므로 화면에 쓸 원본은 건드리지 않는다.
        if kind in {"inference", "tool_assessment", "thought_assessment"} and isinstance(value, dict):
            wrapped = kind in {"inference", "thought_assessment"}
            assessment = value.get("assessment") if wrapped else value
            if isinstance(assessment, dict):
                recorded = assessment.copy()
                recorded.pop("embedding_view", None)
                if self.mode == "summary":
                    recorded.pop("sources", None)
                value = dict(value, assessment=recorded) if wrapped else recorded
        try:
            self.sequence += 1
            try:
                row = self._encode(kind, value)
            except (TypeError, ValueError, UnicodeError, OverflowError, RecursionError) as error:
                # 예: 비정상 모델 응답의 NaN. 해당 행의 오류만 표시하고 이후 기록은 계속합니다.
                kind, value = "record_error", {"event": kind, "error": type(error).__name__}
                row = self._encode(kind, value)
            if self.size and self.size + len(row) > self.SEGMENT_BYTES:
                self.segment += 1
                self.size = 0
                self._write(self._encode("segment_start", self.header))
                self.sequence += 1
                row = self._encode(kind, value)
            self._write(row)
        except (OSError, TypeError, ValueError, UnicodeError) as error:
            self.failed = True
            print(f"[System / ERROR] 활동 기록을 저장하지 못했습니다. 대화는 계속합니다. {error}", file=sys.stderr)

    def _encode(self, kind: str, value: Any) -> bytes:
        return (json.dumps({
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "sequence": self.sequence, "work": self.work, "kind": kind, "value": value,
        }, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

    def _write(self, row: bytes) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.directory / f"{self.segment:03d}.jsonl"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "ab") as file:
            file.write(row)
        self.size += len(row)
