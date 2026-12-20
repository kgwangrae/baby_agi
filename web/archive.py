"""중지된 실행 폴더에서 실험 상태를 백업하고 선택한 부분만 교체한다."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import datetime
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from activity_log import SEGMENT_NAME, SESSION_NAME
from custom_tools import CUSTOM_PATH, load_drawer
from experiment import checked, controls, saved_settings
from interaction import speaker_name
from notes import load_notes
from play_browser import COOKIE_PATH, load_cookies
import play_files
from playroom import Playroom
from tools import runtime_fields
from web.records import read_object

FILES = {
    "episodes": "memory_db", "emotion": "emotion_db", "facts": "facts.json",
    "context": "recent_context.json", "diary": "diary", "notes": "notes.json", "logs": "activity_logs",
    "custom": CUSTOM_PATH.name, "runtime": "runtime_state.json",
    "playroom": play_files.ROOT.name, "cookies": COOKIE_PATH.name,
}
LABELS = {
    "episodes": "사건·장기 기억", "emotion": "정서 기억", "facts": "사실 수첩",
    "context": "최근 대화", "diary": "일기", "notes": "자유 메모", "logs": "활동 기록",
    "custom": "자작 도구·서랍 순서", "runtime": "몸 상태·직전 판단", "settings": "실험 설정",
    "playroom": "놀이방 작업 파일", "cookies": "Baby 웹 쿠키",
}
# 같은 파일 안에서 한쪽만 비어 있어도 사라지는 자료를 정확히 알린다. 따로 복원할 수 있는 범위는 아니다.
EMPTY_LABELS = {
    **LABELS, "tool_code": "자작 도구 코드", "drawer_order": "직접 정한 서랍 순서",
    "active_notes": "자유 메모(휴지통 제외)", "discarded_notes": "메모 휴지통",
}
MEMORY = ("episodes", "emotion", "facts", "context", "diary", "notes")
# 원자료나 사이트의 상태까지 되돌리는 일은 명시적으로 선택한 경우에만 한다.
SEPARATE = ("playroom", "cookies")
ALL = tuple(key for key in LABELS if key not in SEPARATE)
EXPERIMENT = tuple(key for key in ALL if key != "logs")
SETTING_KEYS = ("settings", "setting_log")
STATE = FILES["runtime"]
LIMIT = 8 * 1024 ** 3
TRANSACTION = Path(".baby-state-change")
MANIFEST = "baby-backup.json"


def groups(scope):
    if scope == "all":
        return ALL
    if scope == "workspace":
        return (*ALL, "playroom")
    if scope == "experiment":
        return EXPERIMENT
    if scope == "memory":
        return MEMORY
    if scope in LABELS:
        return (scope,)
    raise ValueError("변경할 범위를 선택하세요.")


def safe_parts(name):
    parts = name.rstrip("/").split("/")
    for part in parts:
        # Mac에서 만든 ZIP도 Windows에서 풀 수 있도록 같은 경로 규칙을 적용한다.
        if play_files.windows_reserved(part):
            raise ValueError(f"Windows에서 사용할 수 없는 이름입니다. 파일이나 폴더 이름을 바꿔 주세요. {part}")
        if part in ("", ".", "..") or part.endswith((".", " ")) or any(
            c in '<>:"\\|?*' or ord(c) < 32 for c in part
        ):
            raise ValueError("지원하지 않는 경로가 포함돼 있어요.")
    return parts


def check_local(path):
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError(f"연결된 경로는 사용할 수 없어요. {path}")
    if path.exists() and not (path.is_file() or path.is_dir()):
        raise ValueError(f"일반 파일이나 폴더가 아닙니다. {path}")


def check_component(path: Path, *, work_file: bool = False) -> None:
    """실행 폴더 이름과 무관하게 상태 파일·폴더와 놀이방 작업 파일을 구분한다."""
    check_local(path)
    if not path.exists():
        return
    if path.suffix == ".json" or work_file:
        if not path.is_file():
            raise ValueError(f"파일 자리에 폴더가 있어요. 먼저 다른 곳으로 옮겨 주세요. {path}")
    elif not path.is_dir():
        raise ValueError(f"폴더 자리에 파일이 있어요. 먼저 다른 곳으로 옮겨 주세요. {path}")


def copy_directory(source: Path, target: Path) -> None:
    """실험 사본에 연결된 외부 파일이 섞이지 않도록 복사 전에 각 항목을 확인한다."""
    def check_children(directory, names):
        for name in names:
            check_local(Path(directory) / name)
        return []

    check_local(source)
    shutil.copytree(source, target, ignore=check_children)


def inspect_databases(folders: list[Path], function, *args):
    """Chroma는 조회만 해도 색인을 갱신할 수 있어 시작 전 조회와 입력 한도 점검은 사본에서 한다."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for folder in folders:
            copy_directory(folder, root / folder.name)
        # Windows에서도 연결이 모두 닫힌 뒤에 임시 폴더를 지운다.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            return pool.submit(function, *args, db_root=root).result()


def work_files(root: Path = play_files.ROOT) -> list[Path]:
    """Baby가 볼 수 있는 놀이방의 직속 작업 파일만 모은다."""
    return [root / name for name in play_files.names(root)]


def backup(destination, *, include_cookies: bool = False):
    counts = Counter()
    seen = set()
    total = 0
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, strict_timestamps=False) as archive:
        for name in FILES.values():
            root = Path(name)
            if root == COOKIE_PATH and not include_cookies:
                continue
            check_component(root)
            if root == COOKIE_PATH:
                load_cookies(root)
            if not root.exists():
                if root == play_files.ROOT:
                    # 비어 있던 놀이방과 놀이방을 담지 않은 예전 ZIP을 구분한다.
                    archive.mkdir(name)
                    counts[name] += 1
                elif root == COOKIE_PATH:
                    # 쿠키를 제외한 백업과 첫 방문 전의 빈 상태를 구분한다.
                    total += len(b"[]")
                    if total > LIMIT:
                        raise ValueError("백업할 원본이 8 GiB를 넘습니다.")
                    archive.writestr(name, "[]")
                    counts[name] += 1
                continue
            pending = [root]
            while pending:
                path = pending.pop()
                check_local(path)
                parts = safe_parts(path.as_posix())
                key = play_files.file_key("/".join(parts))
                if key in seen:
                    raise ValueError(f"대소문자나 글자 조합만 다른 경로가 있어요. 이름을 바꾼 뒤 다시 백업하세요. {path}")
                seen.add(key)
                if path.is_dir():
                    items = work_files() if path == play_files.ROOT else sorted(path.iterdir())
                    pending.extend(reversed(items))
                else:
                    info = path.stat()
                    if info.st_nlink > 1 and COOKIE_PATH.is_file() and path.samefile(COOKIE_PATH):
                        raise ValueError(f"웹 쿠키와 연결된 파일이 있어요. 링크를 분리한 뒤 백업하세요. {path}")
                    total += info.st_size
                if total > LIMIT:
                    raise ValueError("백업할 원본이 8 GiB를 넘습니다.")
                archive.write(path)
                counts[name] += 1
        archive.writestr(MANIFEST, json.dumps({"version": 1, "entries": counts}))
    prefix = "baby-state-with-cookies_" if counts[COOKIE_PATH.name] else "baby-state_"
    return prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".zip"


def unpack(source, target, names):
    with ZipFile(source) as archive:
        entries = archive.infolist()
        filenames = archive.namelist()
        if "00_읽는법.txt" in filenames and "01_대화와_판단.jsonl" in filenames:
            raise ValueError("검토용 ZIP은 복원할 수 없어요. ‘전체 ZIP 백업’으로 받은 상태 파일을 선택하세요.")
        if sum(entry.file_size for entry in entries if entry.filename != MANIFEST) > LIMIT:
            raise ValueError("압축 해제한 자료가 8 GiB를 넘습니다.")
        counts = Counter()
        seen = set()
        for entry in entries:
            parts = safe_parts(entry.filename)
            if entry.filename == MANIFEST:
                continue
            key = play_files.file_key("/".join(parts))
            if parts[0] not in FILES.values():
                raise ValueError("Baby의 백업 형식과 다른 ZIP이에요. ‘전체 ZIP 백업’으로 받은 파일을 선택하세요.")
            if key in seen or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("중복된 경로나 연결된 파일이 있어요. 다른 백업 ZIP을 선택하세요.")
            seen.add(key)
            counts[parts[0]] += 1
            if parts[0] not in names:
                continue
            if parts[0] == play_files.ROOT.name:
                folder = entry.is_dir() and len(parts) == 1
                work = not entry.is_dir() and len(parts) == 2 and entry.file_size <= play_files.byte_limit(parts[1])
                if not (folder or work):
                    raise ValueError("놀이방에서 지원하지 않는 파일이나 폴더가 있어요.")
            path = target.joinpath(*parts)
            if entry.is_dir():
                path.mkdir(exist_ok=True, parents=True)
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(entry) as inp, path.open("xb") as out:
                    shutil.copyfileobj(inp, out)
        roots = set(counts)
        if MANIFEST in filenames:
            if filenames.count(MANIFEST) != 1 or archive.getinfo(MANIFEST).file_size > 4096:
                raise ValueError("백업 목록을 읽을 수 없어요.")
            manifest = json.loads(archive.read(MANIFEST))
            if manifest != {"version": 1, "entries": dict(counts)}:
                raise ValueError("백업 목록과 내용이 다릅니다.")
        elif not roots or not roots <= {"memory_db", "emotion_db", "facts.json"}:
            raise ValueError("백업 목록을 찾지 못했어요. ‘전체 ZIP 백업’으로 받은 파일을 선택하세요.")
        elif not names <= roots:
            available = " · ".join(LABELS[key] for key, name in FILES.items() if name in roots)
            raise ValueError(f"이전 기억 ZIP이에요. 복원 범위에서 아래 항목을 하나씩 선택하세요.\n{available}")
        if play_files.ROOT.name in names - roots:
            if names == {play_files.ROOT.name}:
                raise ValueError("이 ZIP에는 놀이방 작업 파일이 없어요. 작업 파일을 포함한 백업을 선택하세요.")
            raise ValueError("이 ZIP에는 놀이방 작업 파일이 없어요. 현재 작업 파일을 유지하고 나머지 상태만 복원하려면 ‘저장 상태 전체’를 선택하세요.")
        if COOKIE_PATH.name in names - roots:
            raise ValueError("이 ZIP에는 웹 쿠키가 없어요. 쿠키를 포함한 백업을 선택하세요.")
        for name in names & roots:
            path = target / name
            if name in ("memory_db", "emotion_db"):
                try:
                    _check_database(path, name)
                except sqlite3.Error as error:
                    raise ValueError(f"백업의 {name}에서 기억을 읽지 못했어요. 다른 백업 ZIP을 선택하세요.") from error
            elif name == FILES["notes"]:
                load_notes(path)
            elif name == FILES["custom"]:
                load_drawer(path)
            elif name == COOKIE_PATH.name:
                load_cookies(path)
                path.chmod(0o600)
            elif name.endswith(".json"):
                value = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(value, list if name == FILES["context"] else dict):
                    raise ValueError(f"{name}의 형식이 맞지 않습니다.")
                try:
                    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
                except ValueError as error:
                    raise ValueError(f"{name}에 저장할 수 없는 문자나 수치가 있습니다.") from error
                if name == FILES["context"]:
                    # 교체한 뒤에야 앱이 발화자 이름을 거부하면 함께 복원한 수첩까지 잃는다.
                    for index, turn in enumerate(value, 1):
                        if not isinstance(turn, dict):
                            raise ValueError("최근 대화에 읽을 수 없는 항목이 있어요. 백업 파일을 확인해 주세요.")
                        if turn.get("speaker"):
                            try:
                                speaker_name(turn["speaker"])
                            except ValueError as error:
                                raise ValueError(f"백업의 최근 대화 {index}번째 항목을 확인해 주세요. {error}") from error
                if name == "facts.json" and not all(isinstance(v, str) for v in value.values()):
                    raise ValueError("사실 수첩의 내용은 문자열이어야 합니다.")
            elif not path.is_dir():
                raise ValueError(f"{name}은 폴더여야 합니다.")


def _check_database(folder: Path, name: str) -> None:
    database = folder / "chroma.sqlite3"
    if not database.is_file():
        raise ValueError(f"{name}에 DB 파일이 없습니다.")
    # 읽기 전용 연결도 WAL의 공유 메모리를 만들 수 있다. 복원할 파일 자체는 건드리지 않는다.
    journals = [folder / (database.name + suffix) for suffix in ("-wal", "-journal")]
    with TemporaryDirectory(dir=folder.parent) as scratch:
        if any(path.exists() for path in journals):
            copy = Path(scratch) / database.name
            shutil.copyfile(database, copy)
            for path in journals:
                if path.is_file():
                    shutil.copyfile(path, copy.with_name(path.name))
            uri = copy.resolve().as_uri() + "?mode=rw"
        else:
            uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError(f"{name}의 DB 무결성을 확인할 수 없습니다.")
            collections = {row[0] for row in db.execute("SELECT name FROM collections")}
            expected = {"hot_episodic", "cold_archive"} if name == "memory_db" else {"emotion_space"}
            if not expected <= collections:
                raise ValueError(f"{name}의 기억 목록이 빠져 있습니다.")


def recover():
    """프로세스가 파일 교체 도중 끝났으면 다음 실행 전에 원래 조합을 되살린다."""
    if not TRANSACTION.exists():
        return
    check_local(TRANSACTION)
    check_local(TRANSACTION / "old")
    journal = TRANSACTION / "originals.json"
    check_local(journal)
    if journal.exists():
        originals = json.loads(journal.read_text(encoding="utf-8"))
        old_dir = TRANSACTION / "old"
        if not isinstance(originals, dict) or not originals or not old_dir.is_dir():
            raise ValueError("상태 복구 목록이 잘못되었습니다. 원본을 보관한 채 중단합니다.")
        for item in old_dir.iterdir():
            check_local(item)
            paths = item.iterdir() if item.name == play_files.ROOT.name else [item]
            if any(originals.get(p.relative_to(old_dir).as_posix()) is not True for p in paths):
                raise ValueError("복구 목록과 원본 폴더가 일치하지 않습니다. 원본을 보존합니다.")
        for name, existed in originals.items():
            parts = safe_parts(name)
            allowed = name in FILES.values() and name != play_files.ROOT.name
            work_file = len(parts) == 2 and parts[0] == play_files.ROOT.name
            if work_file:
                check_local(play_files.ROOT)
                allowed = play_files.byte_limit(parts[1]) >= 0
            if not allowed or type(existed) is not bool:
                raise ValueError("상태 복구 목록이 잘못되었습니다. 원본을 보관한 채 중단합니다.")
            old = old_dir / name
            # 중단 뒤 파일 자리에 생긴 폴더를 통째로 지우지 않도록 교체 전과 같은 검사를 한다.
            check_component(old, work_file=work_file)
            check_component(Path(name), work_file=work_file)
            if existed and not old.exists() and not Path(name).exists():
                raise ValueError(f"{name}의 원본을 찾지 못했습니다. 복구 폴더를 보존합니다.")
        for name, existed in originals.items():
            old = old_dir / name
            live = Path(name)
            if old.exists() or not existed:
                if live.is_dir():
                    shutil.rmtree(live)
                else:
                    live.unlink(missing_ok=True)
                if old.exists():
                    old.replace(live)
    shutil.rmtree(TRANSACTION)


def _work_changes(new: Path, old: Path) -> set[str]:
    """폴더 전체를 바꾸면 백업에서 제외한 원자료까지 사라지므로 지원 파일만 교체한다."""
    current = {path.as_posix() for path in work_files()}
    incoming = {path.relative_to(new).as_posix() for path in work_files(new / play_files.ROOT)}
    for name in incoming - current:
        check_local(Path(name))
        if Path(name).exists():
            raise ValueError(f"놀이방에 교체할 수 없는 같은 이름의 파일이나 폴더가 있어요. {name}")
    for name in current:
        safe_parts(name)
    if incoming:
        play_files.ROOT.mkdir(mode=0o700, exist_ok=True)
    if current:
        (old / play_files.ROOT).mkdir()
    return current | incoming


class EmptyRestore(ValueError):
    """검사한 ZIP에서 비어 있어 현재 자료를 지우게 되는 항목."""

    def __init__(self, sections: list[str]):
        super().__init__("복원하면 비워지는 항목 · " + ", ".join(EMPTY_LABELS[key] for key in sections))
        self.sections = sections


def _has_records(path: Path, *, incoming: bool) -> bool:
    # 원본은 이름이 바뀌거나 손상된 파일도 보호한다. ZIP에서는 앱이 찾는 이름과
    # 경로를 확인한다. 빈 실행 폴더와 Finder 파일은 일기나 활동 기록으로 세지 않는다.
    def failed(error):
        raise error  # 원본을 읽지 못한 경우 비어 있다고 간주하지 않는다.

    for folder, _, files in path.walk(on_error=failed):
        for name in files:
            if name == ".DS_Store":
                continue
            if not incoming:
                return True
            record = folder / name
            if not record.stat().st_size:
                continue
            if path.name == FILES["logs"]:
                if folder.parent == path and SESSION_NAME.fullmatch(folder.name) and SEGMENT_NAME.fullmatch(name):
                    return True
            elif folder == path and re.fullmatch(r"\d{4}-\d{2}-\d{2}_daily_diary\.md", name):
                try:
                    datetime.strptime(name[:10], "%Y-%m-%d")
                except ValueError:
                    continue
                return True
    return False


def _stored_sections(key: str, root: Path | None = None) -> list[str]:
    """복원할 때 실제로 남는 자료를 구분한다. 서랍 순서만으로 자작 도구가 있다고 볼 수 없다."""
    path = (root or Path.cwd()) / FILES.get(key, STATE)
    if not path.exists():
        return []
    if key == "playroom":
        return [key] if work_files(path) else []
    if key in ("diary", "logs"):
        return [key] if _has_records(path, incoming=root is not None) else []
    if path.is_dir():
        return [key] if any(path.iterdir()) else []
    try:
        if key == "custom":
            tools, order = load_drawer(path)
            return [part for part, values in (("tool_code", tools), ("drawer_order", order)) if values]
        if key == "notes":
            discarded = {note["discarded"] for note in load_notes(path).values()}
            return [part for part, flag in (("active_notes", False), ("discarded_notes", True)) if flag in discarded]
        if key == "cookies":
            return [key] if load_cookies(path) else []
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        # 읽지 못하는 원본도 보호하되 정상 백업으로 복원할 수 있게 한다.
        return [key]
    if key == "settings" and isinstance(data, dict):
        data = any(data.get(k) for k in SETTING_KEYS)
    elif key == "runtime" and isinstance(data, dict):
        data = any(k not in SETTING_KEYS for k in data)
    return [key] if data else []


def _check_state(path: Path, *, check_settings: bool) -> None:
    state = read_object(path)
    if check_settings:
        _, specs = controls(None, None, None, None, None)
        # 복원 화면에서는 개별 설정값을 수정할 수 없으므로, 문제가 된 항목과 가능한 조작을 알려 준다.
        for key, value in saved_settings(state.get("settings", {})).items():
            try:
                checked({key: value}, specs)
            except ValueError as error:
                label = specs.get(key, {}).get("label", key)
                raise ValueError(
                    f"백업의 ‘{label}’ 설정을 적용할 수 없어요. 다른 ZIP을 선택하거나 "
                    "실험 설정을 제외하고 필요한 항목만 하나씩 복원하세요."
                ) from error
    runtime_fields(state, Path(STATE))
    try:
        Playroom.load(state.get("playroom", {}))
    except ValueError as error:
        raise ValueError("놀이방 사용량과 관찰 설정을 읽지 못했어요. runtime_state.json을 확인하세요.") from error


def change(scope, source=None, *, confirmed_empty: str | None = None):
    if scope == "workspace" and source is None:
        raise ValueError("저장 상태와 놀이방 작업 파일을 함께 복원할 때만 선택하세요. 초기화는 각각 할 수 있어요.")
    selected = groups(scope)
    names = {FILES.get(group, STATE) for group in selected}
    recover()
    for name in names:
        check_component(Path(name))
    TRANSACTION.mkdir(mode=0o700)
    new = TRANSACTION / "new"
    old = TRANSACTION / "old"
    try:
        new.mkdir()
        old.mkdir()
        if source is not None:
            try:
                unpack(source, new, names)
            except BadZipFile as error:
                raise ValueError("ZIP을 읽을 수 없어요. 전체 ZIP 백업으로 받은 파일인지, 다운로드가 끝났는지 확인하세요.") from error
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError("ZIP 안의 저장 자료를 읽을 수 없어요. 다른 백업 파일을 선택하세요.") from error
        if ("settings" in selected) != ("runtime" in selected):
            path = new / STATE
            try:
                current = read_object(STATE)
            except ValueError as error:
                raise ValueError(
                    "몸 상태와 실험 설정을 함께 저장한 runtime_state.json을 읽지 못했어요. "
                    "선택하지 않은 자료도 사라질 수 있어 중단했어요. 원본을 따로 보관한 뒤 파일을 확인하세요."
                ) from error
            incoming = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            settings, other = (incoming, current) if "settings" in selected else (current, incoming)
            merged = {k: v for k, v in other.items() if k not in SETTING_KEYS}
            merged.update({k: settings[k] for k in SETTING_KEYS if k in settings})
            if merged:
                path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
            else:
                path.unlink(missing_ok=True)
        if (new / STATE).exists():
            _check_state(new / STATE, check_settings="settings" in selected)
        # 복원할 수 있는 상태로 확인한 뒤에만 삭제 여부를 묻는다. 승인 후에도 다시 검사한다.
        if source is not None and confirmed_empty is not None:
            empty = []
            for key in selected:
                incoming = _stored_sections(key, new)
                if key in incoming:
                    continue
                current = _stored_sections(key)
                if current and not incoming:
                    empty.append(key)
                elif key not in current:
                    # 둘 다 같은 파일을 쓰지만 세부 항목 중 한쪽만 사라질 수 있다.
                    empty.extend(part for part in current if part not in incoming)
            if empty and confirmed_empty != ",".join(empty):
                raise EmptyRestore(empty)
        if "playroom" in selected:
            names.remove(play_files.ROOT.name)
            names.update(_work_changes(new, old))
            if not names:
                recover()
                return ""
        originals = {name: Path(name).exists() for name in sorted(names)}
        journal = TRANSACTION / "originals.tmp"
        journal.write_text(json.dumps(originals), encoding="utf-8")
        journal.replace(TRANSACTION / "originals.json")
        for name, existed in originals.items():
            if existed:
                Path(name).replace(old / name)
            if (new / name).exists():
                (new / name).replace(name)
        # 이 시점부터는 새 상태가 완성됐다. 이전 파일 정리 중 종료돼도 되돌리지 않는다.
        (TRANSACTION / "originals.json").unlink()
    except BaseException:
        recover()
        raise
    # 교체는 이미 끝났다. 이전 파일 정리 실패와 원래 상태로 돌아간 실패를 구별한다.
    try:
        recover()
    except OSError:
        return "변경은 반영됐어요. 이전 사본은 다음 복원·초기화나 재실행 때 다시 정리합니다."
    return ""
