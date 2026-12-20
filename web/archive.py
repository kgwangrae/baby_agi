"""중지된 실행 폴더에서 실험 상태를 백업하고 선택한 부분만 교체한다."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import datetime
import json
import multiprocessing
import ntpath
from pathlib import Path, PureWindowsPath
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from experiment import checked, controls, saved_settings
from notes import load_notes
from tools import runtime_fields
from web.records import read_object

FILES = {
    "episodes": "memory_db", "emotion": "emotion_db", "facts": "facts.json",
    "context": "recent_context.json", "diary": "diary", "notes": "notes.json", "logs": "activity_logs",
    "runtime": "runtime_state.json",
}
LABELS = {
    "episodes": "사건·장기 기억", "emotion": "정서 기억", "facts": "사실 수첩",
    "context": "최근 대화", "diary": "일기", "notes": "자유 메모", "logs": "활동 기록",
    "runtime": "몸 상태·직전 판단", "settings": "실험 설정",
}
MEMORY = ("episodes", "emotion", "facts", "context", "diary", "notes")
EXPERIMENT = tuple(key for key in LABELS if key != "logs")
SETTING_KEYS = ("settings", "setting_log")
STATE = FILES["runtime"]
LIMIT = 8 * 1024 ** 3
TRANSACTION = Path(".baby-state-change")
MANIFEST = "baby-backup.json"


def groups(scope):
    if scope == "all":
        return tuple(LABELS)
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
        if hasattr(ntpath, "isreserved"):
            reserved = ntpath.isreserved(part)
        else:
            reserved = PureWindowsPath(part).is_reserved()
        if part in ("", ".", "..") or part.endswith((".", " ")) or reserved or any(
            c in '<>:"\\|?*' or ord(c) < 32 for c in part
        ):
            raise ValueError("지원하지 않는 경로가 포함돼 있어요.")
    return parts


def check_local(path):
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError(f"연결된 경로는 사용할 수 없어요. {path}")
    if path.exists() and not (path.is_file() or path.is_dir()):
        raise ValueError(f"일반 파일이나 폴더가 아닙니다. {path}")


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


def backup(destination):
    counts = Counter()
    seen = set()
    total = 0
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, allowZip64=True) as archive:
        for name in FILES.values():
            root = Path(name)
            check_local(root)
            if not root.exists():
                continue
            pending = [root]
            while pending:
                path = pending.pop()
                check_local(path)
                parts = safe_parts(path.as_posix())
                key = "/".join(parts).casefold()
                if key in seen:
                    raise ValueError(f"대소문자만 다른 경로가 있어 ZIP을 만들 수 없어요. {path}")
                seen.add(key)
                if path.is_dir():
                    pending.extend(sorted(path.iterdir(), reverse=True))
                else:
                    total += path.stat().st_size
                if total > LIMIT:
                    raise ValueError("백업할 원본이 8 GiB를 넘습니다.")
                archive.write(path)
                counts[name] += 1
        archive.writestr(MANIFEST, json.dumps({"version": 1, "entries": counts}))
    return "baby-state_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".zip"


def unpack(source, target, names):
    with ZipFile(source) as archive:
        entries = archive.infolist()
        if sum(entry.file_size for entry in entries if entry.filename != MANIFEST) > LIMIT:
            raise ValueError("압축 해제한 자료가 8 GiB를 넘습니다.")
        counts = Counter()
        seen = set()
        for entry in entries:
            parts = safe_parts(entry.filename)
            if entry.filename == MANIFEST:
                continue
            key = "/".join(parts).casefold()
            if key in seen or parts[0] not in FILES.values() or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("중복 경로 또는 지원하지 않는 항목이 있어요.")
            seen.add(key)
            counts[parts[0]] += 1
            if parts[0] not in names:
                continue
            path = target.joinpath(*parts)
            if entry.is_dir():
                path.mkdir(exist_ok=True, parents=True)
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(entry) as inp, path.open("xb") as out:
                    shutil.copyfileobj(inp, out)
        roots = set(counts)
        if MANIFEST in archive.namelist():
            if archive.namelist().count(MANIFEST) != 1 or archive.getinfo(MANIFEST).file_size > 4096:
                raise ValueError("백업 목록을 읽을 수 없어요.")
            manifest = json.loads(archive.read(MANIFEST))
            if manifest != {"version": 1, "entries": dict(counts)}:
                raise ValueError("백업 목록과 내용이 다릅니다.")
        elif not roots or not roots <= {"memory_db", "emotion_db", "facts.json"} or not names <= roots:
            raise ValueError("이전 기억 ZIP은 들어 있는 파트만 개별 복원할 수 있어요.")
        for name in names & roots:
            path = target / name
            if name in ("memory_db", "emotion_db"):
                _check_database(path, name)
            elif name == FILES["notes"]:
                load_notes(path)
            elif name.endswith(".json"):
                value = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(value, list if name == "recent_context.json" else dict):
                    raise ValueError(f"{name}의 형식이 맞지 않습니다.")
                if name == "recent_context.json" and not all(isinstance(turn, dict) for turn in value):
                    raise ValueError("최근 대화에 읽을 수 없는 항목이 있어요. 백업 파일을 확인해 주세요.")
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
        if not isinstance(originals, dict) or not originals or any(
            name not in FILES.values() or type(existed) is not bool for name, existed in originals.items()
        ):
            raise ValueError("상태 복구 목록이 잘못되었습니다. 원본을 보관한 채 중단합니다.")
        if not old_dir.is_dir() or any(originals.get(p.name) is not True for p in old_dir.iterdir()):
            raise ValueError("복구 목록과 원본 폴더가 일치하지 않습니다. 원본을 보존합니다.")
        for name, existed in originals.items():
            old = old_dir / name
            check_local(old)
            check_local(Path(name))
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


def change(scope, source=None):
    selected = groups(scope)
    names = {FILES.get(group, STATE) for group in selected}
    recover()
    for name in names:
        check_local(Path(name))
    TRANSACTION.mkdir(mode=0o700)
    new = TRANSACTION / "new"
    old = TRANSACTION / "old"
    try:
        new.mkdir()
        old.mkdir()
        if source is not None:
            unpack(source, new, names)
        if ("settings" in selected) != ("runtime" in selected):
            path = new / STATE
            current = read_object(STATE)
            incoming = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            settings, other = (incoming, current) if "settings" in selected else (current, incoming)
            merged = {k: v for k, v in other.items() if k not in SETTING_KEYS}
            merged.update({k: settings[k] for k in SETTING_KEYS if k in settings})
            if merged:
                path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
            else:
                path.unlink(missing_ok=True)
        if (new / STATE).exists():
            state = read_object(new / STATE)
            if "settings" in selected:
                _, specs = controls(None, None, None, None, None)
                checked(saved_settings(state.get("settings", {})), specs)
            runtime_fields(state, new / STATE)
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
