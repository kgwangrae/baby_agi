"""실험 사본에서 파트 경계와 복원 실패 후의 원본을 확인한다."""

from contextlib import chdir, closing, redirect_stderr
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import memory_lab
import play_files
from web import archive
from web.session import Session


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        for key, name in archive.FILES.items():
            path = Path(name)
            if key in ("episodes", "emotion"):
                path.mkdir()
                db = sqlite3.connect(path / "chroma.sqlite3")
                db.execute("CREATE TABLE collections(name text)")
                names = ["emotion_space"] if key == "emotion" else ["hot_episodic", "cold_archive"]
                db.executemany("INSERT INTO collections VALUES(?)", [(n,) for n in names])
                db.commit()
                db.close()
            elif name.endswith(".json"):
                value = [{"dad": "질문", "baby": "답"}] if key == "context" else {"기록": "엄마"}
                if key == "custom":
                    value = {"count_rows": "print(len(data.splitlines()))"}
                if key == "cookies":
                    value = [["example.org", "/", "lang", "ko", 2100000000]]
                if key == "notes":
                    stamp = "2026-12-16 09:00:00"
                    value = {"n1234567890": dict(text="단서", title="", group="놀이", created=stamp,
                                                 updated=stamp, discarded=False)}
                if key == "runtime":
                    value = {"body_state": {"fatigue": 0.8}, "settings": {"SLEEP_SPEED": 5}, "setting_log": [],
                             "playroom": {"public_web": True, "written_bytes": 3},
                             "pending_writes": {"write-key": "diary: unknown"},
                             "previous_expected_emotions": {"JOY": 0.2, "SAD": 0, "ANG": 0}}
                path.write_text(json.dumps(value), encoding="utf-8")
            else:
                record = path / {"diary": "2026-12-16_daily_diary.md",
                                 "logs": "20261216_090000_000000/000.jsonl"}.get(key, "기록.txt")
                record.parent.mkdir(parents=True)
                record.write_text(key, encoding="utf-8")
        self.baseline = self.files()
        self.zip = BytesIO()
        archive.backup(self.zip, include_cookies=True)

    @staticmethod
    def files():
        return {p.as_posix(): p.read_bytes() for p in Path(".").rglob("*") if p.is_file()}

    def test_each_component_reset_restore_and_reopen(self):
        for scope in (*archive.LABELS, "all", "memory", "experiment"):
            with self.subTest(scope=scope):
                archive.change(scope)
                selected = archive.groups(scope)
                for key, name in archive.FILES.items():
                    if key == "runtime" and scope in ("settings", "runtime"):
                        state = Session().state
                        self.assertEqual("body_state" in state, scope == "settings")
                        self.assertEqual("settings" in state, scope == "runtime")
                        self.assertEqual("pending_writes" in state, scope == "settings")
                        self.assertEqual("previous_expected_emotions" in state, scope == "settings")
                    elif key == "playroom":
                        self.assertEqual((Path(name) / "기록.txt").exists(), key not in selected)
                    else:
                        self.assertEqual(Path(name).exists(), key not in selected)
                archive.change(scope, self.zip)
                self.assertEqual(Session().state["settings"], {"SLEEP_SPEED": 5})
                for path, original in self.baseline.items():
                    if path == archive.STATE:
                        self.assertEqual(json.loads(Path(path).read_bytes()), json.loads(original))
                    else:
                        self.assertEqual(Path(path).read_bytes(), original)
        archive.change("all", self.zip)
        self.assertEqual(self.files(), self.baseline)

    def test_comparison_restores_the_baseline_without_replacing_either_run_log(self):
        Path("activity_logs/20261216_090000_000000/000.jsonl").write_text("첫 실행", encoding="utf-8")
        Path("activity_logs/두번째.txt").write_text("두 번째 실행", encoding="utf-8")
        logs = self.files()
        archive.change("memory")
        archive.change("settings")
        archive.change("experiment", self.zip)
        self.assertEqual(self.files(), logs)
        archive.change("all", self.zip)
        self.assertEqual(self.files(), self.baseline)

    def test_experiment_copy_cannot_overwrite_an_earlier_run(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        first, target = root / "playroom", root / "첫 실험"
        memory_lab.copy_state(Path.cwd(), first)
        memory_lab.copy_state(first, target)
        excluded = {archive.FILES[key] for key in ("logs", "cookies", "playroom")}
        with chdir(target):
            self.assertEqual(self.files(), {
                key: data for key, data in self.baseline.items() if Path(key).parts[0] not in excluded
            })
        (target / "facts.json").write_text("다음 실험에서 보존할 기록", encoding="utf-8")
        with (patch("sys.argv", ["memory_lab.py", "copy", "--copy-to", str(target)]),
              redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as stopped):
            memory_lab.main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("새 폴더", errors.getvalue())
        self.assertEqual((target / "facts.json").read_text(encoding="utf-8"), "다음 실험에서 보존할 기록")

    def test_experiment_copy_rejects_a_folder_named_like_a_state_file(self):
        target = Path(self.enterContext(TemporaryDirectory())) / "새 실험"
        path = Path("facts.json")
        path.rename("원본.json")
        path.mkdir()
        (path / "개인 자료.txt").write_text("복사 대상 아님", encoding="utf-8")
        original = self.files()
        with self.assertRaisesRegex(ValueError, "facts.json"):
            memory_lab.copy_state(Path.cwd(), target)
        self.assertFalse(target.exists())
        self.assertEqual(self.files(), original)

    def test_work_files_and_cookies_are_restored_only_when_selected(self):
        source, image = Path("playroom/기록.txt"), Path("playroom/이미지.png")
        image.write_bytes(b"image")
        os.utime(image, (1, 1))  # 외부에서 받은 자료의 수정일이 ZIP에서 표현할 수 있는 범위보다 이르다.
        cookies = Path(archive.FILES["cookies"])
        keep = [Path("playroom/.hidden.txt"), Path("playroom/ref.py"), Path("playroom/data/자료.txt")]
        keep[-1].parent.mkdir()
        for other in keep:
            other.write_bytes(b"private")
        saved = BytesIO()
        archive.backup(saved)
        with ZipFile(saved) as z:
            self.assertEqual(z.read(image.as_posix()), b"image")
            self.assertNotIn(cookies.name, z.namelist())
            self.assertTrue(all(path.as_posix() not in z.namelist() for path in keep))
        cookies.write_text("[]", encoding="utf-8")
        image.unlink()
        source.write_text("새 자료", encoding="utf-8")
        archive.change("all", self.zip)
        self.assertEqual(source.read_text(encoding="utf-8"), "새 자료")
        self.assertEqual(cookies.read_bytes(), b"[]")
        with self.assertRaisesRegex(ValueError, "쿠키"):
            archive.change("cookies", saved)
        self.assertEqual(cookies.read_bytes(), b"[]")
        archive.change("playroom")
        self.assertFalse(source.exists())
        archive.change("playroom", saved)
        self.assertEqual(image.read_bytes(), b"image")
        self.assertEqual(source.read_bytes(), self.baseline[source.as_posix()])
        self.assertTrue(all(path.read_bytes() == b"private" for path in keep))
        archive.change("cookies", self.zip)
        self.assertEqual(cookies.read_bytes(), self.baseline[cookies.name])

    def test_empty_cookie_snapshot_can_restore_the_first_visit(self):
        cookies = archive.COOKIE_PATH
        cookies.unlink()
        saved = BytesIO()
        name = archive.backup(saved, include_cookies=True)
        self.assertTrue(name.startswith("baby-state-with-cookies_"))
        self.assertFalse(cookies.exists())
        cookies.write_bytes(self.baseline[cookies.name])
        archive.change("workspace", saved)
        self.assertEqual(self.files(), self.baseline)
        archive.change("cookies", saved)
        self.assertEqual(json.loads(cookies.read_bytes()), [])

    def test_cookie_alias_cannot_leak_into_a_backup_without_cookies(self):
        Path("memory_db/copy").hardlink_to("memory_db/chroma.sqlite3")
        saved = BytesIO()
        archive.backup(saved)
        with ZipFile(saved) as z:
            self.assertEqual(z.read("memory_db/copy"), z.read("memory_db/chroma.sqlite3"))
        Path("diary/copy.txt").hardlink_to(archive.COOKIE_PATH)
        with self.assertRaisesRegex(ValueError, "쿠키"):
            archive.backup(BytesIO())

    def test_wrong_local_path_type_does_not_replace_unrelated_files(self):
        facts = Path("facts.json")
        facts.unlink()
        facts.mkdir()
        (facts / "자료.txt").write_bytes(b"keep")
        before = self.files()
        with self.assertRaisesRegex(ValueError, "facts.json"):
            archive.backup(BytesIO())
        for source in (None, self.zip):
            with self.assertRaisesRegex(ValueError, "facts.json"):
                archive.change("all", source)
            self.assertEqual(self.files(), before)
        archive.change("logs", self.zip)
        self.assertEqual(self.files(), before)

    def test_workspace_restore_keeps_web_access_local_and_rolls_back_all_files_together(self):
        with TemporaryDirectory() as other, chdir(other):
            other_baby = Session()
            other_baby.public_web = False
            restored = other_baby.change_storage("workspace", other_baby.state_version, self.zip)
            self.assertFalse(restored["public_web"])
            self.assertEqual(self.files(), {k: v for k, v in self.baseline.items() if k != "web_cookies.json"})
        Path("facts.json").write_text("{}", encoding="utf-8")
        Path("playroom/a.txt").write_bytes(b"new")
        before = self.files()
        with self.assertRaisesRegex(ValueError, "초기화"):
            archive.change("workspace")
        self.assertEqual(self.files(), before)
        replace = Path.replace

        def fail_once(path, target):
            if path == archive.TRANSACTION / "new/playroom/기록.txt":
                raise OSError("교체 중단")
            return replace(path, target)

        with patch.object(Path, "replace", fail_once), self.assertRaises(OSError):
            archive.change("workspace", self.zip)
        self.assertEqual(self.files(), before)

    def test_missing_or_invalid_work_files_and_bad_cookies_do_not_replace_any_state(self):
        before = self.files()
        for scope, name in (("workspace", "facts.json"), ("playroom", "facts.json"),
                            ("playroom", "playroom/data/개인.txt"),
                            ("playroom", "playroom/run.py"), ("playroom", "playroom/큰.csv"),
                            ("cookies", "web_cookies.json")):
            with self.subTest(name=name):
                bad = BytesIO()
                with ZipFile(bad, "w") as z:
                    z.writestr(name, "{}" if not name.endswith(".csv") else "x" * 16385)
                    z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": {name.split("/")[0]: 1}}))
                with self.assertRaises(ValueError) as failure:
                    archive.change(scope, bad)
                if name == "facts.json":
                    # 작업 파일만 원할 때는 다른 자료까지 덮어쓰는 범위를 권하지 않는다.
                    self.assertEqual("저장 상태 전체" in str(failure.exception), scope == "workspace")
                self.assertEqual(self.files(), before)

    def test_old_contact_settings_keep_the_hidden_condition_and_unrelated_data(self):
        state = json.loads(Path(archive.STATE).read_text(encoding="utf-8"))
        state["settings"].update(SOCIAL_NEED_HALF_LIFE=600, SOCIAL_RELIEF_FRACTION=0.5,
                                 SOCIAL_NEED_IN_PROMPT=0, CONTACT_PREFERENCE=-0.6)
        state["setting_log"].append(dict(time="2026-12-17", changes=dict(SOCIAL_NEED_HALF_LIFE=[7200, 600])))
        Path(archive.STATE).write_text(json.dumps(state), encoding="utf-8")
        saved = BytesIO()
        archive.backup(saved)
        archive.change("settings")
        archive.change("settings", saved)
        restored = Session().state
        self.assertEqual(restored["settings"], dict(SLEEP_SPEED=5, CONTACT_PREFERENCE_IN_PROMPT=0, CONTACT_PREFERENCE=-0.6))
        self.assertEqual(restored["setting_log"], state["setting_log"])
        self.assertEqual(restored["pending_writes"], state["pending_writes"])

    def test_bad_upload_and_interrupted_replacement_leave_originals(self):
        bad = BytesIO()
        with ZipFile(bad, "w") as z:
            entries = {"recent_context.json": 1, "facts.json": 1}
            z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": entries}))
            z.writestr("recent_context.json", '[{"speaker":"(다람)","dad":"안녕"}]')
            z.writestr("facts.json", '{}')
        with self.assertRaisesRegex(ValueError, "말한 이"):
            archive.change("experiment", bad)
        self.assertEqual(self.files(), self.baseline)
        for name, payload in (("../data", "x"), ("facts.json", "[]"), ("memory_db/chroma.sqlite3", "broken")):
            bad = BytesIO()
            with ZipFile(bad, "w") as z:
                z.writestr(name, payload)
            with self.assertRaises((ValueError, sqlite3.Error)):
                archive.change("episodes" if "sqlite" in name else "facts", bad)
            self.assertEqual(self.files(), self.baseline)
        bad = BytesIO()
        with ZipFile(bad, "w") as z:
            z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": {archive.STATE: 1}}))
            z.writestr(archive.STATE, '{"setting_log":[false]}')
        with self.assertRaises(ValueError):
            archive.change("settings", bad)
        self.assertEqual(self.files(), self.baseline)
        bad = BytesIO()
        with ZipFile(bad, "w") as z:
            z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": {"notes.json": 1}}))
            z.writestr("notes.json", '{"n1234567890":{"text":"incomplete"}}')
        with self.assertRaises(ValueError):
            archive.change("notes", bad)
        self.assertEqual(self.files(), self.baseline)
        replace = Path.replace

        def fail_once(path, target):
            if path == archive.TRANSACTION / "new" / "facts.json":
                raise OSError("교체 중단")
            return replace(path, target)

        with patch.object(Path, "replace", fail_once), self.assertRaises(OSError):
            archive.change("all", self.zip)
        self.assertEqual(self.files(), self.baseline)

    def test_wal_validation_keeps_saved_files_and_reads_uncheckpointed_schema(self):
        path = Path("memory_db/chroma.sqlite3")
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
        baseline = self.files()
        zipped = BytesIO()
        archive.backup(zipped)
        archive.change("episodes", zipped)
        self.assertEqual(self.files(), baseline)
        with closing(sqlite3.connect(path)) as db:
            db.execute("DELETE FROM collections")
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("INSERT INTO collections VALUES ('hot_episodic'), ('cold_archive')")
            db.commit()
            with TemporaryDirectory() as other:
                snap = BytesIO()
                archive.backup(snap)
                expected = {k: v for k, v in self.files().items() if k.startswith("memory_db/")}
                with chdir(other):
                    archive.change("episodes", snap)
                    self.assertEqual(self.files(), expected)
                    with closing(sqlite3.connect(path)) as reopened:
                        self.assertEqual(reopened.execute("SELECT count(*) FROM collections").fetchone(), (2,))

    def test_recovery_keeps_originals_if_the_journal_omits_one(self):
        old = archive.TRANSACTION / "old"
        old.mkdir(parents=True)
        Path("facts.json").replace(old / "facts.json")
        journal = archive.TRANSACTION / "originals.json"
        journal.write_text('{"recent_context.json":true}', encoding="utf-8")
        before = self.files()
        with self.assertRaisesRegex(ValueError, "원본"):
            archive.recover()
        self.assertEqual(self.files(), before)
        journal.write_text('{"facts.json":true,"recent_context.json":true}', encoding="utf-8")
        # 교체가 멈춘 뒤 같은 이름의 폴더가 생긴 경우 원본과 폴더를 모두 남긴다.
        Path("facts.json").mkdir()
        Path("facts.json/자료.txt").write_bytes(b"keep")
        before = self.files()
        with self.assertRaisesRegex(ValueError, "facts.json"):
            archive.recover()
        self.assertEqual(self.files(), before)
        Path("facts.json").rename("옮긴 폴더")
        archive.recover()
        self.assertEqual(self.files(), self.baseline | {"옮긴 폴더/자료.txt": b"keep"})

    def test_new_work_files_cannot_block_backup_on_another_platform(self):
        play_files.run("write", "Note.txt", "원본")
        with self.assertRaises(FileExistsError):
            play_files.run("write", "note.TXT", "다른 내용")
        with self.assertRaises(ValueError):
            play_files.run("write", "CON.txt", "예약어")
        saved = BytesIO()
        archive.backup(saved)
        with ZipFile(saved) as z:
            self.assertEqual(z.read("playroom/Note.txt").decode(), "원본")

    @unittest.skipIf(os.name == "nt", "Windows에서는 예약 파일명을 쓸 수 없음")
    def test_existing_reserved_name_is_readable_and_identified_at_backup(self):
        Path("playroom/CON.txt").write_text("원본", encoding="utf-8")
        self.assertEqual(play_files.read_text("CON.txt"), "원본")
        with self.assertRaisesRegex(ValueError, "CON.txt"):
            archive.backup(BytesIO())

    def test_case_conflict_is_reported_before_a_backup_is_offered(self):
        first = Path("diary/Observation.txt")
        second = Path("diary/observation.txt")
        first.touch()
        if second.exists():
            self.skipTest("현재 파일시스템은 대소문자를 구분하지 않음")
        second.touch()
        with self.assertRaisesRegex(ValueError, "대소문자"):
            archive.backup(BytesIO())

    def test_hangul_work_file_names_survive_restore_without_merging_two_originals(self):
        name = "방문.txt"
        split = unicodedata.normalize("NFD", name)
        original = play_files.ROOT / split
        original.write_bytes(b"one")
        saved = BytesIO()
        archive.backup(saved)
        archive.change("playroom")
        archive.change("playroom", saved)
        self.assertEqual(play_files.read_text(name), "one")
        self.assertEqual(original.read_bytes(), b"one")
        # 다른 파일 시스템에서는 두 표기가 별개의 파일일 수 있다.
        conflict = BytesIO()
        with ZipFile(conflict, "w") as z:
            z.writestr("playroom/" + name, "one")
            z.writestr("playroom/" + split, "two")
            z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": {"playroom": 2}}))
        before = self.files()
        with self.assertRaisesRegex(ValueError, "중복"):
            archive.change("playroom", conflict)
        self.assertEqual(self.files(), before)
        other = play_files.ROOT / name
        if not other.exists():
            other.write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "글자 조합"):
                archive.backup(BytesIO())

    def test_unreadable_turn_or_state_does_not_replace_the_experiment(self):
        for name, payload, reason in (
            (archive.FILES["custom"], '{"calculator":"print(0)"}', "자작 도구"),
            (archive.FILES["custom"], '{"$order":["browser","browser"]}', "서랍 순서"),
            (archive.STATE, '{"mood": 1e400}', "수치"),
            ("facts.json", r'{"어제":"\udc00"}', "문자"),
            ("recent_context.json", r'[{"baby":"안녕\ud83d"}]', "문자"),
            (archive.STATE, '{"last_experience":{"origin":["user"]}}', "직전 판단"),
            (archive.STATE, '{"last_experience":{"model_read":false,"tool_result":null}}', "도구 결과"),
            ("recent_context.json", '[{"dad":"질문"}, null]', "최근 대화"),
        ):
            with self.subTest(payload=payload):
                broken = BytesIO()
                with ZipFile(broken, "w") as z:
                    z.writestr(name, payload)
                    z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": {name: 1}}))
                with self.assertRaisesRegex(ValueError, reason):
                    archive.change("experiment", broken)
                self.assertEqual(self.files(), self.baseline)

    def test_partial_reset_preserves_unreadable_shared_state(self):
        Path(archive.STATE).write_text("[]", encoding="utf-8")
        before = self.files()
        for scope in ("runtime", "settings"):
            with self.subTest(scope=scope):
                with self.assertRaises(ValueError):
                    archive.change(scope)
                self.assertEqual(self.files(), before)

    def test_restore_reports_an_invalid_setting_before_asking_to_clear_other_data(self):
        # 사실 수첩이 비어 있어도, 복원할 수 없는 ZIP이라면 삭제부터 묻지 않는다.
        invalid = BytesIO()
        with ZipFile(invalid, "w") as z:
            z.writestr(archive.STATE, '{"settings":{"SLEEP_SPEED":-1}}')
            z.writestr(archive.MANIFEST, json.dumps({"version": 1, "entries": {archive.STATE: 1}}))
        session = Session()
        with self.assertRaisesRegex(ValueError, "수면 배속"):
            session.change_storage("experiment", session.state_version, invalid)
        self.assertEqual(self.files(), self.baseline)

    def test_empty_restore_confirmation_applies_only_to_the_listed_sections(self):
        session = Session()
        version = session.state_version
        archive.change("settings")
        archive.change("playroom")
        empty = BytesIO()
        archive.backup(empty)
        archive.change("workspace", self.zip)
        for approval in ("", "settings"):
            result = session.change_storage("workspace", version, empty, confirmed_empty=approval)
            self.assertEqual(result["confirm_empty"], ["settings", "playroom"])
            self.assertEqual(self.files(), self.baseline)
            self.assertEqual(session.state_version, version)
        result = session.change_storage("workspace", version, empty, confirmed_empty="settings,playroom")
        self.assertGreater(result["version"], version)
        self.assertNotIn("settings", session.state)
        self.assertIn("pending_writes", session.state)
        self.assertFalse(archive.work_files())

    def test_baseline_without_facts_clears_only_the_selected_component(self):
        archive.change("facts")
        empty = BytesIO()
        archive.backup(empty)
        Path("facts.json").write_text('{"새":"값"}', encoding="utf-8")
        archive.change("facts", empty)
        self.assertFalse(Path("facts.json").exists())
        self.assertEqual(self.files(), {k: v for k, v in self.baseline.items() if k != "facts.json"})

    def test_restore_does_not_count_empty_sessions_or_finder_files_as_records(self):
        diary = Path("diary/2026-12-16_daily_diary.md")
        segment = Path("activity_logs/20261216_090000_000000/000.jsonl")
        diary.unlink()
        segment.unlink()
        Path("diary/.DS_Store").write_bytes(b"Finder")
        empty = BytesIO()
        archive.backup(empty)
        session = Session()
        version = session.state_version
        # 이 상태에서 같은 ZIP을 다시 열 때는 지워질 기록이 없다.
        session.change_storage("all", version, empty)
        self.assertGreater(session.state_version, version)
        version = session.state_version
        diary.touch()
        segment.with_name("copy.jsonl").write_bytes(b"copy")
        invalid = BytesIO()
        archive.backup(invalid)
        archive.change("all", self.zip)
        for backup in (empty, invalid):
            result = session.change_storage("all", version, backup)
            self.assertEqual(result["confirm_empty"], ["diary", "logs"])
            self.assertEqual(self.files(), self.baseline)
        # 원본의 이름을 바꿨거나 내용을 읽을 수 없어도 사용자 확인 없이 지우지 않는다.
        diary.rename(diary.with_name("내 일기.md"))
        segment.write_bytes(b"\xff")
        before = self.files()
        self.assertEqual(session.change_storage("all", version, empty)["confirm_empty"], ["diary", "logs"])
        self.assertEqual(self.files(), before)
        session.change_storage("all", version, self.zip)
        self.assertEqual(self.files(), self.baseline)

    def test_order_trash_and_expired_cookies_do_not_hide_what_restore_would_clear(self):
        Path("custom_tools.json").write_text('{"$order":["browser"]}', encoding="utf-8")
        notes = json.loads(self.baseline["notes.json"])
        notes["n1234567890"]["discarded"] = True
        Path("notes.json").write_text(json.dumps(notes), encoding="utf-8")
        archive.COOKIE_PATH.write_text('[["example.org","/","lang","ko",1]]', encoding="utf-8")
        older = BytesIO()
        archive.backup(older, include_cookies=True)
        for name in ("custom_tools.json", "notes.json", archive.COOKIE_PATH.name):
            Path(name).write_bytes(self.baseline[name])

        session = Session()
        version = session.state_version
        for scope, cleared in (("experiment", ["active_notes", "tool_code"]), ("cookies", ["cookies"])):
            result = session.change_storage(scope, version, older)
            self.assertEqual(result["confirm_empty"], cleared)
            self.assertEqual(self.files(), self.baseline)
        session.change_storage("experiment", version, older, confirmed_empty="active_notes,tool_code")
        self.assertEqual(archive.load_drawer(), ({}, ["browser"]))
        self.assertTrue(archive.load_notes()["n1234567890"]["discarded"])
        self.assertEqual(len(archive.load_cookies()), 1)
        reverse = session.change_storage("experiment", session.state_version, self.zip)
        self.assertEqual(reverse["confirm_empty"], ["discarded_notes", "drawer_order"])
