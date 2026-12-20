"""실험 사본에서 파트 경계와 복원 실패 후의 원본을 확인한다."""

from contextlib import chdir, closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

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
                if key == "notes":
                    stamp = "2026-12-16 09:00:00"
                    value = {"n1234567890": dict(text="단서", title="", group="놀이", created=stamp,
                                                 updated=stamp, discarded=False)}
                if key == "runtime":
                    value = {"body_state": {"fatigue": 0.8}, "settings": {"SLEEP_SPEED": 5}, "setting_log": [],
                             "pending_writes": {"write-key": "diary: unknown"},
                             "previous_expected_emotions": {"JOY": 0.2, "SAD": 0, "ANG": 0}}
                path.write_text(json.dumps(value), encoding="utf-8")
            else:
                path.mkdir()
                (path / "기록.txt").write_text(key, encoding="utf-8")
        self.baseline = self.files()
        self.zip = BytesIO()
        archive.backup(self.zip)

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
        Path("activity_logs/기록.txt").write_text("첫 실행", encoding="utf-8")
        Path("activity_logs/두번째.txt").write_text("두 번째 실행", encoding="utf-8")
        logs = self.files()
        archive.change("memory")
        archive.change("settings")
        archive.change("experiment", self.zip)
        self.assertEqual(self.files(), logs)
        archive.change("all", self.zip)
        self.assertEqual(self.files(), self.baseline)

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
        archive.recover()
        self.assertEqual(self.files(), self.baseline)

    def test_case_conflict_is_reported_before_a_backup_is_offered(self):
        first = Path("diary/Observation.txt")
        second = Path("diary/observation.txt")
        first.touch()
        if second.exists():
            self.skipTest("현재 파일시스템은 대소문자를 구분하지 않음")
        second.touch()
        with self.assertRaisesRegex(ValueError, "대소문자"):
            archive.backup(BytesIO())

    def test_unreadable_turn_or_state_does_not_replace_the_experiment(self):
        for name, payload, reason in (
            (archive.STATE, '{"mood": 1e400}', "수치"),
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

    def test_baseline_without_facts_clears_only_the_selected_component(self):
        archive.change("facts")
        empty = BytesIO()
        archive.backup(empty)
        Path("facts.json").write_text('{"새":"값"}', encoding="utf-8")
        archive.change("facts", empty)
        self.assertFalse(Path("facts.json").exists())
        self.assertEqual(self.files(), {k: v for k, v in self.baseline.items() if k != "facts.json"})
