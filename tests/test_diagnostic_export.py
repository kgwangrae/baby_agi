"""진단 덤프가 원문과 실행 출처를 보존하고 읽기 한계를 숨기지 않는지 확인한다."""

import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from activity_log import ActivityLog, source_identity


class DiagnosticExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "diagnostic_export_debug", Path(__file__).resolve().parents[1] / "web" / "diagnostics.py",
        )
        cls.debug = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"chromadb": Mock()}):
            spec.loader.exec_module(cls.debug)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        previous = Path.cwd()
        os.chdir(directory.name)
        self.addCleanup(os.chdir, previous)
        for patcher in (
            patch.dict(os.environ, {"AGI_ACTIVITY_LOG": "detail"}),
            patch.object(self.debug, "source_identity", return_value={
                "commit": "exporter-commit", "dirty": True, "modified_files": ["debug.py"],
                "source_sha256": "exporter-fingerprint", "source_file_count": 3,
            }),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.empty = {"ids": [], "documents": [], "metadatas": []}

    def export(self, *tables):
        return self.debug.write_text_dump(*(tables or (self.empty, self.empty, self.empty)))

    def test_review_links_recipient_and_tool_usage_across_segments_without_copying_private_files(self):
        Path("web_cookies.json").write_text('{"token":"PRIVATE_COOKIE"}', encoding="utf-8")
        Path("playroom").mkdir()
        Path("playroom/장부.csv").write_text("PRIVATE_TABLE", encoding="utf-8")
        code = 'print("읽기만")'
        Path("custom_tools.json").write_text(json.dumps({"total": code, "$order": ["total"]}), encoding="utf-8")
        Path("recent_context.json").write_text('[{"speaker":"별"}]', encoding="utf-8")
        Path("runtime_state.json").write_text('{"settings":{"DRAWER_REVERSED":1}}', encoding="utf-8")
        memory = Mock()
        memory.count.return_value = 1
        memory.get.return_value = dict(ids=["e_1"], documents=["발견"], metadatas=[{"time": "11:00"}])
        with patch.object(ActivityLog, "SEGMENT_BYTES", 320):
            log = ActivityLog({"model": "fixture"})
            log.event("input", "지난 말")
            log.event("input", dict(channel="direct", speaker="별", text="배 볼래?"))
            log.event("model_request", {"messages": ["RAW_PROMPT"]})
            log.event("inference", {"index": 1, "initial_context": {"cue": "장부를 보던 중"},
                                    "recent_limit": 6, "recent_count": 0, "recent_used": 0})
            tool = {"name": "python", "args": {"id": "total"}, "status": "success",
                    "result": "3", "usage": {"python_io": [{"name": "장부.csv"}]}}
            log.event("tool", tool)
            log.event("delivery", {"to": "달", "explicit": True, "queued": True})
            log.event("baby", "→ 달 (수신함에 보냄) · 계산했어")
            log.event("finish", {"calls": 2, "reason": "answered"})
        with patch.object(self.debug, "REVIEW_WORKS", 1):
            path = self.debug.export_collections(memory, None, None, review=True)
        with ZipFile(path) as bundle:
            contents = {name: bundle.read(name).decode("utf-8") for name in bundle.namelist()}
        self.assertNotIn("baby-backup.json", contents)
        guide = contents["00_읽는법.txt"]
        for cue in ("상태 ZIP", "recent_count", "recent_limit", "작업 2", "기기 간 연결 · 별 · 배 볼래?", "파이썬 실행 · 완료 · 3",
                    "직접 지정", "달 (수신함에 보냄)", "추론 2회 · 답변 완료"):
            self.assertIn(cue, guide)
        self.assertIn("recent_used", guide)
        self.assertNotIn("omitted_recent", guide)
        self.assertNotIn("한도가 0건", guide)
        for private in ("PRIVATE_COOKIE", "PRIVATE_TABLE", "RAW_PROMPT", "지난 말"):
            self.assertNotIn(private, "".join(contents.values()))
        rows = [json.loads(line) for line in contents["01_대화와_판단.jsonl"].splitlines()]
        self.assertEqual([row["kind"] for row in rows], ["input", "inference", "delivery", "baby", "finish"])
        event = json.loads(contents["02_도구와_관찰.jsonl"])
        self.assertEqual(event["work"], rows[2]["work"])
        self.assertLess(event["sequence"], rows[2]["sequence"])
        self.assertEqual(event["value"], tool)
        self.assertIn("→ total\n", contents["03_자작_도구와_서랍.txt"])
        self.assertIn(code, contents["03_자작_도구와_서랍.txt"])
        self.assertEqual(json.loads(contents["04_놀이방_파일_목록.json"])[0]["name"], "장부.csv")
        self.assertEqual(json.loads(contents["08_사건_기억.jsonl"])["id"], "e_1")

    def test_review_keeps_the_wake_snapshot_and_browser_recovery_instructions(self):
        log = ActivityLog({})
        log.event("state", dict(body_state=dict(asleep=True)))
        wake = dict(source="auto", resumed=True, elapsed_seconds=51, idle_seconds=45,
                    recovery_seconds=900, pressure_before_waking=-.01, start_fatigue=.6,
                    fatigue_recovered=.3, fatigue_added=.03, last_activity=dict(
                        origin="dream", arousal_before=.02, arousal_after=.04, rest_since=360))
        log.event("state", dict(body_state=dict(asleep=False, fatigue=.33, arousal=.01), wake=wake))
        log.event("state", dict(body_state=dict(asleep=False, fatigue=.4, arousal=.9)))
        log.event("tool", dict(name="browser", status="error", result="Browser unavailable.",
                               usage={"setup_hint": "브라우저 준비를 누르세요."}))
        log.event("session_end", dict(body=dict(asleep=True, fatigue=.38, arousal=.2),
                                      sleep=dict(elapsed_seconds=5, idle_seconds=5, recovery_seconds=100)))
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            rows = list(map(json.loads, bundle.read("01_대화와_판단.jsonl").splitlines()))
        self.assertIn("자동 기상 · 피로 0.33 · 몸의 각성 0.01", guide)
        self.assertIn("실제 휴식 45초 · 배속 반영 900초", guide)
        self.assertIn("시작 0.6 − 회복 0.3 + 활동 0.03", guide)
        self.assertIn("마지막 꿈 전후의 각성 0.02 → 0.04", guide)
        self.assertIn("수면 중 종료 · 피로 0.38", guide)
        self.assertIn("브라우저 준비를 누르세요.", guide)
        self.assertEqual([r["value"]["wake"] for r in rows if "wake" in r["value"]], [wake])

    def test_review_distinguishes_drawer_lookup_from_the_next_decision(self):
        log = ActivityLog({})
        manual = dict(name="drawer", args={"id": "browser"}, status="success", result="Example: " + "예시" * 100)
        for limit, sleep_tools in (("budget", None), (None, None), (None, "calculator")):
            log.event("activity", "thought")
            log.event("tool", manual)
            log.event("inference", dict(index=2, status="ok", drawer_input="manual", drawer_items=["browser"],
                                        sleep_tools=sleep_tools, finish_only_reason=limit))
            log.event("finish", dict(calls=2, reason="quiet", finish_only_reason=limit))
        # 추론 도중 새 말이 들어와 중단돼도, 추론을 시작할 때의 실행 한도는 서로 다르다.
        for limit in ("budget", None):
            log.event("activity", "thought")
            log.event("tool", manual)
            log.event("inference", dict(index=2, status="ok", drawer_input="manual", finish_only_reason=limit))
            log.event("finish", dict(calls=2, reason="interrupted", interruption="input", finish_only_reason=limit))
        # 조회 직후 말이 들어오면 새 작업에서 설명서를 받는다. 응답 오류만으로 전달을 단정하지 않는다.
        log.event("activity", "thought")
        log.event("tool", manual)
        log.event("finish", dict(calls=1, reason="interrupted", interruption="input"))
        log.event("input", "뭐 해?")
        log.event("previous_tool", manual)
        log.event("inference", dict(index=1, status="timeout", drawer_input="manual", finish_only_reason="budget"))
        log.event("finish", dict(calls=1, reason="timeout", finish_only_reason="budget"))
        log.event("input", "놀자")
        log.event("previous_tool", manual)
        log.event("inference", dict(index=1, status="ok", drawer_input="manual", finish_only_reason="input"))
        log.event("finish", dict(calls=1, reason="interrupted", interruption="input", finish_only_reason="input"))
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            records = [json.loads(line) for line in bundle.read("02_도구와_관찰.jsonl").splitlines()]
        overview = guide.partition("[작업별로 확인할 항목]")[0]
        _, limited, free, asleep, stopped_at_limit, stopped_early, interrupted, failed, waiting = overview.split("[작업 ")
        for work in (limited, free, asleep, stopped_at_limit, stopped_early):
            self.assertIn("웹브라우저 설명서 조회 완료 → 추론 2에 입력", work)
        self.assertIn("수면 중 계산기만 가능", asleep)
        self.assertNotIn("수면 중 계산기만 가능", free)
        for work in (stopped_at_limit, stopped_early):
            self.assertIn("새 말이 들어와 중단", work)
        for work in (limited, stopped_at_limit):
            self.assertEqual(work.count("마무리만 가능"), 1)
        self.assertNotIn("마무리만 가능", free + stopped_early + failed + waiting)
        self.assertNotIn("에 입력", interrupted + failed)
        self.assertIn("이전 작업", waiting)
        self.assertEqual(waiting.count("초안만 가능"), 1)
        self.assertNotIn("Example:", guide)
        self.assertEqual([row["value"] for row in records], [manual] * 8)

    def test_repeated_search_keeps_the_manual_and_actual_run_in_the_overview(self):
        log = ActivityLog({})
        log.event("input", "도구 확인")
        for n in range(1, 6):
            log.event("tool", dict(name="drawer", status="success", args={"query": "python run"}))
            log.event("inference", dict(index=n + 1, status="ok", drawer_input="search",
                                        drawer_repeats=n, python_importable=True))
        log.event("tool", dict(name="drawer", status="success", args={"id": "python"}))
        log.event("inference", dict(index=7, status="token_repeat", drawer_input="manual"))
        log.event("inference", dict(index=8, retry_of=7, status="ok", drawer_input="manual", python_importable=True))
        log.event("tool", dict(name="python", status="success", result="stdout:\n42"))
        log.event("finish", dict(calls=9, reason="answered"))
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            self.assertEqual(len(bundle.read("02_도구와_관찰.jsonl").splitlines()), 7)
        self.assertIn("5회 연속 → 추론 6에 입력", guide)
        self.assertIn("설명서 조회 완료 → 추론 8에 입력", guide)
        self.assertIn("추론 7 실패 후 8에서 재시도", guide)
        self.assertIn("코드 출력 · 42", guide)

    def test_review_separates_lookup_from_input_and_only_explains_included_tasks(self):
        with patch.dict(os.environ, {"AGI_ACTIVITY_LOG": "summary"}):
            log = ActivityLog({})
            log.event("input", "이전 작업")
            log.event("tool", {"name": "python", "status": "success"})
            log.event("input", "단위 확인")
            result = dict(query="지난달", status="ok", source_ids=["mem_a"], matches=[{"text": "조회 화면용"}])
            log.event("recall", result)
            log.event("inference", dict(index=2, memories=[{"memory_id": "mem_b", "text": "다른 기록"}]))
            with patch.object(self.debug, "REVIEW_WORKS", 1):
                path = self.debug.export_collections(None, None, None, review=True)
        with ZipFile(path) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            rows = list(map(json.loads, bundle.read("01_대화와_판단.jsonl").splitlines()))
        self.assertIn("기억 추가 조회 · 완료 1건 · 지난달", guide)
        self.assertNotIn("python_io", guide)
        self.assertIn("matches", result)
        self.assertNotIn("matches", rows[1]["value"])
        self.assertEqual(rows[1]["value"]["source_ids"], ["mem_a"])
        self.assertEqual(rows[2]["value"]["memory_ids"], ["mem_b"])

    def test_review_explains_start_numbers_and_the_recent_limit_in_summary_logs(self):
        with patch.dict(os.environ, {"AGI_ACTIVITY_LOG": "summary"}):
            log = ActivityLog({})
            log.event("input", "이어서")
            log.event("inference", dict(index=1, recent_limit=2, recent_used=1, recent_count=1, omitted_recent=[6],
                                        initial_context=dict(recent="질문7", activity=[dict(index=1, observed="장부")])))
            log.event("input", "계산해 줘")
            log.event("inference", dict(index=2, recent_limit=0, recent_used=0, recent_count=0,
                                        recent_steps=[dict(index=1, tool_result=dict(name="calculate_math", result="43"))]))
            with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
                guide = bundle.read("00_읽는법.txt").decode()
                rows = list(map(json.loads, bundle.read("01_대화와_판단.jsonl").splitlines()))
        self.assertIn("같은 판단의 대화와 활동은 한 건", guide)
        self.assertIn("omitted_recent)은 시작 화면의 번호", guide)
        self.assertIn("한도가 0건이어도", guide)
        self.assertEqual(rows[1]["value"]["omitted_recent"], [6])
        self.assertEqual(rows[1]["value"]["recent_used"], 1)
        self.assertEqual(rows[3]["value"]["recent_step_indices"], [1])

    def test_review_points_to_the_record_for_each_calculation(self):
        log = ActivityLog({})
        log.event("input", "두 배로 하고 452를 더해 줘")
        for expression, result in [("9182*2", "18364"), ("18364+452", "18816")]:
            log.event("tool", dict(name="calculate_math", args=dict(expression=expression), status="success", result=result))
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            rows = list(map(json.loads, bundle.read("02_도구와_관찰.jsonl").splitlines()))
        self.assertEqual(len(rows), 2)
        for row in rows:
            tool = row["value"]
            self.assertIn(f"#{row['sequence']}  계산기 · 완료 · {tool['args']['expression']} → {tool['result']}", guide)

    def test_review_distinguishes_file_writes_from_code_output_and_exit_status(self):
        log = ActivityLog({})
        log.event("input", "새 파일에 저장해 줘")
        tools = [
            dict(name="python", status="success", result="stdout:\n원본.txt 저장 완료", usage={"python_io": [
                dict(name="write_file", status="blocked", file="원본.txt"),
                dict(name="write_file", status="success", file="사본.txt", bytes=13),
            ]}),
            dict(name="python", status="error", result="division by zero", usage={"python_io": [
                dict(name="write_file", status="success", file="집계.txt", bytes=10),
            ]}),
        ]
        for tool in tools:
            log.event("tool", tool)
        log.event("input", "어느 파일에 저장했어?")
        carried = dict(name="python", status="success", result="Saved 1: 사본.txt (13 bytes)\nstdout:\n원본.txt 저장 완료")
        log.event("previous_tool", carried)
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            rows = map(json.loads, bundle.read("02_도구와_관찰.jsonl").splitlines())
        self.assertIn("파일 1개 저장(사본.txt) · 처리하지 못한 요청 1건(원본.txt)", guide)
        self.assertIn("실패 · 파일 1개 저장(집계.txt)", guide)
        self.assertNotIn("원본.txt 저장 완료", guide)
        self.assertIn("이전 작업에서 넘겨받은 결과", guide)
        self.assertEqual([row["value"] for row in rows], [*tools, carried])

    def test_review_skips_partial_rows_marks_the_cut_and_does_not_follow_links(self):
        log = ActivityLog({"model": "fixture"})
        log.event("input", "첫 입력" * 100)
        log.event("error", "읽기 실패")
        segment = log.directory / "000.jsonl"
        with segment.open("ab") as file:
            file.write(b'{"partial"')
        with patch.object(self.debug, "REVIEW_ACTIVITY_BYTES", 300):
            with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
                self.assertEqual(json.loads(bundle.read("01_대화와_판단.jsonl"))["value"], "읽기 실패")
                guide = bundle.read("00_읽는법.txt").decode("utf-8")
                self.assertIn("바이트를 생략", guide)
                self.assertIn("1행을 건너뛰었습니다", guide)
        self.assertFalse(Path("playroom").exists())
        Path("web_cookies.json").write_text("{}", encoding="utf-8")
        Path("facts.json").hardlink_to("web_cookies.json")
        with self.assertRaises(ValueError):
            self.debug.export_collections(None, None, None, review=True)
        self.assertEqual(len(list(Path("debug_dumps").iterdir())), 1)

    def test_review_distinguishes_dream_speech_and_links_memory_changes_without_repeating_text(self):
        log = ActivityLog({})
        log.event("activity", "thought")
        log.event("cycle_start", {"origin": "dream"})
        log.event("finish", {"origin": "dream", "reason": "answered", "dream_response": "날아간다", "calls": 1})
        log.event("activity", "observation")
        log.event("scheduled_observation", {"target": "browser", "same_frame": False, "status": "same_summary"})
        log.event("input", "잘 잤어?")
        log.event("emotion_saved", {"id": "emo_1"})
        log.event("memory_saved", {"id": "mem_1", "embedding_view": "검색용 원문"})
        log.event("activity", "digest")
        log.event("memory_forgotten", {"ids": ["mem_2"]})
        log.event("memory_archived", {"id": "cold_1", "source_ids": ["mem_1"], "embedding_view": "검색용 원문"})
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            guide = bundle.read("00_읽는법.txt").decode()
            rows = list(map(json.loads, bundle.read("01_대화와_판단.jsonl").splitlines()))
        self.assertIn("꿈속 발화", guide)
        self.assertIn("브라우저 · 이미지 바뀜 · 요약 같음", guide)
        self.assertNotIn("답변 완료", guide)
        self.assertNotIn("혼자 생각하기", guide)
        self.assertEqual([row["value"] for row in rows if row["kind"].startswith(("memory_", "emotion_"))], [
            {"id": "emo_1"}, {"id": "mem_1"}, {"ids": ["mem_2"]}, {"id": "cold_1", "source_ids": ["mem_1"]},
        ])
        self.assertIn("검색용 원문", self.export().read_text(encoding="utf-8"))

    def test_review_links_a_digest_to_the_original_input_and_current_archive_separately(self):
        log = ActivityLog({})
        log.event("activity", "digest")
        log.event("digest_result", dict(scanned=34, candidates=0, changed=0))
        log.event("activity", "digest")
        log.event("model_request", dict(purpose="consolidation", messages=[dict(role="user", content="RAW_DIGEST_REQUEST")]))
        log.event("model_response", dict(purpose="consolidation", message={"content": "RAW_DIGEST_RESPONSE"}))
        log.event("memory_archived", dict(id="cold", source_ids=["a", "b"]))
        stored = dict(id="cold", source_ids=["a", "b"], archive_text="앞" * 160 + "가운데" + "뒤" * 160,
                      archive_sources=[dict(id="b", text="먼저 보낸 사건"), dict(id="a", text="다음 사건")])
        log.event("digest_result", stored)
        log.event("activity", "digest")
        log.event("model_response", dict(purpose="consolidation", message={"content": "UNSAVED_DIGEST_RESPONSE"}))
        log.event("digest_result", dict(scanned=4, candidates=3, changed=0))
        # 다른 ZIP에서 복원한 같은 ID의 기억을 정리 당시의 본문으로 보여 주지 않는다.
        cold = Mock()
        cold.count.return_value = 2
        cold.get.return_value = dict(ids=["other", "cold"], documents=["이전 기록", "복원한 내용"], metadatas=[{}, {}])
        with ZipFile(self.debug.export_collections(None, cold, None, review=True)) as bundle:
            _, first, saved, stopped = bundle.read("00_읽는법.txt").decode().split("[작업 ")
            rows = list(map(json.loads, bundle.read("01_대화와_판단.jsonl").splitlines()))
            self.assertEqual(json.loads(bundle.read("09_장기_보관_기억.jsonl").splitlines()[1])["document"], "복원한 내용")
            contents = "".join(bundle.read(name).decode() for name in bundle.namelist())
            for text in ("RAW_DIGEST_REQUEST", "RAW_DIGEST_RESPONSE", "UNSAVED_DIGEST_RESPONSE"):
                self.assertNotIn(text, contents)
        self.assertIn("기억 정리 · 34건 확인 · 보관 후보 없음 → 01 #3", first)
        self.assertIn("2건을 1건으로 요약 → 01 #8 · 09의 2행 (보관 당시와 내용이 다름)", saved)
        self.assertIn("요약 입력 → 같은 실행의 텍스트 파일 PART 5 #5", saved)
        self.assertIn("새로 보관한 기억 없음 → 01 #11", stopped)
        self.assertNotIn("요약 입력 →", stopped)
        self.assertEqual(next(row["value"] for row in rows if row["sequence"] == 8), stored)
        self.assertIn("RAW_DIGEST_REQUEST", self.export().read_text(encoding="utf-8"))
        # 최근 기록만 추려서 요약 요청이 잘리면 남은 응답을 입력으로 안내하지 않는다.
        tail = (log.directory / "000.jsonl").read_bytes().splitlines(keepends=True)[5:]
        with patch.object(self.debug, "REVIEW_ACTIVITY_BYTES", sum(map(len, tail))):
            with ZipFile(self.debug.export_collections(None, cold, None, review=True)) as bundle:
                guide = bundle.read("00_읽는법.txt").decode()
                self.assertIn("2건을 1건으로 요약 → 01 #8", guide)
                self.assertNotIn("요약 입력 →", guide)

    def test_review_marks_missing_digest_text_without_recreating_it_from_current_memory(self):
        for mode in ("detail", "summary"):
            with self.subTest(mode=mode), patch.dict(os.environ, AGI_ACTIVITY_LOG=mode):
                log = ActivityLog({})
                log.event("activity", "digest")
                log.event("model_request", dict(purpose="consolidation", messages=[dict(role="user", content="과거 입력")]))
                log.event("digest_result", dict(id="old", source_ids=["a", "b"], archive_excerpt="이전 발췌"))
                log.event("activity", "digest")
                log.event("digest_result", dict(id="one", source_ids=["one"], archive_text="옮긴 본문"))
                log.event("activity", "digest")
                log.event("digest_result", dict(id="cold", source_ids=["a", "b"], archive_text="재개한 본문", resumed=True))
                cold = Mock()
                cold.count.return_value = 1
                cold.get.return_value = dict(ids=["cold"], documents=["현재 본문"], metadatas=[{}])
                with ZipFile(self.debug.export_collections(None, cold, None, review=True)) as bundle:
                    _, old, one, resumed = bundle.read("00_읽는법.txt").decode().split("[작업 ")
                    rows = bundle.read("01_대화와_판단.jsonl").decode()
                self.assertIn("09에 같은 ID 없음", old)
                self.assertIn("1건을 그대로 보관", one)
                self.assertIn("중단된 보관 마무리", resumed)
                self.assertNotIn("2건을 1건으로 요약", resumed)
                self.assertNotIn("현재 본문", rows)
                if mode == "detail":
                    self.assertIn("발췌만 남음", old)
                    self.assertIn("요약 입력 →", old)
                else:
                    self.assertIn("당시 본문 없음", old)
                    self.assertNotIn("요약 입력 →", old)
                    self.assertNotIn("archive_text", resumed)
                    self.assertNotIn("본문", rows)
                    self.assertNotIn("이전 발췌", rows)

    def test_copied_log_is_not_mixed_in_and_missing_segments_are_reported(self):
        log = ActivityLog({})
        log.event("input", "첫 대화")
        first = log.directory / "000.jsonl"
        first.rename(log.directory / "복사본.jsonl")
        # 파일 번호가 세 자리를 넘는 분할 기록도 읽는다.
        log.segment = 999
        with patch.object(ActivityLog, "SEGMENT_BYTES", 1):
            log.event("input", "다음 대화")
        with ZipFile(self.debug.export_collections(None, None, None, review=True)) as bundle:
            review = bundle.read("00_읽는법.txt").decode()
        for text in (review, self.export().read_text(encoding="utf-8")):
            self.assertIn("다음 대화", text)
            self.assertNotIn("첫 대화", text)
            self.assertIn("파일 1개를 제외", text)
            self.assertIn("번호가 일부", text)

    def test_detail_export_keeps_latest_session_raw_rows_metadata_and_state(self):
        old = Path("activity_logs/20000101_000000_000000")
        old.mkdir(parents=True)
        (old / "000.jsonl").write_text("OLD_SESSION_ONLY\n", encoding="utf-8")
        with patch.object(ActivityLog, "SEGMENT_BYTES", 400):
            log = ActivityLog({"commit": "runtime-commit", "source_sha256": "runtime-fingerprint", "model": "fixture"})
            log.event("input", "77711 * exp(50)?")
            log.event("model_request", {"messages": [{"role": "user", "content": "77711 * exp(50)?"}]})
            log.event("tool", {"name": "calculate_math", "status": "success", "result": "4.0290865133202996e26"})
            assessment = {"embedding_view": "별도로 기록한 입력", "sources": [{"id": "emo_1", "excerpt": "근거 원문"}]}
            original_assessment = copy.deepcopy(assessment)
            log.event("thought_assessment", {"index": 2, "assessment": assessment})
            log.event("model_response", {"message": {"content": "계산 결과를 확인했어요."}, "eval_count": 17})
        self.assertEqual(assessment, original_assessment)
        segments = sorted(log.directory.glob("*.jsonl"))
        self.assertGreater(len(segments), 1)
        # Windows에서 남긴 줄바꿈도 원문 그대로 내보낸다.
        segments[0].write_bytes(segments[0].read_bytes().replace(b"\n", b"\r\n"))
        state_files = {
            "facts.json": b'{"factor": "0.37"}\r\n',
            "runtime_state.json": '{"body_state": {"asleep": false}, "note": "실행 중"}\n'.encode(),
            "recent_context.json": '[{"goal": "77711 * exp(50)?"}]'.encode(),
        }
        for name, data in state_files.items():
            Path(name).write_bytes(data)
        tables = [
            {"ids": ["hot_1"], "documents": ["사건 원문"], "metadatas": [{"kind": "episode", "surprise": 0.27}]},
            {"ids": ["cold_1"], "documents": ["보관 원문"], "metadatas": [{
                "review_text": "현재 해석", "review_evidence_id": "hot_1", "custom": "원래 메타데이터",
            }]},
            {"ids": ["emo_1"], "documents": ["정서 근거"], "metadatas": [{"valence": -0.25, "schema": "fixture"}]},
        ]
        original_tables = copy.deepcopy(tables)
        before = {path: path.read_bytes() for path in [*segments, *(Path(name) for name in state_files)]}
        output = self.export(*tables).read_bytes()
        text = output.decode("utf-8")
        for data in before.values():
            self.assertIn(data, output)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        self.assertEqual(tables, original_tables)
        for table in tables:
            self.assertIn(json.dumps(table["metadatas"][0], ensure_ascii=False, sort_keys=True), text)
            self.assertIn(table["documents"][0], text)
        self.assertIn('"commit": "exporter-commit"', text)
        self.assertIn('"commit": "runtime-commit"', text)
        self.assertIn("과거 기억의 생성 버전으로 해석하지 않습니다", text)
        self.assertIn("요청 1건, 응답 1건", text)
        self.assertNotIn("OLD_SESSION_ONLY", text)
        recorded = next(
            json.loads(line)["value"]["assessment"]
            for path in segments for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["kind"] == "thought_assessment"
        )
        self.assertEqual(recorded["sources"], assessment["sources"])
        self.assertNotIn("embedding_view", recorded)

    def test_missing_logs_and_state_are_reported_without_creating_fact_notepad(self):
        text = self.export().read_text(encoding="utf-8")
        self.assertIn("저장된 실행 기록 없음", text)
        self.assertIn("모델 호출 원문이 없습니다", text)
        for name in ("facts.json", "runtime_state.json", "recent_context.json"):
            self.assertIn(f"[{name} · 없음]", text)
            self.assertFalse(Path(name).exists())
        self.assertFalse(Path("activity_logs").exists())

    def test_dump_distinguishes_missing_values_from_zero_and_averages(self):
        table = dict(ids=["a", "b"], documents=["원문", "요약"], metadatas=[
            {"kind": "episode", "surprise": 0},
            {"kind": "consolidated", "emotion": "CALM", "arousal": 0.3, "surprise": 0.18},
        ])
        text = self.export(None, table, None).read_text(encoding="utf-8")
        self.assertIn("놀람 0\n", text)
        self.assertNotIn("유쾌도 0", text)
        self.assertNotIn("RPE=0", text)
        self.assertIn("마지막 정서 CALM | 묶은 기록의 평균 각성도 0.3 · 놀람 0.18", text)

    def test_summary_omits_review_and_assessment_source_text_without_changing_app_values(self):
        assessment = {"embedding_view": "OMIT_EMBEDDING", "sources": [{"excerpt": "OMIT_SOURCE"}], "surprise": 0.2}
        review = {"status": "unchanged", "memory_id": "mem_1", "original_time": "2026-12-10"}
        for key in ("original_text", "original_excerpt", "evidence_excerpt", "evidence_summary", "review_evidence_excerpt", "review_input"):
            review[key] = "OMIT_" + key
        original = copy.deepcopy((assessment, review))
        with patch.dict(os.environ, {"AGI_ACTIVITY_LOG": "summary"}):
            log = ActivityLog({"commit": "runtime-summary"})
            log.event("model_request", {"messages": ["OMIT_REQUEST"], "model": "fixture"})
            log.event("model_response", {"message": "OMIT_RESPONSE", "eval_count": 2})
            log.event("cold_review_done", review)
            log.event("thought_assessment", {"index": 1, "assessment": assessment})
            text = self.export().read_text(encoding="utf-8")
        self.assertEqual((assessment, review), original)
        self.assertNotIn("OMIT_", text)
        self.assertIn("요약 기록에는 모델 요청·응답 원문이 저장되지 않습니다", text)
        self.assertIn("요청 0건, 응답 0건", text)
        self.assertIn('"original_time": "2026-12-10"', text)
        self.assertIn('"surprise": 0.2', text)

    def test_corrupt_and_incomplete_lines_are_preserved_with_visible_limitations(self):
        log = ActivityLog({"commit": "runtime-corrupt"})
        segment = log.directory / "000.jsonl"
        broken = b'not-json\n{"time": "incomplete'
        with segment.open("ab") as file:
            file.write(broken)
        before = segment.read_bytes()
        output = self.export().read_bytes()
        self.assertIn(before, output)
        text = output.decode("utf-8")
        self.assertIn("JSON 또는 기록 형식 오류 2행", text)
        self.assertIn("작성 중이거나 불완전한 기록", text)
        self.assertEqual(segment.read_bytes(), before)

    def test_append_after_snapshot_does_not_mix_later_rows_into_export(self):
        log = ActivityLog({"commit": "runtime-append"})
        segment = log.directory / "000.jsonl"
        before = segment.read_bytes()
        original_writer = self.debug._write_activity_snapshot

        def append_then_write(file, snapshot):
            log.event("input", "AFTER_EXPORT_STARTED")
            original_writer(file, snapshot)

        with patch.object(self.debug, "_write_activity_snapshot", side_effect=append_then_write):
            output = self.export().read_bytes()
        self.assertIn(before, output)
        self.assertNotIn(b"AFTER_EXPORT_STARTED", output)
        self.assertIn(b"AFTER_EXPORT_STARTED", segment.read_bytes())

    def test_unreadable_log_fails_atomically_instead_of_publishing_partial_dump(self):
        log = ActivityLog({"commit": "runtime-invalid-encoding"})
        segment = log.directory / "000.jsonl"
        with segment.open("ab") as file:
            file.write(b"\xff\n")
        before = segment.read_bytes()
        with self.assertRaises(UnicodeDecodeError):
            self.export()
        self.assertEqual(list(Path("debug_dumps").iterdir()), [])
        self.assertEqual(segment.read_bytes(), before)

    def test_state_read_error_is_distinct_from_absence_and_bad_json_keeps_original(self):
        Path("facts.json").mkdir()
        Path("runtime_state.json").write_text('{"unfinished":', encoding="utf-8")
        text = self.export().read_text(encoding="utf-8")
        self.assertIn("[facts.json · 읽기 오류]", text)
        self.assertIn("[runtime_state.json · JSON 형식 오류 · 원문 포함]", text)
        self.assertIn('{"unfinished":', text)
        self.assertIn("[recent_context.json · 없음]", text)

    def test_copied_source_inside_another_repo_does_not_report_parent_revision(self):
        root = Path("copy")
        root.mkdir()
        (root / "main.py").write_text("source", encoding="utf-8")
        with patch("activity_log.subprocess.check_output", return_value="parent-commit") as git:
            identity = source_identity(root)
        git.assert_not_called()
        self.assertIsNone(identity["commit"])
        self.assertIsNone(identity["dirty"])
        self.assertEqual(identity["source_file_count"], 1)

    def test_source_fingerprint_works_without_git_and_excludes_user_data(self):
        root = Path("source")
        (root / "web").mkdir(parents=True)
        (root / "tests").mkdir()
        for name in ("main.py", "web/app.js", "web/index.html", "environment_cpu.yml", "pyproject.toml"):
            (root / name).write_text("source", encoding="utf-8")
        (root / "facts.json").write_text('{"fact": "before"}', encoding="utf-8")
        (root / "tests/test_fixture.py").write_text("test data", encoding="utf-8")
        with patch("activity_log.subprocess.check_output", side_effect=FileNotFoundError("git")):
            before = source_identity(root)
            (root / "facts.json").write_text('{"fact": "after"}', encoding="utf-8")
            (root / "tests/test_fixture.py").write_text("changed test data", encoding="utf-8")
            self.assertEqual(source_identity(root), before)
            (root / "main.py").write_text("changed source", encoding="utf-8")
            changed = source_identity(root)
        self.assertEqual(before["source_file_count"], 5)
        self.assertIsNone(before["commit"])
        self.assertIsNone(before["dirty"])
        self.assertIsNone(before["modified_files"])
        self.assertEqual(len(before["source_sha256"]), 64)
        self.assertNotEqual(before["source_sha256"], changed["source_sha256"])


if __name__ == "__main__":
    unittest.main()
