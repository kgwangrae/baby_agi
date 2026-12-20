"""사용자 기억이나 모델 없이 로컬 앱의 입출력·종료·기록 보호를 확인한다."""

from contextlib import chdir, contextmanager, redirect_stdout
from io import BytesIO, StringIO
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.error import URLError
from unittest.mock import Mock, patch

from app import LocalServer
from interaction import single_runtime
from web import records
from web.session import Session


def _read_with_index_update(key, page, *, db_root=None):
    # 일부 Chroma 버전은 목록을 읽으려고 DB를 여는 순간에도 기존 색인을 다시 쓴다.
    def open_collection(folder, name):
        index = Path(folder) / "index.bin"
        original = index.read_text(encoding="utf-8")
        index.write_text("갱신", encoding="utf-8")
        collection = Mock()
        collection.count.return_value = 1
        collection.get.return_value = dict(ids=["1"], documents=[original], metadatas=[{}])
        return collection

    with patch("web.diagnostics.existing_collection", open_collection):
        return records.read_page(key, page, db_root=db_root)


class LocalAppTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix="Baby 시험 "))
        self.enterContext(chdir(folder))
        self.session = Session()

    def test_settings_persist_only_after_a_valid_successful_save(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            sys.modules.pop("main", None)
            import main

            state, scheduler = main.RuntimeState(), main.RestScheduler()
            emotion = object.__new__(main.EmotionEngine)
            emotion.load_state(0, 0, 0)
            memory = object.__new__(main.MemoryManager)
            cortex = main.ReasoningEngine()
            owners, specs = main.experiment.controls(state.body_state, emotion, memory, scheduler, cortex)
            ui = Mock()

            def change(values):
                main._change_settings(ui, state, SimpleNamespace(enabled=False), emotion, owners, specs, values)

            for invalid in (True, float("nan"), 21):
                change({"SLEEP_SPEED": invalid})
            change({"SIMILAR_EMOTION_COUNT": 1.5})
            change({"POSITIVE_MOOD_HALF_LIFE": 0})
            change({"NUM_CTX": 1})
            change({"NUM_CTX": 4096.5})
            change({"REQ_TIMEOUT": 601})
            change({"COMPRESS_TIMEOUT": 601})
            change({"RECENT_STEP_LIMIT": 1.5})
            change({"RECENT_STEP_LIMIT": 25})
            change({"RECENT_ACTIVITY_SECONDS": -1})
            change({"MAX_REASONING_CALLS": 0})
            change({"MAX_REASONING_CALLS": 1.5})
            change({"MAX_TURN_SECONDS": -5})
            change({"MAX_CALL_TOKENS": 4097})
            change({"CONTACT_PREFERENCE_IN_PROMPT": 0.5})
            change({"CONTACT_PREFERENCE": -1.1})
            change({"CONTACT_PREFERENCE": 1.1})
            change({"unknown": 1})
            self.assertFalse(main.RUNTIME_STATE_PATH.exists())
            overrides = {"SLEEP_SPEED": 5, "MIN_SLEEP_FATIGUE": 0.7, "SIMILAR_EMOTION_COUNT": 3, "INITIAL_EPISODE_COUNT": 3,
                         "POSITIVE_MOOD_HALF_LIFE": 600, "NUM_CTX": 8192, "REQ_TIMEOUT": 90,
                         "COMPRESS_TIMEOUT": 60, "MAX_REASONING_CALLS": 3, "MAX_TURN_SECONDS": 20,
                         "MAX_CALL_TOKENS": 512, "RECENT_STEP_LIMIT": 2, "RECENT_ACTIVITY_SECONDS": 0}
            change(overrides)
            saved = main.RuntimeState.load()
            self.assertEqual(saved.settings, overrides)
            self.assertEqual(emotion.SIMILAR_EMOTION_COUNT, 3)
            self.assertEqual(memory.INITIAL_EPISODE_COUNT, 3)
            self.assertEqual(emotion.POSITIVE_MOOD_HALF_LIFE, 600)
            self.assertEqual((cortex.NUM_CTX, cortex.REQ_TIMEOUT, cortex.COMPRESS_TIMEOUT), (8192, 90, 60))
            # 다음 루프가 다시 저장하기 전에도 화면과 파일의 몸 상태는 적용값과 맞아야 한다.
            snapshot = Session().snapshot(0)
            self.assertIn("수면 5배속", snapshot["saved_conditions"])
            self.assertEqual(snapshot["state"]["body_state"], state.body_state.to_dict())
            self.assertEqual(saved.setting_log[-1]["changes"]["SLEEP_SPEED"], [1, 5])
            self.assertEqual(main.RestScheduler().SLEEP_SPEED, 1)
            with patch.object(main, "_write_runtime_state", side_effect=OSError("저장 실패")):
                change({})
            self.assertEqual(scheduler.SLEEP_SPEED, 5)
            self.assertEqual(state.body_state.MIN_SLEEP_FATIGUE, 0.7)
            self.assertEqual(state.setting_log, saved.setting_log)
            self.assertEqual(state.settings, saved.settings)
            self.assertEqual(cortex.NUM_CTX, 8192)
            self.assertEqual((cortex.RECENT_STEP_LIMIT, cortex.RECENT_ACTIVITY_SECONDS), (2, 0))
            self.assertEqual((cortex.MAX_REASONING_CALLS, cortex.MAX_TURN_SECONDS, cortex.MAX_CALL_TOKENS), (3, 20, 512))
            change({})
            self.assertEqual(scheduler.SLEEP_SPEED, 1)
            self.assertEqual(emotion.SIMILAR_EMOTION_COUNT, main.EmotionEngine.SIMILAR_EMOTION_COUNT)
            self.assertEqual(main.RuntimeState.load().settings, {})
            self.assertEqual((cortex.NUM_CTX, cortex.REQ_TIMEOUT, cortex.COMPRESS_TIMEOUT), (0, 300, 300))
            self.assertEqual((cortex.RECENT_STEP_LIMIT, cortex.RECENT_ACTIVITY_SECONDS), (8, 300))
            self.assertEqual((cortex.MAX_REASONING_CALLS, cortex.MAX_TURN_SECONDS, cortex.MAX_CALL_TOKENS), (12, 300, 2048))

    def test_only_sleeping_rest_uses_the_selected_speed(self):
        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}):
            sys.modules.pop("main", None)
            import main

            state, scheduler, emotion = main.RuntimeState(), main.RestScheduler(), Mock()
            scheduler.SLEEP_SPEED = 5
            self.assertEqual(main._advance_rest(state, emotion, scheduler, 3, 100), 3)
            state.body_state.mark_sleeping("manual")
            state.recent_activity.append((100, {"thought": "바로 전 생각"}))
            scheduler.digest_retry_at = 150
            self.assertEqual(main._advance_rest(state, emotion, scheduler, 3, 103), 15)
            emotion.recover.assert_called_with(15)
            self.assertEqual(scheduler.digest_retry_at, 138)
            self.assertFalse(main._recent_activity_context(state, 103, "", limit=8, seconds=10, pending_tool={}))

    def start(self):
        self.session.action(dict(action="start", id="start", observe=False))
        self.session.report("state", {"body_state": {}, "eyes_enabled": False})

    def test_cold_review_has_its_own_cancelable_activity_and_result(self):
        self.start()
        self.session.report("activity", "cold_review")
        snapshot = self.session.snapshot(0)
        self.assertEqual(snapshot["activity"], "cold_review")
        self.session.action(dict(action="cancel", id="cancel-review", turn=snapshot["turn"]))
        self.assertTrue(self.session.should_interrupt_idle())
        self.session.report("cold_review_done", {"status": "interrupted"})
        result = self.session.snapshot(0)["events"][-1]
        self.assertEqual(result["kind"], "cold_review_done")
        self.assertEqual(result["turn"], snapshot["turn"])
        self.assertEqual(result["value"]["status"], "interrupted")
        self.session.wait(0)
        self.assertEqual(self.session.snapshot(0)["activity"], "")
        self.assertFalse(self.session.cancellation_requested())

    def test_retry_reconnect_and_quit_preserve_each_accepted_input_once(self):
        self.start()
        send = dict(action="send", id="1", text="안녕\n두 번째 줄")
        with patch("web.session.datetime") as clock:
            clock.now.return_value.strftime.return_value = "2026-12-19 23:59:00"
            self.session.action(send)
        self.session.action(send)
        self.session.action(dict(action="send", id="2", text="/화면 끄기"))
        self.session.action(dict(action="quit", id="3"))
        with self.assertRaises(ValueError):
            self.session.action(dict(action="send", id="4", text="종료 후"))
        self.assertTrue(self.session.wait(0))
        self.assertEqual(self.session.get_and_clear(), send["text"])
        self.assertEqual(self.session.input_time, "2026-12-19 23:59:00")
        self.session.report("baby", "반가워")
        first = self.session.snapshot(0)
        self.assertEqual(self.session.snapshot(0), first)
        self.assertFalse(self.session.snapshot(first["events"][-1]["id"])["events"])
        self.assertEqual(self.session.get_and_clear(), "/화면 끄기")
        self.assertIsNone(self.session.get_and_clear())

    def test_cancel_only_applies_to_the_displayed_turn(self):
        self.start()
        for i in (1, 2):
            self.session.action(dict(action="send", id=str(i), text="계속"))
            self.session.get_and_clear()
            if i == 1:
                turn = self.session.snapshot(0)["turn"]
                self.session.action(dict(action="cancel", id="stop", turn=turn))
                self.assertEqual(self.session.interruption(autonomous=False), "cancel")
                self.session.wait(0)
        with self.assertRaises(ValueError):
            self.session.action(dict(action="cancel", id="late", turn=turn))
        self.assertFalse(self.session.interruption(autonomous=False))

    def test_snapshot_keeps_unread_result_until_next_publication(self):
        self.start()
        state = dict(
            body_state={"asleep": True, "sleep_source": "manual"},
            eyes_enabled=False,
            last_experience={"model_read": False},
        )
        self.session.report("state", state)
        state["last_experience"]["model_read"] = True
        self.assertFalse(self.session.snapshot(0)["state"]["last_experience"]["model_read"])

    def test_failed_reply_stays_a_system_notice_after_restart(self):
        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            state = main.RuntimeState()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = SimpleNamespace(memories=[], errors=[])
            cortex = main.ReasoningEngine()
            cortex.process = Mock()
            cortex.process.return_value = SimpleNamespace(
                status="truncated", error="cut short", error_notice="", prompt_tokens=1, generated_tokens=1, burden=None,
            )
            main._run_reasoning_cycle(
                eye=SimpleNamespace(enabled=False), emotion_net=emotion, hippocampus=memories,
                notepad=Mock(), cortex=cortex, runtime_state=state, stimulus=main.Stimulus("user", "확인해 줘"),
            )
            saved = main.RuntimeState.load()
            self.assertTrue(saved.last_notice)
            self.assertEqual(saved.last_response, "")
            turns = main._load_recent_context()
            self.assertIn("System notice: " + saved.last_notice, main._format_recent_context(turns))
            self.session.report("history", turns)
            events = self.session.snapshot(0)["events"]
            self.assertEqual(events[-1]["kind"], "notice")
            self.assertEqual(events[-1]["value"], saved.last_notice)
            self.assertFalse(any(event["kind"] == "baby" for event in events))

    @contextmanager
    def main_with_memory(self):
        modules = {"emotion": Mock(), "chromadb": Mock(), "sentence_transformers": Mock()}
        with patch.dict(sys.modules, modules), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            sys.modules.pop("memory", None)
            import main

            yield main

    def test_response_timeout_records_which_limit_applied(self):
        with self.main_with_memory() as main:
            for seconds, error, reason in (
                (5, TimeoutError(), "time_limit"),
                (600, URLError(TimeoutError()), "timeout"),
                (5, URLError(ConnectionRefusedError()), "error"),
            ):
                engine = main.ReasoningEngine()
                engine.MAX_TURN_SECONDS = seconds
                emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
                emotion.evaluate.return_value = ("", 0.0, 0.0)
                memories = Mock()
                memories.retrieve_memory.return_value = main.MemoryRetrieval()
                events = {}
                engine.trace = events.__setitem__
                with (self.subTest(reason=reason), patch("urllib.request.urlopen", side_effect=error) as send,
                      self.assertLogs("baby", level="WARNING") as logs):
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine,
                        main.RuntimeState(), main.Stimulus("user", "확인"), report=events.__setitem__,
                    )
                    self.assertEqual(events["finish"]["reason"], reason)
                    self.assertEqual(events["stopped"]["reason"], reason)
                    send.assert_called_once()
                    self.assertEqual(bool(logs.records[0].exc_info), reason == "error")
                    if reason != "error":
                        applied = send.call_args.kwargs["timeout"]
                        self.assertEqual(applied, min(engine.REQ_TIMEOUT, events["model_error"]["remaining_seconds"]))
                        self.assertEqual(events["model_error"]["status"], reason)
                        self.assertEqual(events["model_error"]["timeout_seconds"], applied)
                        self.assertIn(f"{applied:.2f}초", events["inference"]["error"])
                    self.assertEqual(main.RuntimeState.load().last_notice, main._stopped_task_notice("확인", reason, []))

    def test_dream_cue_keeps_its_source_when_dad_speaks(self):
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:
            prediction = {"JOY": 0.2, "SAD": 0.1, "ANG": 0.0}
            state = main.RuntimeState(previous_expected_emotions=prediction, last_response="이따 봐요")
            state.body_state.mark_sleeping("manual")
            engine = ReasoningEngine(body_state=state.body_state)
            emotion = Mock(arousal=0.1, mood=0.2, valence=0.3)
            emotion.evaluate.return_value = ("", 0.1, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            eye, notepad = SimpleNamespace(enabled=False), main.FactNotepad()
            outputs = [
                dict(thought="우산이 날아갔다", response="하늘에 있어요"),
                dict(thought="창문을 확인하자", response="일어났어요", expect=prediction),
            ]
            requests = []

            def reply(request, *, data, **kwargs):
                requests.append(json.loads(data)["messages"])
                return BytesIO(json.dumps(dict(done=True, eval_count=20,
                    message=dict(content=json.dumps(outputs[len(requests) - 1])))).encode())

            with patch("urllib.request.urlopen", side_effect=reply), redirect_stdout(StringIO()):
                main._run_reasoning_cycle(eye, emotion, memories, notepad, engine, state,
                    main.Stimulus("dream", "[Dream] 우산을 폈던 기억", source_ids=["mem_old"]),
                    report=self.session.report)
                self.assertEqual(state.last_response, "이따 봐요")
                self.assertEqual(state.previous_expected_emotions, prediction)
                self.assertEqual(main._load_recent_context(), [])
                self.assertFalse(main.RuntimeState.load().recall_cue)
                dream_events = self.session.snapshot(0)["events"]
                self.assertFalse(any(e["kind"] == "baby" for e in dream_events))
                finish = next(e["value"] for e in dream_events if e["kind"] == "finish")
                self.assertEqual(finish["dream_response"], "하늘에 있어요")
                main._set_sleep_state(state, asleep=False, source="manual")
                main._run_reasoning_cycle(eye, emotion, memories, notepad, engine, state,
                    main.Stimulus("user", "잘 잤어?"), report=self.session.report)
            self.assertIn("[Dream thought] 우산이 날아갔다", requests[1][0]["content"])
            self.assertNotIn("하늘에 있어요", requests[1][0]["content"])
            self.assertIn("잘 잤어?", requests[1][1]["content"])
            calls = [e["value"] for e in self.session.snapshot(0)["events"] if e["kind"] == "inference"]
            self.assertEqual(calls[1]["initial_context"]["cue"], "[Dream thought] 우산이 날아갔다")
            self.assertFalse(state.recall_cue_from_dream)
            self.assertEqual(main._load_recent_context()[-1]["baby"], "일어났어요")

    def test_blocked_dream_write_only_passes_the_refusal_as_an_observation(self):
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:
            state = main.RuntimeState()
            state.body_state.mark_sleeping("manual")
            engine = ReasoningEngine(body_state=state.body_state)
            emotion = Mock(arousal=0.1, mood=0.2, valence=0.3)
            emotion.evaluate.return_value = ("", 0.1, 0.0)
            notepad = main.FactNotepad()
            imagined = "우산으로 날아가는 법"
            state.recall_cue = imagined
            request = {"name": "write_fact", "args": {"key": "어제", "value": imagined}}
            outputs = [
                {"thought": imagined, "response": "", "tool": request, "expect": {"JOY": 0.8, "SAD": 0, "ANG": 0}},
                {"thought": "다시 쉬자", "response": ""},
            ]
            with patch.object(engine, "process", side_effect=[
                engine._parse_response(json.dumps(out), allow_silence=True) for out in outputs
            ]):
                main._run_reasoning_cycle(SimpleNamespace(enabled=False), emotion, Mock(), notepad, engine, state,
                    main.Stimulus("dream", "[Dream] 우산"))
            observations = [call.kwargs["observation"] for call in emotion.evaluate.call_args_list
                            if call.kwargs.get("observation")]
            self.assertEqual(len(observations), 1)
            self.assertIn("blocked", observations[0])
            self.assertIn("manual sleep", observations[0])
            self.assertNotIn(imagined, observations[0])
            self.assertNotIn(imagined, notepad.get_all())

    def test_restart_keeps_an_unread_calculation_but_not_the_dream_or_blocked_write(self):
        with self.main_with_memory() as main:
            eye, pad = SimpleNamespace(enabled=False), main.FactNotepad()
            emotion = Mock(arousal=0.1, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.1, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            write = dict(name="write_fact", args=dict(key="꿈속 열쇠", value="옥상 서랍"))
            calc = dict(name="calculate_math", args=dict(expression="137 * 63"))
            for sleep, tool, status in (("manual", write, "blocked"), ("auto", calc, "success")):
                with self.subTest(sleep=sleep):
                    state, events = main.RuntimeState(), {}
                    state.body_state.mark_sleeping(sleep)
                    engine = main.ReasoningEngine(body_state=state.body_state)
                    proposal = dict(message=dict(content=json.dumps(dict(thought="구름 위의 집", tool=tool))))
                    with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(proposal).encode())) as request:
                        main._run_reasoning_cycle(
                            eye, emotion, memories, pad, engine, state, main.Stimulus("dream", "[Dream] 이사"),
                            interruption=lambda: "input" if "tool" in events else "", report=events.__setitem__,
                        )
                    menu = json.loads(request.call_args.kwargs["data"])["messages"][0]["content"]
                    self.assertNotIn("write_fact", menu)
                    self.assertEqual("calculate_math" in menu, sleep == "auto")
                    self.assertEqual(events["tool"]["status"], status)
                    self.assertNotIn("옥상 서랍", pad.get_all())
                    self.assertNotIn("구름 위의 집", Path("runtime_state.json").read_text(encoding="utf-8"))
                    restored = main.RuntimeState.load()
                    restored.body_state.mark_awake()
                    # 도구의 반환값은 기존 일을 자동으로 재개하거나, 새로운 회상을 막는 신호가 아니다.
                    memories.sample_recall_seed.return_value = ("새 단서", ["mem_next"])
                    next_input = main._collect_input(eye, memories, restored, main.InputQueue(), "")
                    self.assertEqual(next_input.origin, "recall")
                    reply = dict(message=dict(content='{"thought":"인사를 건넸으니 나도 인사하자","response":"안녕"}'))
                    with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(reply).encode())) as send:
                        main._run_reasoning_cycle(
                            eye, emotion, memories, pad, main.ReasoningEngine(body_state=restored.body_state),
                            restored, main.Stimulus("user", "잘 잤어?"),
                        )
                    prompt = json.loads(send.call_args.kwargs["data"])["messages"][0]["content"]
                    self.assertNotIn("구름 위의 집", prompt)
                    self.assertNotIn("옥상 서랍", prompt)
                    if status == "success":
                        self.assertEqual(prompt.count(str(137 * 63)), 1)
                    # 같은 실행에서는 중단된 결과를 읽은 뒤 다시 말을 걸어도 맥락이 이어진다.
                    state.body_state.mark_awake()
                    with patch("urllib.request.urlopen", side_effect=[BytesIO(json.dumps(reply).encode()) for _ in range(2)]) as send:
                        for message in ("지금은?", "그다음은?"):
                            main._run_reasoning_cycle(eye, emotion, memories, pad, engine, state, main.Stimulus("user", message))
                            current = json.loads(send.call_args.kwargs["data"])["messages"][0]["content"]
                            self.assertNotIn("옥상 서랍", current)
                            self.assertEqual(current.count(str(137 * 63)), int(status == "success"))

    def test_missing_reason_stops_before_a_write_or_another_call(self):
        with self.main_with_memory() as main:
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories, events = Mock(), {}
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            write = dict(name="write_fact", args=dict(key="위치", value="다락방"))
            reply = json.dumps(dict(message=dict(content=json.dumps(dict(thought=" ", tool=write))))).encode()
            with patch("urllib.request.urlopen", return_value=BytesIO(reply)) as send:
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), main.ReasoningEngine(),
                    main.RuntimeState(), main.Stimulus("user", "위치를 저장해 줘"), report=events.__setitem__,
                )
            send.assert_called_once()
            memories.retrieve_memory.assert_called_once()
            self.assertEqual(events["finish"]["reason"], "invalid")
            self.assertIn("이유", events["stopped"]["detail"])
            self.assertFalse({"tool", "recall", "baby", "quiet"} & events.keys())
            self.assertNotIn("위치", main.FactNotepad().facts)
            self.assertFalse(main.RuntimeState.load().pending_writes)

    def test_failed_emotion_check_blocks_a_write_even_with_a_reason(self):
        with self.main_with_memory() as main:
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.to_prompt_token.return_value = ""
            emotion.evaluate.side_effect = RuntimeError("정서 조회 실패")
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            pad, engine, events = main.FactNotepad(), main.ReasoningEngine(), {}
            write = dict(name="write_fact", args=dict(key="위치", value="다락방"))
            replies = [dict(thought="위치를 잊기 전에 적어 두자", tool=write),
                       dict(thought="저장이 막힌 걸 알려야겠다", response="기록하지 못했어요")]
            with patch.object(engine, "process", side_effect=[engine._parse_response(json.dumps(r)) for r in replies]):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, pad, engine, main.RuntimeState(),
                    main.Stimulus("user", "적어 둬"), report=events.__setitem__,
                )
            self.assertEqual(events["tool"]["status"], "blocked")
            self.assertNotIn("다락방", pad.get_all())

    def test_direct_notepad_edit_keeps_the_source_without_copying_the_value_into_chat(self):
        with self.main_with_memory() as main:

            state = main.RuntimeState(previous_expected_emotions={"JOY": 0.2})
            notepad = main.FactNotepad()

            def send(message):
                return main._handle_command(
                    message, Mock(), Mock(), Mock(), notepad, state, refresh_model=Mock(), report=self.session.report,
                )

            self.assertFalse(send("아기 이름은 다람이야"))
            with redirect_stdout(StringIO()) as output:
                self.assertTrue(send("/사실 저장 아기 이름 = Robin!"))
                self.assertTrue(send("/사실"))
            self.assertNotIn("Robin", output.getvalue())
            self.assertIn("Robin!", self.session.snapshot(0)["events"][-1]["value"])
            with patch.object(notepad, "_save", side_effect=OSError("full")):
                self.assertTrue(send("/facts set Baby name = Kim"))
                self.assertIn("저장하지 못", self.session.snapshot(0)["events"][-1]["value"])
            self.assertTrue(send("/사실 저장 아기 이름"))
            self.assertTrue(send("/사실 저장 아기 이름 = 나루\n다음 대화"))
            self.assertTrue(send("/사실 저장 아기 이름 = 나루漢"))
            state.body_state.asleep = True
            state.body_state.sleep_source = "manual"
            self.assertTrue(send("/사실 저장 아기 이름 = 다람"))
            self.assertEqual(main.FactNotepad().facts["아기 이름"], "Robin!")
            self.assertEqual(state.previous_expected_emotions, {"JOY": 0.2})
            turns = main._load_recent_context()
            self.assertEqual(len(turns), 1)
            self.assertIn("아기 이름", turns[0]["notice"])
            self.assertNotIn("Robin", main._format_recent_context(turns))
            self.assertFalse(turns[0]["baby"] or turns[0]["thought"])

    def test_writes_never_replace_a_different_entry_after_text_cleanup(self):
        with self.main_with_memory() as main:
            pad = main.FactNotepad()
            pad.add_fact("가람", "천 원")
            pad.add_fact("가람171", "천 원")
            before = Path("facts.json").read_bytes()
            for key, value in (("가람北", "원"), ("가람", "원北"), ("가람<FACT>", "원")):
                with self.subTest(key=key, value=value):
                    main._save_user_fact(f"{key} = {value}", pad, main.BodyState(), Mock())
                    result = main._execute_requested_tool("write_fact", dict(key=key, value=value), pad)
                    self.assertEqual(result.status, "blocked")
                    self.assertEqual(Path("facts.json").read_bytes(), before)
                    self.assertEqual(pad.facts["가람"], "천 원")
            result = main._execute_requested_tool("write_fact", dict(key="가람17¹", value="10²원"), pad)
            self.assertEqual(result.status, "success")
            self.assertEqual(main.FactNotepad().facts, {"가람": "천 원", "가람171": "천 원", "가람17¹": "10²원"})

            for args in (dict(title="가람北", content="17"), dict(title="표", content="가람北")):
                self.assertEqual(main._execute_requested_tool("write_diary_file", args, pad).status, "blocked")
            self.assertFalse(Path("diary").exists())
            note = "“17¹”과 171\n  10²원"
            result = main._execute_requested_tool("write_diary_file", dict(title="표", content=note), pad)
            self.assertEqual(result.status, "success")
            self.assertIn(note, main._read_diary_file("latest"))

    def test_unreadable_screen_does_not_replace_or_retrigger_last_observation(self):
        with self.main_with_memory() as main:
            eye = main.VisualObserver()
            state = main.RuntimeState(last_visual_summary="[OCR fallback] Visible text: 17¹")
            memories = Mock()
            memories.sample_recall_seed.return_value = ("", [])
            ui = Mock()
            ui.should_interrupt_idle.return_value = False
            with (
                patch.object(eye, "capture_display", side_effect=[[], ["a"], ["a"], ["a"], ["b"]]),
                patch.object(eye, "_load_model"),
                patch.object(eye, "_get_screen_text", side_effect=[[], ["漢"], ["17¹"], ["171"]]),
            ):
                inputs = [main._collect_input(eye, memories, state, ui, user_message="") for _ in range(5)]
                self.assertEqual(inputs[:4], [None] * 4)
                self.assertEqual(inputs[4].screen, "[OCR fallback] Visible text: 171")

    def test_dream_without_a_new_memory_carries_the_cue_without_evaluating_it_again(self):
        with self.main_with_memory() as main:
            eye = SimpleNamespace(enabled=False)
            state = main.RuntimeState()
            state.body_state.mark_sleeping("manual")
            main._remember_thought_cue(state, "창문을 열었다", from_dream=True)
            memories, ui = Mock(), Mock()
            memories.sample_recall_seed.return_value = ("", [])
            ui.should_interrupt_idle.return_value = False
            stimulus = main._collect_input(eye, memories, state, ui, user_message="")
            self.assertEqual(stimulus.origin, "dream")
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.to_prompt_token.return_value = ""
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            output = dict(thought="바람이 분다", response="", continue_thinking=False)
            reply = dict(message=dict(content=json.dumps(output)))
            with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(reply).encode())) as send:
                main._run_reasoning_cycle(
                    eye, emotion, memories, main.FactNotepad(), main.ReasoningEngine(body_state=state.body_state),
                    state, stimulus,
                )
            messages = json.loads(send.call_args.kwargs["data"])["messages"]
            self.assertEqual("".join(m["content"] for m in messages).count("창문을 열었다"), 1)
            emotion.evaluate.assert_called_once()
            self.assertEqual(emotion.evaluate.call_args.kwargs["internal_thought"], "바람이 분다")

    def test_dream_storage_pairs_the_thought_with_its_own_observation(self):
        with self.main_with_memory() as main:
            state = main.RuntimeState()
            state.body_state.mark_sleeping("manual")
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval([main.RetrievedMemory("later", "두 번째")])
            engine = main.ReasoningEngine()
            emotion = Mock(arousal=0.1, mood=0.2, valence=0.3)
            emotion.evaluate.side_effect = [("단서", 0.1, 0.0), ("처음", 0.7, 0.8), ("마지막", 0.2, 0.1)]
            outputs = [dict(thought="바닥이 달랐다", recall_query="다른 곳은?"),
                       dict(thought="하늘이 맑다", response="", continue_thinking=False)]
            with patch.object(engine, "process", side_effect=[
                engine._parse_response(json.dumps(out), allow_silence=True) for out in outputs
            ]):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine, state,
                    main.Stimulus("dream", "[Dream] 경사로", source_ids=["seed"]),
                )
            self.assertEqual(state.recall_cue, "하늘이 맑다")
            state.body_state.mark_awake()
            main._retain_dream_on_waking(state, memories)
            main._retain_dream_on_waking(state, memories)
            memories.store_memory.assert_called_once()
            saved = memories.store_memory.call_args.kwargs
            self.assertEqual(saved["emotion_token"], "처음")
            self.assertIn("바닥이 달랐다", saved["content"])
            self.assertNotIn("하늘이 맑다", saved["content"])
            self.assertEqual(saved["source_ids"], ["seed"])

    def test_saved_numeric_fact_reaches_the_next_model_request_and_restart(self):
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:
            notepad = main.FactNotepad()
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            outputs = [
                dict(thought="다음에도 쓸 연도라 저장하자",
                     tool=dict(name="write_fact", args=dict(key="기준 연도", value="2026"))),
                dict(thought="저장을 확인했으니 알리자", response="기록했어요"),
            ]
            replies = [BytesIO(json.dumps(dict(done=True, message=dict(content=json.dumps(o)))).encode()) for o in outputs]
            with patch("urllib.request.urlopen", side_effect=replies) as send:
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, notepad, ReasoningEngine(),
                    main.RuntimeState(), main.Stimulus("user", "기준 연도를 적어 줘"), report=self.session.report,
                )
            system, action = json.loads(send.call_args_list[1].kwargs["data"])["messages"]
            self.assertIn("- 기준 연도: 2026", system["content"])
            self.assertIn("fact saved: 기준 연도 = 2026", action["content"])
            self.assertEqual(main.FactNotepad().facts["기준 연도"], "2026")
            tools = [e["value"] for e in self.session.snapshot(0)["events"] if e["kind"] == "tool"]
            self.assertEqual([item["status"] for item in tools], ["success"])

    def test_blocked_tool_keeps_the_reason_for_the_final_call(self):
        from reasoning import ReasoningEngine

        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            engine = ReasoningEngine()
            reply = engine._parse_response(json.dumps({"thought": "검산이 필요하다", "tool": {"name": "calculate_math"}}))
            for can_think, calls, reason in ((False, 12, "rest"), (True, 1, "budget")):
                state = main.RuntimeState()
                emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
                emotion.evaluate.return_value = ("", 0.0, 0.0)
                memories = Mock()
                memories.retrieve_memory.return_value = SimpleNamespace(memories=[], errors=[])
                events = {}
                with (
                    patch.object(type(state.body_state), "can_think", can_think),
                    patch.object(engine, "MAX_REASONING_CALLS", calls),
                    patch.object(engine, "process", return_value=reply) as process,
                ):
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=False), emotion, memories, Mock(), engine, state,
                        main.Stimulus("user", "계산"), report=events.__setitem__,
                    )
                self.assertFalse(process.call_args.kwargs["allow_continuation"])
                self.assertEqual(events["tool"]["status"], "blocked")
                self.assertFalse(any(call.kwargs.get("observation") for call in emotion.evaluate.call_args_list))
                self.assertEqual(events["inference"]["finish_only_reason"], reason)
                self.assertEqual(events["finish"]["reason"], reason)
                self.assertEqual(events["finish"]["finish_only_reason"], reason)
                self.assertEqual(main.RuntimeState.load().last_notice, state.last_notice)

    def test_finish_records_only_a_limit_delivered_to_the_model(self):
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:
            engine = ReasoningEngine()
            quiet = engine._parse_response(
                json.dumps(dict(thought="지금은 더 할 일이 없다", response="", continue_thinking=False)), allow_silence=True,
            )
            proposal = engine._parse_response(json.dumps({
                "thought": "덧셈 결과를 확인하자", "tool": {"name": "calculate_math", "args": {"expression": "2 + 2"}},
            }), allow_silence=True)
            for calls, reply, interrupt, reason, limit in (
                (12, quiet, False, "quiet", None),
                (1, quiet, False, "quiet", "budget"),
                (12, proposal, True, "interrupted", None),
            ):
                with self.subTest(calls=calls, interrupt=interrupt):
                    state = main.RuntimeState()
                    state.body_state.mark_sleeping("manual")
                    emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
                    emotion.evaluate.return_value = ("", 0.0, 0.0)
                    events = {}
                    with (patch.object(engine, "MAX_REASONING_CALLS", calls),
                          patch.object(engine, "process", return_value=reply) as process):
                        main._run_reasoning_cycle(
                            SimpleNamespace(enabled=False), emotion, Mock(), main.FactNotepad(), engine, state,
                            main.Stimulus("dream", "[Dream] 이전 기억"),
                            interruption=lambda: "input" if interrupt and "tool" in events else "",
                            report=events.__setitem__,
                        )
                    process.assert_called_once()
                    self.assertEqual(process.call_args.kwargs["allow_continuation"], limit is None)
                    self.assertEqual(events["finish"]["reason"], reason)
                    self.assertEqual(events["finish"]["finish_only_reason"], limit)
                    if interrupt:
                        self.assertEqual(events["tool"]["status"], "blocked")

    def test_idle_limit_does_not_replace_the_last_observation_with_an_unread_result(self):
        from reasoning import ReasoningEngine

        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            previous = {"kind": "reply", "model_read": True}
            state = main.RuntimeState(last_experience=previous, recall_cue="계산")
            engine = ReasoningEngine()
            proposal = engine._parse_response(json.dumps({"thought": "검산이 필요하다", "tool": {"name": "calculate_math"}}))
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.to_prompt_token.return_value = ""
            main.MemoryRetrieval.return_value = SimpleNamespace(memories=[], errors=[])
            events = {}
            with patch.object(engine, "MAX_REASONING_CALLS", 1), patch.object(engine, "process", return_value=proposal):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, Mock(), Mock(), engine, state,
                    main.Stimulus("thought", "계산"), report=events.__setitem__,
                )
            self.assertEqual(events["tool"]["status"], "blocked")
            self.assertEqual(main.RuntimeState.load().last_experience, previous)

    def test_episode_distinguishes_small_prediction_zero_and_missing_prediction(self):
        from embedding_input import memory_view
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:
            memories = Mock()
            for prediction, expected in (
                (dict(JOY=0.004, SAD=0, ANG=0.25), "JOY=0.004, SAD=0.00, ANG=0.25"),
                (dict(JOY=0, SAD=0, ANG=0), "JOY=0.00, SAD=0.00, ANG=0.00"),
                (None, "none"),
            ):
                main._store_interaction_memory(
                    memories, emotion_token="", current_arousal=0.4, valence=0.2, surprise=0.0,
                    memory_kind="episode", visual_summary="", user_message="확인",
                    response_text="", tool_result_text="", inner_monologue="",
                    before_prediction=None, memory_target="user input", next_prediction=prediction,
                )
                saved = memories.store_memory.call_args.args[0]
                self.assertIn(f"Expect: next user input = {expected} | Before user input = none |", saved)
                self.assertNotIn("Expect:", ReasoningEngine.memory_for_prompt(saved))

            encoder = SimpleNamespace(tokenizer=Mock(), max_seq_length=128)
            encoder.tokenizer.encode.return_value = [1]
            with patch.dict("os.environ", AGI_EMBEDDING_VIEW="compact"):
                detail = " | Experience: 사용자가 고친 조건"
                view = memory_view(encoder, saved + detail)
                self.assertIn(detail, view)
                self.assertIn("확인", view)
                self.assertNotIn("Expect:", view)
            with patch.dict("os.environ", AGI_EMBEDDING_VIEW="raw"):
                self.assertEqual(memory_view(encoder, saved), saved)

    def test_episode_keeps_both_forecasts_and_only_carries_the_new_one_forward(self):
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:
            engine = ReasoningEngine()
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval([])
            emotion = Mock(arousal=0.1, mood=0.2, valence=0.3)
            first = dict(JOY=0.1, SAD=0, ANG=0)
            second = dict(JOY=0, SAD=0.2, ANG=0)
            tool = dict(JOY=0, SAD=0, ANG=0.3)
            last = dict(JOY=0.4, SAD=0, ANG=0)
            state = main.RuntimeState(previous_expected_emotions=first)

            def run(*steps, visual="", message="확인"):
                memories.store_memory.reset_mock()
                replies = [engine._parse_response(json.dumps(step)) for step in steps]
                with patch.object(engine, "process", side_effect=replies):
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=bool(visual)), emotion, memories, Mock(), engine, state,
                        main.Stimulus("user", message, screen=visual) if message
                        else main.Stimulus("observation", screen=visual),
                    )
                memories.store_memory.assert_called_once()
                return memories.store_memory.call_args.args[0]

            emotion.evaluate.return_value = ("input", 0.8, 0.1)
            saved = run(dict(thought="요청을 들었다고 답하자", response="확인", expect=second))
            self.assertIn("next user input = JOY=0.00, SAD=0.20, ANG=0.00", saved)
            self.assertIn("Before user input = JOY=0.10, SAD=0.00, ANG=0.00", saved)
            state = main.RuntimeState.load()
            self.assertEqual(state.previous_expected_emotions, second)

            # 이번에는 도구 결과가 대표 사건이다. 최종 답변의 예측을 도구 오차에 쓰면 안 된다.
            emotion.evaluate.side_effect = [
                ("input", 0.1, 0.1), ("reason", 0.1, 0.0), ("result", 0.9, 0.5), ("reason", 0.1, 0.0),
            ]
            saved = run(dict(thought="덧셈을 확인하자", expect=tool,
                             tool=dict(name="calculate_math", args=dict(expression="2+2"))),
                        dict(thought="계산한 값을 알리자", response="4", expect=last))
            current = main.emotion_scores(emotion.valence, emotion.arousal)
            self.assertEqual([c.kwargs["expected_emotions"] for c in emotion.evaluate.call_args_list],
                             [first, current, second, current, tool, current])
            self.assertIn("Before tool result #1 = JOY=0.00, SAD=0.00, ANG=0.30", saved)
            self.assertIn("next user input = JOY=0.40, SAD=0.00, ANG=0.00", saved)
            self.assertEqual(main.RuntimeState.load().previous_expected_emotions, last)
            recalled = ReasoningEngine.memory_for_prompt(saved)
            self.assertNotIn("Expect:", recalled)
            self.assertIn("calculate_math", recalled)

            # 화면만 바뀌면 앞 대화의 예측을 쓰지도, 새 대화 예측으로 덮지도 않는다.
            emotion.evaluate.side_effect = None
            saved = run(dict(thought="화면만 바뀌어서 기다리자", response="", continue_thinking=False, expect=first),
                        visual="화면 전환", message="")
            self.assertIn("next user input = none | Before screen observation = none", saved)
            screen, decision = emotion.evaluate.call_args_list[-2:]
            self.assertEqual(screen.kwargs["visual_summary"], "화면 전환")
            self.assertIsNone(screen.kwargs["expected_emotions"])
            self.assertFalse(decision.kwargs["allow_learning"])
            self.assertEqual(main.RuntimeState.load().previous_expected_emotions, last)

    def test_correction_at_end_survives_storage_and_recent_context_reload(self):
        with self.main_with_memory() as main:

            memories = Mock()
            for size in (420, 3500):
                message = "11월까지 천 원. " + ("가" if size == 420 else "…") * size + " 12월부터 원."
                answer = "11월에는 " + "나" * size + " 12월에는 17원."
                result = " | [TOOL SUCCESS #1] calculate_math: 17000"
                main._store_interaction_memory(
                    memories, emotion_token="", current_arousal=0.4, valence=0.2, surprise=0.0,
                    memory_kind="episode", visual_summary="표", user_message=message,
                    response_text=answer, tool_result_text=result, inner_monologue="확인",
                    before_prediction=None, memory_target="user input", next_prediction=None,
                )
                saved = memories.store_memory.call_args.args[0]
                self.assertLessEqual(len(main.remove_forbidden_han(saved)), main.MemoryManager.MAX_MEMORY_CONTENT_CHARS)
                self.assertTrue(saved.endswith(result))
                self.assertIn("12월부터 원.", saved)
                self.assertIn("12월에는 17원.", saved)
                if size == 420:
                    self.assertIn(message, saved)
                    self.assertIn(answer, saved)
                else:
                    self.assertIn(" ... ", saved)
                main._append_recent_context(dad_message=message, baby_response=answer, inner_monologue="")
                recent = main._load_recent_context()[-1]
                self.assertLessEqual(len(recent["dad"]), main.RECENT_CONTEXT_FIELD_CHARS)
                self.assertTrue(recent["dad"].endswith("12월부터 원."))
                self.assertTrue(recent["baby"].endswith("12월에는 17원."))

    def test_similar_reply_survives_display_and_restart_with_the_original_input_context(self):
        from reasoning import ReasoningEngine

        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            state = main.RuntimeState()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = SimpleNamespace(memories=[], errors=[])
            notepad = Mock()
            notepad.get_all.return_value = "아기 이름 = 다람"
            engine = ReasoningEngine()
            # 모의 응답을 그대로 전달하는지 본다. 모델의 교정 능력은 여기서 평가하지 않는다.
            answer = "잘 잤어요"
            result = engine._parse_response(json.dumps({"thought": "띄어쓰기를 확인했다", "response": answer}))
            # 사건 DB만 쓰지 못해도 이미 표시한 답과 최근 대화는 재시작 후 남아야 한다.
            with (
                patch.object(engine, "process", return_value=result) as process,
                patch.object(main, "MEMORY_STORE_AROUSAL_THRESHOLD", -1),
                patch.object(main, "_store_interaction_memory", side_effect=OSError("DB unavailable")),
            ):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, notepad, engine, state,
                    main.Stimulus("user", "잘 자었어요"), report=self.session.report,
                )
            events = self.session.snapshot(0)["events"]
            self.assertTrue(any(e["kind"] == "error" and "DB unavailable" in e["value"] for e in events))
            self.assertEqual([e["value"] for e in events if e["kind"] == "baby"], [answer])
            first = next(e["value"] for e in events if e["kind"] == "inference")
            self.assertEqual(first["thought"], "띄어쓰기를 확인했다")
            self.assertGreaterEqual(first["seconds"], 0)
            self.assertIsNone(self.session.snapshot(0)["reasoning"])
            self.assertEqual(first["initial_context"]["recent"], process.call_args.kwargs["recent_context"])
            self.assertEqual(first["initial_context"]["facts"], "아기 이름 = 다람")
            self.assertEqual(first["context_sources"], ["facts"])
            self.assertEqual(main._load_recent_context()[-1]["baby"], answer)
            self.assertEqual(main.RuntimeState.load().last_response, answer)
            self.assertNotIn("initial_context", Path("runtime_state.json").read_text(encoding="utf-8"))

    def test_recent_omission_covers_idle_before_the_first_question_and_its_followups(self):
        with self.main_with_memory() as main:
            main._append_recent_context(dad_message="교정", baby_response="가람", inner_monologue="표식")
            main._append_recent_context(dad_message="요일", baby_response="월요일", inner_monologue="")
            self.session.reload_saved_state()
            self.session.action(dict(action="start", id="start", observe=False, omit_recent=[1]))
            self.session.report("state", dict(body_state={}, eyes_enabled=False))
            # 첫 질문 전에도 제외할 대화를 자율 회상이 먼저 읽고 단서로 넘기지 않아야 한다.
            actions = iter(["/상태", "첫 질문", "다음 질문", None])

            def advance(_):
                text = next(actions)
                self.session.action(dict(action="send" if text else "quit", id=text or "end", text=text))

            emotion = Mock(arousal=0.1, valence=0.0, mood=0.0)
            emotion.to_prompt_token.return_value = ""
            emotion.evaluate.return_value = ("", 0.1, 0.0)
            memories = Mock()
            memories.sample_recall_seed.return_value = ("기억 조각", ["mem_idle"])
            memories.retrieve_memory.return_value = main.MemoryRetrieval([main.RetrievedMemory("mem_x", "사건 단서")])
            requests = []

            def reply(request, *, data, **kwargs):
                requests.append(json.loads(data)["messages"][0]["content"])
                answer = (dict(thought="요일이 맞는지 확인하자", response="", continue_thinking=True) if len(requests) == 2
                          else dict(thought="일정을 확인했다", response="확인"))
                return BytesIO(json.dumps(dict(done=True, eval_count=10,
                    message=dict(content=json.dumps(answer)))).encode())

            with patch.dict("os.environ", AGI_OLLAMA_MODEL="test", AGI_ACTIVITY_LOG="off"), \
                    patch.object(main, "EmotionEngine", return_value=emotion), \
                    patch.object(main, "MemoryManager", return_value=memories), \
                    patch.object(main.RestScheduler, "choose_activity", return_value="thought"), \
                    patch.object(self.session, "wait", side_effect=advance), patch("urllib.request.urlopen", side_effect=reply):
                main.main_loop(ui=self.session, eyes_enabled=False, recent_selection=self.session.recent_selection)
            self.assertEqual(len(requests), 4)
            for prompt in requests[:3]:
                self.assertIn("월요일", prompt)
                for marker in ("교정", "가람", "표식"):
                    self.assertNotIn(marker, prompt)
            for prompt in requests[1:3]:
                self.assertIn("사건 단서", prompt)
            self.assertIn("교정", requests[3])
            self.assertEqual(main._load_recent_context()[0]["thought"], "표식")
            calls = [e["value"] for e in self.session.snapshot(0)["events"] if e["kind"] == "inference"]
            self.assertEqual(calls[0]["omitted_recent"], [1])
            self.assertEqual(calls[1]["omitted_recent"], [1])
            self.assertEqual(calls[2]["omitted_recent"], [1])
            self.assertEqual([c["recent_count"] for c in calls], [1, 1, 1, 3])
            self.assertNotIn("omitted_recent", calls[-1])

    def test_each_followup_publishes_its_actual_state_without_replaying_evaluation(self):
        from reasoning import ReasoningEngine

        self.start()
        self.session.snapshot(0, presence="focused")
        with self.main_with_memory() as main:
            state = main.RuntimeState()
            engine = ReasoningEngine(body_state=state.body_state)
            emotion = Mock(arousal=0.1, mood=0.2, valence=0.3)
            memories = Mock()
            main._append_recent_context(dad_message="단위는?", baby_response="천 원", inner_monologue="")
            original = ("[EPISODE] What dad is looking at: 없음 | Context: 기준은 2026년 "
                        "| Expect: JOY=0.37, SAD=0.63, ANG=0.00 | Thought: 확인 | Spoke: 알겠어요")
            memories.retrieve_memory.return_value = main.MemoryRetrieval([main.RetrievedMemory("mem_a", original)])
            notepad = main.FactNotepad()
            outputs = [dict(thought="중간 결과", response="", continue_thinking=True, burden=0.1),
                       dict(thought="결과 확인", response="확인했어요", burden=0.2)]

            def evaluate(**kwargs):
                if kwargs.get("internal_thought"):
                    before = dict(arousal=emotion.arousal, valence=emotion.valence, mood=emotion.mood)
                    emotion.valence += 0.1
                    kwargs["assessment"].update(
                        before=before, after=dict(before, valence=emotion.valence), kind="internal",
                        allow_learning=False, learning_reason="internal", stored=None,
                    )
                return "observed state", emotion.arousal, 0.05

            emotion.evaluate.side_effect = evaluate
            requests = []

            def reply(request, *, data, **kwargs):
                requests.append(json.loads(data))
                if len(requests) == 1:
                    notepad.add_fact("단위", "천 원")
                    self.session.snapshot(0, presence="typing")
                if len(requests) == 2:
                    # 두 번째 호출이 시작될 때도 첫 번째 호출의 상태와 관찰창 자료를 볼 수 있다.
                    snapshot = self.session.snapshot(0)
                    first = next(e["value"] for e in snapshot["events"] if e["kind"] == "thought_assessment")
                    self.assertEqual(first["index"], 1)
                    self.assertEqual(snapshot["state"]["valence"], first["assessment"]["after"]["valence"])
                return BytesIO(json.dumps(dict(done=True, eval_count=20,
                    message=dict(content=json.dumps(outputs[len(requests) - 1])))).encode())

            with patch("urllib.request.urlopen", side_effect=reply):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, notepad, engine, state,
                    main.Stimulus("user", "확인 부탁"), report=self.session.report, chat_presence=self.session.chat_presence,
                )
            snapshot = self.session.snapshot(0)
            changes = [e["value"] for e in snapshot["events"] if e["kind"] == "thought_assessment"]
            self.assertEqual([change["index"] for change in changes], [1, 2])
            self.assertEqual(changes[0]["assessment"]["after"], changes[1]["assessment"]["before"])
            self.assertGreater(changes[0]["body_after"]["fatigue"], changes[0]["body_before"]["fatigue"])
            self.assertEqual(emotion.evaluate.call_count, 3)  # 입력 한 번, 실제 속생각 두 번
            self.assertFalse(emotion.evaluate.call_args.kwargs["allow_learning"])
            inference, followup = [e["value"] for e in snapshot["events"] if e["kind"] == "inference"]
            self.assertEqual(inference["context_sources"], ["recent"])
            self.assertEqual(followup["context_sources"], ["recent", "facts"])
            self.assertEqual([inference["chat_presence"], followup["chat_presence"]], ["focused", "typing"])
            self.assertNotIn("Recent typing", requests[0]["messages"][0]["content"])
            self.assertIn("Recent typing", requests[1]["messages"][0]["content"])
            self.assertFalse(self.session.interruption(autonomous=False))
            self.assertIn("단위: 천 원", requests[1]["messages"][0]["content"])
            self.assertNotIn("initial_context", followup)
            self.assertEqual(inference["memories"][0]["original_text"], original)
            self.assertNotIn("Expect:", inference["memories"][0]["text"])
            self.assertIn(inference["memories"][0]["text"], requests[0]["messages"][0]["content"])
            self.assertEqual(main.RuntimeState.load().last_response, "확인했어요")
            self.session.snapshot(0)
            self.assertEqual(emotion.evaluate.call_count, 3)

    def test_calculation_and_intermediate_thought_survive_a_change_of_speaker(self):
        with self.main_with_memory() as main:
            eye = SimpleNamespace(enabled=False)
            state = main.RuntimeState()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            engine = main.ReasoningEngine()
            args = eye, emotion, memories, main.FactNotepad(), engine, state
            outputs = [
                dict(thought="여섯 묶음", tool=dict(name="calculate_math", args=dict(expression="137*6"))),
                dict(thought="배송비가 남았다", response="일단 합쳤어"),
                dict(thought="이제 더하자", response="확인"),
                dict(thought="바뀐 조건을 확인하자", response="다시 확인"),
            ]
            replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(out)))).encode()) for out in outputs]
            events = {}
            with patch("urllib.request.urlopen", side_effect=replies) as send:
                main._run_reasoning_cycle(*args, main.Stimulus("recall", "[Recall] 주문서"))
                main._run_reasoning_cycle(*args, main.Stimulus("user", "얼마야?"), report=events.__setitem__)
                context = events["inference"]["initial_context"]["activity"]
                prompt = json.loads(send.call_args.kwargs["data"])["messages"][0]["content"]
                self.assertIn(json.dumps(context, ensure_ascii=False), prompt)
                for value in ("여섯 묶음", "822", "배송비가 남았다", "일단 합쳤어"):
                    self.assertEqual(prompt.count(value), 1)
                self.assertEqual(main._load_recent_context()[-1]["dad"], "얼마야?")
                self.assertFalse(main.RuntimeState.load().recent_activity)
                after_expiry = main.time.monotonic() + engine.RECENT_ACTIVITY_SECONDS + 1
                with patch.object(main.time, "monotonic", return_value=after_expiry):
                    main._run_reasoning_cycle(*args, main.Stimulus("user", "그 뒤는?"))
                later = json.loads(send.call_args.kwargs["data"])["messages"][0]["content"]
                self.assertNotIn("여섯 묶음", later)
                self.assertNotIn("일단 합쳤어", later)

    def test_recent_steps_in_the_request_and_activity_match_across_origins(self):
        with self.main_with_memory() as main:
            main._append_recent_context(dad_message="일정", baby_response="목요일", inner_monologue="")
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            steps = [dict(index=i, thought=f"중간값 {i}번") for i in range(1, 10)]
            for stimulus in (
                main.Stimulus("dream", "[Dream] 숫자"),
                main.Stimulus("recall", "[Recall] 숫자"),
                main.Stimulus("user", "숫자"),
            ):
                state = main.RuntimeState()
                if stimulus.origin == "dream":
                    state.body_state.mark_sleeping("manual")
                outputs = [dict(thought=s["thought"], response="", continue_thinking=True) for s in steps]
                replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(out)))).encode())
                           for out in [*outputs, dict(thought="계산이 끝났다", response="끝")]]
                events = {}
                with self.subTest(stimulus=stimulus), patch("urllib.request.urlopen", side_effect=replies) as send:
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), main.ReasoningEngine(),
                        state, stimulus, report=events.__setitem__,
                    )
                    messages = json.loads(send.call_args.kwargs["data"])["messages"]
                    prompt = "\n".join(m["content"] for m in messages)
                    self.assertIn("목요일", prompt)
                    self.assertNotIn(steps[0]["thought"], prompt)
                    sent = events["inference"]["recent_steps"]
                    self.assertEqual([{k: v for k, v in row.items() if k != "time"} for row in sent], steps[1:])
                    self.assertIn(f"[{stimulus.input_time}]", messages[-1]["content"])
                    for row in sent:
                        self.assertIn(f"Step {row['index']} [{row['time']}]", prompt)
                    for item in steps[1:]:
                        self.assertEqual(prompt.count(item["thought"]), 1)

    def test_recent_activity_and_current_steps_share_space_in_each_request(self):
        with self.main_with_memory() as main:
            main._append_recent_context(dad_message="월요일", baby_response="확인", inner_monologue="")
            engine, memories = main.ReasoningEngine(), Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            replies = [dict(thought=f"항목{i}", response="", continue_thinking=True) for i in range(2)]
            replies.append(dict(thought="더 확인할 것이 없다", response="끝"))
            for limit, seconds, visible in [(2, 0, [True, True, False]), (2, 10, [False] * 3), (0, 0, [False] * 3)]:
                engine.RECENT_STEP_LIMIT, engine.RECENT_ACTIVITY_SECONDS = limit, seconds
                state, calls = main.RuntimeState(), []
                state.recent_activity.append((main.time.monotonic() - 30, {"index": 1, "unsent_draft": "이전 초안"}))
                outputs = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(o)))).encode()) for o in replies]
                with self.subTest(limit=limit, seconds=seconds), patch("urllib.request.urlopen", side_effect=outputs) as send:
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine,
                        state, main.Stimulus("user", "이어서"), report=lambda k, v: calls.append(v) if k == "inference" else None,
                    )
                    prompts = ["\n".join(m["content"] for m in json.loads(c.kwargs["data"])["messages"])
                               for c in send.call_args_list]
                    self.assertEqual(["이전 초안" in p for p in prompts], visible)
                    self.assertEqual([bool(c.get("initial_context", {}).get("activity") or c.get("earlier_activity"))
                                      for c in calls], visible)
                    for i, (prompt, call) in enumerate(zip(prompts, calls, strict=True)):
                        self.assertIn("월요일", prompt)
                        self.assertEqual(prompt.count("항목"), min(limit, i))
                        self.assertEqual(len(call["recent_steps"]), min(limit, i))

    def test_repeated_calculations_keep_their_place_and_cost_across_decisions(self):
        with self.main_with_memory() as main:
            engine, memories = main.ReasoningEngine(), Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)

            def calculation(expression):
                return dict(thought="합계를 검산하자", tool=dict(name="calculate_math", args=dict(expression=expression)))

            outputs = [
                calculation("17+24"), calculation("17+24"), calculation("16+25"),
                dict(thought="조건이 빠졌나", response="", continue_thinking=True),
                dict(thought="표가 있던 곳을 찾자", recall_query="부록의 표"),
                dict(thought="근거가 부족해서 물어보자", response="어느 표예요?"),
            ]
            for limit in (8, 0):
                state, events = main.RuntimeState(), []
                engine.RECENT_STEP_LIMIT = limit
                replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(o)))).encode()) for o in outputs]
                with self.subTest(limit=limit), patch("urllib.request.urlopen", side_effect=replies) as send:
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine, state,
                        main.Stimulus("user", "총액을 구해 줘"), report=lambda k, v: events.append((k, v)),
                    )
                    self.assertEqual(send.call_count, 6)
                    self.assertEqual([v["result"] for k, v in events if k == "tool"], ["41"] * 3)
                    steps = [v for k, v in events if k == "inference"][-1]["recent_steps"]
                    self.assertEqual([(r["index"], r.get("end_index")) for r in steps[:2]], [(1, 2), (3, None)])
                    action = json.loads(send.call_args.kwargs["data"])["messages"][-1]["content"]
                    positions = [action.index(x) for x in ("총액", "Steps 1–2", "17+24", "16+25", "부록의 표")]
                    self.assertEqual(positions, sorted(positions))
                    self.assertEqual(action.count('completed: "41"'), 2)
                    self.assertEqual(action.count("조건이 빠졌나"), int(limit > 0))
                    self.assertEqual(steps[-1]["lookup"]["status"], "empty")
                    self.assertEqual(len(state.recent_activity), min(6, limit))
                    if limit:
                        for slots, first in ((6, 1), (5, 2)):
                            earlier = main._recent_activity_context(
                                state, main.time.monotonic(), "", limit=slots, seconds=0, pending_tool={},
                            )
                            self.assertEqual(earlier[0]["index"], first)
                            self.assertEqual(earlier[0].get("end_index", first), 2)

    def test_stopped_notice_does_not_replay_the_display_as_new_tool_results(self):
        with self.main_with_memory() as main:
            item = main.ToolResult("calculate_math", {"expression": "13+9"}, "success", "22")
            notice = main._stopped_task_notice("계산해 줘", "cancel", [item, item])
            self.assertIn("실행 완료 2회", notice)
            self.assertIn("13+9", notice)
            self.assertEqual(notice.count("22"), 1)
            for text in (notice, "중단 요청으로 작업을 멈췄어요.\n[성공] calculate_math: 22"):
                turns = [dict(dad="계산해 줘", notice=text)]
                recent = main._format_recent_context(turns)
                self.assertIn("중단 요청", recent)
                self.assertNotIn("calculate_math", recent)
                self.assertEqual(turns[0]["notice"], text)

    def test_new_input_starts_a_fresh_turn_with_the_actual_calculation(self):
        with self.main_with_memory() as main:
            self.start()
            emotion = Mock(arousal=0.1, valence=0.0, mood=0.0)
            emotion.to_prompt_token.return_value = ""
            emotion.evaluate.return_value = ("", 0.1, 0.0)
            memories = Mock()
            memories.sample_recall_seed.return_value = ("주문서", ["mem_order"])
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            prompts = []

            def reply(request, *, data, **kwargs):
                prompts.append(json.loads(data)["messages"])
                index = len(prompts)
                if index == 10:
                    out = dict(thought="여섯 묶음", tool=dict(name="calculate_math", args=dict(expression="137*6")))
                elif index in (11, 13):
                    text = "얼마야?" if index == 11 else "아, 배송비는 무료야"
                    self.session.action(dict(action="send", id=str(index), text=text))
                    out = dict(thought="배송비를 확인하자", response=f"초안 {index}")
                elif index >= 15:
                    self.session.close()
                    out = dict(thought="배송비가 없으니 금액을 알리자", response="마지막 답")
                else:
                    out = dict(thought=f"검토 {index}단계", response="", continue_thinking=True)
                return BytesIO(json.dumps(dict(done=True, eval_count=10,
                    message=dict(content=json.dumps(out)))).encode())

            with patch.dict("os.environ", AGI_OLLAMA_MODEL="test", AGI_ACTIVITY_LOG="off"), \
                    patch.object(main, "EmotionEngine", return_value=emotion), \
                    patch.object(main, "MemoryManager", return_value=memories), \
                    patch.object(main.RestScheduler, "choose_activity", return_value="thought"), \
                    patch("urllib.request.urlopen", side_effect=reply):
                main.main_loop(interval_sec=0, ui=self.session, eyes_enabled=False)
            events = self.session.snapshot(0)["events"]
            calls = [e["value"] for e in events if e["kind"] == "inference"]
            ends = [e["value"] for e in events if e["kind"] == "finish"]
            self.assertEqual([c["index"] for c in calls], [*range(1, 12), 1, 2, 1, 2])
            self.assertEqual([c["remaining_tokens_before"] for c in calls if c["index"] == 1], [12 * 2048] * 3)
            self.assertGreater(calls[11]["body_before"]["fatigue"], calls[0]["body_before"]["fatigue"])
            self.assertEqual([(e.get("interruption"), e["remaining_calls"]) for e in ends],
                             [("input", 1), ("input", 10), (None, 10)])
            self.assertEqual([e["value"] for e in events if e["kind"] == "baby"], ["마지막 답"])
            self.assertEqual([e["value"] for e in events if e["kind"] == "user"], ["얼마야?", "아, 배송비는 무료야"])
            for messages in prompts[10:]:
                self.assertEqual(sum(m["content"].count('"822"') for m in messages), 1)
            self.assertIn("아, 배송비는 무료야", prompts[13][-1]["content"])
            self.assertEqual(calls[11]["initial_context"]["activity"][-1]["ended_by"], "input")
            self.assertIn('"unsent_draft": "초안 11"', prompts[11][0]["content"])
            self.assertIn('"unsent_draft": "초안 13"', prompts[13][0]["content"])
            for name in ("recent_context.json", "runtime_state.json"):
                self.assertNotIn("초안", Path(name).read_text(encoding="utf-8"))

    def test_interrupted_lookup_supplies_its_result_without_a_second_search(self):
        with self.main_with_memory() as main:
            state, memories = main.RuntimeState(), Mock()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            engine = main.ReasoningEngine()
            engine.RECENT_STEP_LIMIT = 0  # 앞선 생각을 가려도 방금 받은 조회 결과까지 잃지 않는다.
            args = SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine, state
            memories.retrieve_memory.side_effect = [
                main.MemoryRetrieval([main.RetrievedMemory("mem_order", "묶음마다 포장")],
                                     current_interpretation="이후 합포장"),
                main.MemoryRetrieval([main.RetrievedMemory("mem_order", "이후 합포장")]),
                main.MemoryRetrieval([main.RetrievedMemory(f"mem_{i}", f"새 사건 {i}") for i in range(4)]),
                main.MemoryRetrieval(),
            ]
            outputs = [dict(thought="포장 확인", recall_query="mem_order"),
                       dict(thought="확인 중", response="복구한 답", tool=None),
                       dict(thought="다시 확인", response="", continue_thinking=True),
                       dict(thought="포장 조건을 찾았다", response="확인"),
                       dict(thought="다음 주문을 살피자", response="다음")]
            payloads = [json.dumps(out) for out in outputs]
            payloads[1] = payloads[1][:-1]  # 표시용으로 복구할 수 있어도 조회 결과를 읽은 것으로 처리하지 않는다.
            replies = [BytesIO(json.dumps(dict(message=dict(content=out))).encode()) for out in payloads]
            with patch("urllib.request.urlopen", side_effect=replies) as send:
                main._run_reasoning_cycle(*args, main.Stimulus("recall", "[Recall] 주문서"),
                                          interruption=lambda: "input" if memories.retrieve_memory.called else "")
                main._run_reasoning_cycle(*args, main.Stimulus("user", "포장은?"))
                self.assertFalse(state.last_response)
                main._run_reasoning_cycle(*args, main.Stimulus("user", "다시 알려 줘"))
                main._run_reasoning_cycle(*args, main.Stimulus("user", "그 뒤는?"))
            self.assertEqual([call.args[0] for call in memories.retrieve_memory.call_args_list],
                             ["mem_order", "포장은?", "다시 알려 줘", "그 뒤는?"])
            prompts = [json.loads(call.kwargs["data"])["messages"][0]["content"] for call in send.call_args_list]
            for text in ("묶음마다 포장", "이후 합포장"):
                self.assertEqual([prompt.count(text) for prompt in prompts], [0, 1, 1, 1, 0])
            self.assertEqual(prompts[2].count("새 사건 "), 3)
            self.assertNotIn("묶음마다 포장", Path("runtime_state.json").read_text(encoding="utf-8"))

    def test_unspoken_answer_is_recent_context_only_for_new_speech(self):
        with self.main_with_memory() as main:
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            engine = main.ReasoningEngine()
            for message, incoming, cancel in (("", "다음 질문", False), ("첫 질문", "다음 질문", False),
                                              ("취소할 질문", "다음 질문", True), ("첫 질문", "/상태", False)):
                with self.subTest(message=message, incoming=incoming, cancel=cancel):
                    state = main.RuntimeState()
                    self.session = Session()
                    self.start()
                    if message:
                        self.session.action(dict(action="send", id=message, text=message))
                        self.assertEqual(self.session.get_and_clear(), message)
                    else:
                        self.session.report("activity", "thought")

                    def reply(**kwargs):
                        self.session.action(dict(action="send", id="next", text=incoming))
                        if cancel:
                            self.session.action(dict(action="cancel", id="stop", turn=self.session.turn))
                        return engine._parse_response('{"thought":"먼저 받은 질문에 답하자","response":"이전 발화"}')

                    events = {}
                    with patch.object(engine, "process", side_effect=reply):
                        main._run_reasoning_cycle(
                            SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine,
                            state, main.Stimulus("user", message) if message else main.Stimulus("recall", "[Recall] 기억"),
                            interruption=lambda: self.session.interruption(autonomous=not message), report=events.__setitem__,
                        )
                    publish = incoming == "/상태"
                    self.assertEqual(events["finish"]["reason"], "answered" if publish else "interrupted")
                    now = main.time.monotonic()
                    def recent(at):
                        return main._recent_activity_context(state, at, "", limit=engine.RECENT_STEP_LIMIT,
                                                             seconds=engine.RECENT_ACTIVITY_SECONDS, pending_tool={})

                    activity = recent(now)
                    self.assertEqual([a["unsent_draft"] for a in activity if "unsent_draft" in a],
                                     [] if cancel or publish else ["이전 발화"])
                    self.assertEqual("baby" in events, publish)
                    self.assertEqual(main.RuntimeState.load().last_response, "이전 발화" if publish else "")
                    self.assertTrue(self.session.wait(0))
                    self.assertEqual(self.session.get_and_clear(), incoming)
                    self.assertFalse(self.session.interruption(autonomous=False))
                    if message and not (publish or cancel):
                        # 시간이 지나지 않아도 새 문답이 쌓이면 이전 초안은 입력에서 빠진다.
                        reply_body = json.dumps(dict(message=dict(content='{"thought":"새 질문을 들었다","response":"ok"}'))).encode()
                        answers = [BytesIO(reply_body) for _ in range(main.RECENT_CONTEXT_MAX_TURNS + 1)]
                        with patch("urllib.request.urlopen", side_effect=answers) as send:
                            for i in range(len(answers)):
                                main._run_reasoning_cycle(
                                    SimpleNamespace(enabled=False), emotion, memories, main.FactNotepad(), engine,
                                    state, main.Stimulus("user", f"다른 이야기 {i}"),
                                )
                        payloads = [json.loads(c.kwargs["data"])["messages"][0]["content"] for c in send.call_args_list]
                        self.assertIn("이전 발화", payloads[0])
                        self.assertNotIn("이전 발화", payloads[-1])
                    self.assertFalse(recent(now + engine.RECENT_ACTIVITY_SECONDS + 1))

    def test_cancel_during_retrieval_skips_model_and_keeps_next_input(self):
        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}):
            sys.modules.pop("main", None)
            import main

            self.start()
            for text in ("첫 질문", "다음 질문"):
                self.session.action(dict(action="send", id=text, text=text))
            message = self.session.get_and_clear()
            self.assertFalse(self.session.cancellation_requested())

            def retrieve(*args, **kwargs):
                self.session.action(dict(action="cancel", id="stop", turn=self.session.turn))
                return SimpleNamespace(memories=[], errors=[])

            cortex = main.ReasoningEngine()
            cortex.process = Mock()
            emotion = Mock()
            main._run_reasoning_cycle(
                eye=Mock(), emotion_net=emotion, hippocampus=SimpleNamespace(retrieve_memory=retrieve),
                notepad=Mock(), cortex=cortex, runtime_state=main.RuntimeState.load(),
                stimulus=main.Stimulus("user", message),
                interruption=lambda: self.session.interruption(autonomous=False), report=self.session.report,
            )
            emotion.evaluate.assert_not_called()
            cortex.process.assert_not_called()
            end = next(e["value"] for e in self.session.snapshot(0)["events"] if e["kind"] == "finish")
            self.assertEqual((end["calls"], end["interruption"]), (0, "cancel"))
            self.assertTrue(self.session.wait(0))
            self.assertFalse(self.session.cancellation_requested())
            self.assertEqual(self.session.get_and_clear(), "다음 질문")

    def test_cancel_after_input_evaluation_consumes_prediction_even_on_restart(self):
        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            self.start()
            self.session.action(dict(action="send", id="message", text="첫 입력"))
            message = self.session.get_and_clear()
            prediction = dict(JOY=1, SAD=0, ANG=0)
            state = main.RuntimeState(previous_expected_emotions=prediction)
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = SimpleNamespace(memories=[], errors=[])
            cortex = main.ReasoningEngine()
            cortex.process = Mock()

            def evaluate(**kwargs):
                self.assertEqual(kwargs["expected_emotions"], prediction)
                self.assertIsNone(main.RuntimeState.load().previous_expected_emotions)
                self.session.action(dict(action="cancel", id="stop", turn=self.session.turn))
                return "", 0.0, 0.0

            emotion.evaluate.side_effect = evaluate
            main._run_reasoning_cycle(
                SimpleNamespace(enabled=False), emotion, memories, Mock(), cortex, state,
                main.Stimulus("user", message), interruption=lambda: self.session.interruption(autonomous=False),
            )
            emotion.evaluate.assert_called_once()
            cortex.process.assert_not_called()
            self.assertIsNone(main.RuntimeState.load().previous_expected_emotions)
            self.assertTrue(main._load_recent_context()[-1]["notice"])

    def test_followup_reads_each_result_once_and_keeps_the_source_in_memory(self):
        from reasoning import ReasoningEngine

        with self.main_with_memory() as main:

            memories = Mock()

            def retrieve(query, **kwargs):
                if query.startswith("부록"):
                    return main.MemoryRetrieval([main.RetrievedMemory("mem_b", "부록 유지")])
                if query == "mem_ab":
                    return main.MemoryRetrieval(
                        memories=[main.RetrievedMemory("mem_ab", "[Memory ID: mem_ab] earlier unit")],
                        current_interpretation="12월부터 원 단위",
                    )
                return main.MemoryRetrieval()

            memories.retrieve_memory.side_effect = retrieve
            notepad = Mock()
            notepad.get_all.return_value = ""
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.side_effect = lambda **kw: ("", 0.7 if kw.get("observation") else 0.0, 0.0)
            outputs = [
                dict(thought="기준을 확인하려고 원문을 찾자", response="", recall_query="mem_AB"),
                dict(thought="검색이 비었으니 소문자로 찾아보자", response="", recall_query="mem_ab"),
                dict(thought="단가에 수량을 곱하자", response="",
                     tool=dict(name="calculate_math", args=dict(expression="237*846"))),
                dict(thought="변경 시점도 확인하자", response="", recall_query="부록은 언제 바뀌었지?"),
                dict(thought="부록까지 확인했으니 알리자", response="확인"),
            ]
            replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(o)))).encode()) for o in outputs]
            engine, events = ReasoningEngine(), {}
            engine.MAX_REASONING_CALLS, engine.MAX_TURN_SECONDS, engine.MAX_CALL_TOKENS = 5, 10, 512
            with patch("urllib.request.urlopen", side_effect=replies) as send:
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, notepad, engine,
                    main.RuntimeState(), main.Stimulus("user", "장부 계산 부탁"), report=events.__setitem__,
                )
            self.assertEqual(events["cycle_start"]["limits"], {"calls": 5, "seconds": 10, "call_tokens": 512})
            self.assertEqual(events["finish"]["finish_only_reason"], "budget")
            self.assertEqual(events["finish"]["remaining_tokens"], 0)  # 응답에 사용량이 없으면 요청 상한을 차감
            for call in send.call_args_list:
                self.assertLessEqual(call.kwargs["timeout"], 10)
                self.assertEqual(json.loads(call.kwargs["data"])["options"]["num_predict"], 512)
            prompts = [
                "\n".join(m["content"] for m in json.loads(call.kwargs["data"])["messages"])
                for call in send.call_args_list
            ]
            self.assertEqual(len(prompts), 5)
            self.assertEqual(prompts[1].count("mem_AB"), 1)
            self.assertEqual(events["recall"]["new_source_count"], 1)
            self.assertIn('"requested_at_call": 2', prompts[3])
            self.assertEqual(prompts[2].count("earlier unit"), 1)
            self.assertEqual(prompts[3].count("12월부터 원 단위"), 1)
            self.assertEqual(prompts[3].count("장부 계산 부탁"), 1)
            self.assertEqual(prompts[3].count(str(237 * 846)), 1)
            self.assertIn("부록 유지", prompts[4])
            self.assertEqual(prompts[4].count("earlier unit"), 1)
            self.assertEqual(prompts[4].count("12월부터 원 단위"), 1)
            saved = memories.store_memory.call_args.args[0]
            self.assertIn("tool result #1", saved)
            self.assertIn(str(237 * 846), saved)

    def test_diary_write_survives_intervening_tool_and_restart_until_reply(self):
        from reasoning import ReasoningEngine

        with patch.dict(sys.modules, {"emotion": Mock(), "memory": Mock()}), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            engine = ReasoningEngine()
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = SimpleNamespace(memories=[], errors=[])
            forecast = dict(JOY=1, SAD=0, ANG=0)
            write = engine._parse_response(json.dumps(dict(thought="날씨를 적자", expect=forecast, tool=dict(
                name="write_diary_file", args=dict(title="날씨", content="소나기"),
            ))))
            calc = engine._parse_response('{"thought":"합계를 구하자","tool":{"name":"calculate_math","args":{"expression":"2+2"}}}')
            reply = engine._parse_response('{"thought":"기록 결과를 알리자","response":"확인"}')
            cut = engine._parse_response('{"thought":"결과를 알리자","response":"미완성"}')
            cut.status = "truncated"

            def run(*outputs):
                events = {}
                with patch.object(engine, "process", side_effect=outputs) as process:
                    main._run_reasoning_cycle(
                        SimpleNamespace(enabled=False), emotion, memories, Mock(), engine, main.RuntimeState.load(),
                        main.Stimulus("user", "확인"), report=events.__setitem__,
                    )
                receipts = [(call.kwargs["previous_experience"] or {}).get("writes_before_interruption")
                            for call in process.call_args_list]
                return events["tool"]["status"], receipts

            run(write, calc, cut)
            # 실행 전에는 직전 정서가 기준이고, 예측은 실제 반환값과 비교한다.
            evaluations = [call.kwargs for call in emotion.evaluate.call_args_list]
            self.assertEqual([e["internal_thought"] for e in evaluations if e.get("internal_thought")],
                             ["날씨를 적자", "합계를 구하자"])
            self.assertFalse(evaluations[1]["allow_learning"])
            self.assertEqual(evaluations[1]["expected_emotions"], dict(JOY=0, SAD=0, ANG=0))
            self.assertEqual(evaluations[2]["expected_emotions"], forecast)
            self.assertEqual(run(write, reply), ("blocked", [["write_diary_file (날씨): completed"], None]))
            diary = next(Path("diary").glob("*.md"))
            self.assertEqual(diary.read_text(encoding="utf-8").count("소나기"), 1)
            # 마지막 결과 자체로 이미 전달할 수 있으면 같은 쓰기 요약을 덧붙이지 않는다.
            self.assertEqual(run(write, cut), ("success", [None, None]))
            self.assertEqual(run(write, reply), ("blocked", [None, None]))
            self.assertEqual(diary.read_text(encoding="utf-8").count("소나기"), 2)

    def test_notepad_without_databases_can_be_exported_before_start(self):
        with self.assertRaisesRegex(ValueError, "내보낼"):
            records.export_records()
        Path("facts.json").write_text('{"호칭":"엄마"}', encoding="utf-8")
        dump = records.export_records().read_text(encoding="utf-8")
        self.assertIn('{"호칭":"엄마"}', dump)
        self.assertIn("Memory HOT: DB 없음", dump)
        self.assertFalse(Path("memory_db").exists())

    def test_incomplete_export_leaves_no_file(self):
        with patch.dict(sys.modules, {"chromadb": Mock()}):
            from web import diagnostics

            collection = Mock()
            collection.count.return_value = 1
            collection.get.return_value = dict(ids=["a"], documents=[], metadatas=[{}])
            with self.assertRaises(ValueError):
                diagnostics.export_collections(collection, collection, collection)
            self.assertFalse(Path("debug_dumps").exists())

    def test_one_writer_per_folder_and_release_on_exit(self):
        with single_runtime(), self.assertRaises(RuntimeError), single_runtime():
            self.fail("두 실행이 같은 폴더에 쓰고 있습니다.")
        with single_runtime():
            pass

    def test_inspection_does_not_initialize_storage_or_hide_invalid_facts(self):
        for key in (*records.COLLECTIONS, "facts"):
            self.assertEqual(records.read_page(key, 0), {"total": 0, "rows": []})
        self.assertEqual(list(Path.cwd().iterdir()), [])
        Path("facts.json").write_text("{", encoding="utf-8")
        with self.assertRaises(ValueError):
            records.read_page("facts", 0)

    def test_cleanup_requires_unchanged_review_and_verifies_deletion(self):
        with patch.dict(sys.modules, {"chromadb": Mock()}):
            from web import diagnostics

            rows = {"a": "한글", "b": "한자 漢 포함"}
            collection = Mock()

            def get(ids=None, **kwargs):
                keys = [key for key in rows if ids is None or key in ids]
                return {"ids": keys, "documents": [rows[k] for k in keys]}

            collection.get.side_effect = get
            with patch.object(records, "collection_for", lambda key, db_root=None: collection if key == "hot" else None):
                preview = records.cleanup_preview()
                self.assertEqual([item["id"] for item in preview["rows"]], ["b"])
                with self.assertRaises(ValueError):
                    records.remove_reviewed(preview["revision"], "")
                rows["b"] = "바뀐 내용 漢"
                with self.assertRaises(ValueError):
                    records.remove_reviewed(preview["revision"], "삭제")
                collection.delete.assert_not_called()
                revision = records.cleanup_preview()["revision"]
                with self.assertRaises(RuntimeError):
                    records.remove_reviewed(revision, "삭제")
                collection.delete.side_effect = lambda ids: rows.pop(ids[0])
                self.assertEqual(records.remove_reviewed(revision, "삭제"), 1)
                self.assertEqual(rows, {"a": "한글"})

    def test_partial_install_reselects_before_next_input_without_adding_a_turn(self):
        import model_profiles

        self.start()
        for i in range(2):
            self.session.action(dict(action="send", id=str(i), text="/상태"))
        seen = []
        names = model_profiles.MODELS

        def between_turns(_):
            seen.append(self.session.state["model_info"].splitlines()[0])
            if len(seen) == 1:
                self.session._install_models("http://localhost", [names[14], names[32]])
                self.assertFalse(self.session.cancellation_requested())
            else:
                self.session.action(dict(action="quit", id="end"))

        modules = {"chromadb": Mock(), "sentence_transformers": Mock()}
        with patch.dict(sys.modules, modules), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            engine = Mock(arousal=0.0, valence=0.0, mood=0.0)
            engine.to_prompt_token.return_value = ""
            listings = [{names[7].lower()}, {names[7].lower(), names[14].lower()}]
            with patch.dict("os.environ", AGI_OLLAMA_MODEL="", AGI_OLLAMA_CHAT_URL=model_profiles.CHAT_URL), \
                    patch.object(main, "EmotionEngine", return_value=engine), patch.object(main, "MemoryManager"), \
                    patch.object(model_profiles, "detect", return_value=model_profiles.Profile("Mac", 14, 32)), \
                    patch.object(model_profiles, "installed_models", side_effect=listings), \
                    patch.object(model_profiles, "pull_model", side_effect=[None, OSError("연결 끊김")]), \
                    patch.object(self.session, "wait", side_effect=between_turns):
                main.main_loop(ui=self.session, eyes_enabled=False, interval_sec=0)
        self.assertEqual(seen, [names[7], names[14]])
        self.assertEqual(self.session.turn, 2)
        self.assertIsNone(self.session.requested_model())
        self.assertIn("32B 설치 실패", self.session.install_note)

    def test_restore_replaces_pending_model_choices_only_with_runtime(self):
        from web import archive

        original = {"on": "", "off": "original:latest"}
        Path(archive.STATE).write_text(json.dumps({"model_choices": original}), encoding="utf-8")
        self.session.reload_saved_state()
        backup = BytesIO()
        archive.backup(backup)
        version = self.session.state_version
        self.session.choose_model("off")
        pending = {"on": "", "off": ""}
        self.assertEqual(self.session.snapshot(0, version)["saved_conditions"], [])
        with self.assertRaisesRegex(ValueError, "달라졌어요"):
            self.session.change_storage("runtime", version)
        self.session.change_storage("settings", self.session.state_version)
        self.assertEqual(self.session.requested_model(), pending)
        with patch.object(self.session, "installing", True), self.assertRaisesRegex(ValueError, "모델 준비"):
            self.session.change_storage("runtime", self.session.state_version)
        with patch.object(archive, "change", side_effect=OSError()), self.assertRaises(OSError):
            self.session.change_storage("experiment", self.session.state_version)
        self.assertEqual(self.session.requested_model(), pending)
        restored = self.session.change_storage("experiment", self.session.state_version, backup)
        self.assertFalse(restored["model_pending"])
        self.assertEqual(restored["model_choices"], original)
        reset = self.session.change_storage("runtime", self.session.state_version)
        self.assertEqual(reset["model_choices"], pending)

    def test_screen_specific_model_choice_applies_between_turns_and_survives_restart(self):
        import model_profiles
        from web import gguf

        tag = "baby-large:latest"
        seen = []

        def run(session, commands, step):
            # 명령을 하나 처리할 때마다 적용된 모델을 적는다. 첫 틈에 step을 하고 다음 틈에 끝낸다.
            steps = [step, lambda: session.action(dict(action="quit", id="end"))]

            def idle(_):
                seen.append(session.state["model_info"].splitlines()[0])
                steps.pop(0)()

            def report(kind, value):
                if kind == "model_done":
                    self.assertEqual(main.RuntimeState.load().model_choices, value)
                Session.report(session, kind, value)

            session.action(dict(action="start", id="start", observe=False))
            session.report("state", {"body_state": {}, "eyes_enabled": False})
            for i, command in enumerate(commands):
                session.action(dict(action="send", id=str(i), text=command))
            with patch.object(session, "wait", side_effect=idle), patch.object(session, "report", side_effect=report):
                main.main_loop(ui=session, eyes_enabled=False, interval_sec=0)

        modules = {"chromadb": Mock(), "sentence_transformers": Mock()}
        with patch.dict(sys.modules, modules), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            engine = Mock(arousal=0.0, valence=0.0, mood=0.0)
            engine.to_prompt_token.return_value = ""
            with (
                patch.dict("os.environ", AGI_OLLAMA_MODEL="", AGI_OLLAMA_CHAT_URL=model_profiles.CHAT_URL),
                patch.object(main, "EmotionEngine", return_value=engine),
                patch.object(main, "MemoryManager"),
                patch.object(model_profiles, "detect", return_value=model_profiles.Profile("PC", 7, 14)),
                patch.object(model_profiles, "installed_models", return_value={model_profiles.MODELS[7].lower()}),
                patch.object(model_profiles, "capabilities", return_value={"completion"}),
                patch.object(gguf, "models", return_value={tag: True}),
                patch.object(gguf, "request", return_value={"capabilities": ["completion"]}),
            ):
                with patch.object(gguf, "register", return_value=tag):
                    run(self.session, ["/상태", "/상태"], lambda: self.session.choose_model("off", stream=StringIO()))
                self.assertEqual(seen, [model_profiles.MODELS[7], tag])
                self.assertIsNone(self.session.requested_model())
                # 다시 실행하면 화면에서 고르지 않아도 저장한 선택으로 시작하고, 관찰을 켜면 그쪽 모델로 바꾼다.
                restarted = Session()
                self.assertEqual(restarted.model_choices, {"on": "", "off": tag})
                self.assertIn("화면 관찰 끌 때 " + tag, restarted.snapshot(0)["saved_conditions"])
                del seen[:]
                run(restarted, ["/상태", "/화면 켜기"], lambda: None)
                self.assertEqual(seen, [tag, model_profiles.MODELS[7]])
                self.assertIn("끄면 " + tag, restarted.state["model_info"])
                self.assertEqual(main.RuntimeState.load().model_choices, {"on": "", "off": tag})

                # 작업을 마치기 전에 종료를 요청해도 이미 접수한 기본 모델 복귀는 반영한다.
                final = Session()

                def reset_then_quit():
                    final.choose_model("off")
                    final.action(dict(action="quit", id="quit"))

                run(final, ["/상태"], reset_then_quit)
                self.assertEqual(main.RuntimeState.load().model_choices, {"on": "", "off": ""})

                # 시작 전 선택을 저장하지 못했으면 적용 완료로 알리지 않는다.
                failed = Session()
                failed.choose_model("off", tag)
                with patch.object(main, "_write_runtime_state", side_effect=OSError()), self.assertRaises(OSError):
                    run(failed, [], lambda: None)
                self.assertTrue(failed.model_pending)
                self.assertEqual(Session().model_choices, {"on": "", "off": ""})

    def test_app_commands_reach_the_main_loop_and_survive_restart(self):
        # 모델과 DB만 대체하고 실제 명령 처리·상태 저장·다시 읽기를 거친다.
        modules = {
            "emotion": SimpleNamespace(EmotionEngine=Mock()),
            "memory": SimpleNamespace(
                FactNotepad=Mock(), MemoryManager=Mock(), MemoryRetrieval=Mock(), RetrievedMemory=Mock()
            ),
        }
        with patch.dict(sys.modules, modules), redirect_stdout(StringIO()):
            sys.modules.pop("main", None)
            import main

            engine = modules["emotion"].EmotionEngine.return_value
            engine.arousal = engine.valence = engine.mood = 0.0
            engine.to_prompt_token.return_value = ""
            self.start()
            for i, command in enumerate(("/자자", "/화면 끄기", "/일어나", "/모델 확인")):
                self.session.action(dict(action="send", id=str(i), text=command))
            self.session.action(dict(action="quit", id="end"))
            import model_profiles

            profile = model_profiles.Profile("Mac", 7, 14)

            # 첫 화면 중지 때는 7B만 있고, 실행 중 14B를 설치한 뒤 관찰을 꺼 둔 채 설치 목록을 다시 읽는다.
            def installed(*sizes):
                models = [{"name": model_profiles.MODELS[size]} for size in sizes]
                return BytesIO(json.dumps({"models": models}).encode())

            listings = [installed(7), installed(7), installed(7, 14)]

            with patch.dict("os.environ", AGI_OLLAMA_MODEL="", AGI_OLLAMA_CHAT_URL=model_profiles.CHAT_URL), \
                    patch.object(model_profiles, "detect", return_value=profile), \
                    patch("urllib.request.urlopen", side_effect=listings) as request:
                main.main_loop(ui=self.session, eyes_enabled=True, interval_sec=0)
            self.assertEqual(request.call_count, 3)
            self.assertIn(model_profiles.MODELS[14], self.session.state["model_info"])
            self.assertIn("14B", self.session.state["model_label"])
            saved = main.RuntimeState.load()
            self.assertFalse(saved.eyes_enabled)
            self.assertFalse(saved.body_state.asleep)
            self.assertFalse(Session().observe)
            self.assertFalse(Path("recent_context.json").exists())

    def test_http_controls_share_one_session_and_cleanup_is_offline_only(self):
        server = self.enterContext(LocalServer(self.session))
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)

        def post(path, data, timeout=2):
            client = HTTPConnection(server.host, timeout=timeout)
            try:
                client.request(
                    "POST",
                    path,
                    json.dumps(data),
                    {
                        "Origin": "http://" + server.host,
                        "X-Baby": server.key,
                    },
                )
                response = client.getresponse()
                return response.status, json.loads(response.read())
            finally:
                client.close()

        self.assertEqual(post("/state", {})[1]["phase"], "ready")
        index = Path("memory_db/index.bin")
        index.parent.mkdir()
        index.write_text("원본", encoding="utf-8")
        with patch("app.read_page", _read_with_index_update):
            status, result = post("/records", {"key": "hot"}, timeout=10)
        self.assertEqual(status, 200, result)
        self.assertEqual(result["rows"][0]["text"], "원본")
        self.assertEqual(index.read_text(encoding="utf-8"), "원본")
        self.start()
        self.assertEqual(post("/remove", {"confirmation": "삭제"})[0], 400)
        self.assertEqual(post("/action", dict(action="send", id="1", text="안녕"))[0], 200)
        snapshot = post("/state", {})[1]
        self.assertEqual(snapshot["pending"], ["안녕"])
        self.assertIn("state", snapshot)
        # 전송 응답을 놓친 탭도 접수 여부를 확인할 수 있다. 바뀌지 않은 상태는 생략한다.
        update = post("/state", {"version": snapshot["version"], "request_id": "1"})[1]
        self.assertEqual(update["accepted"], "1")
        self.assertNotIn("state", update)
        self.session.report("state", dict(body_state={"asleep": False, "sleep_source": ""}, eyes_enabled=True))
        changed = post("/state", {"version": snapshot["version"], "request_id": "other"})[1]
        self.assertIsNone(changed["accepted"])
        self.assertTrue(changed["state"]["eyes_enabled"])
        self.assertEqual(self.session.get_and_clear(), "안녕")


if __name__ == "__main__":
    unittest.main()
