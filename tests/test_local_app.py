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
import time
import unittest
from urllib.error import HTTPError, URLError
from unittest.mock import Mock, patch

from app import LocalServer
from interaction import Control, single_runtime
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
            change({"MAX_REASONING_CALLS": 25})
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
            self.assertEqual((cortex.RECENT_STEP_LIMIT, cortex.RECENT_ACTIVITY_SECONDS), (6, 300))
            self.assertEqual((cortex.MAX_REASONING_CALLS, cortex.MAX_TURN_SECONDS, cortex.MAX_CALL_TOKENS), (24, 300, 2048))

            # 새 간격으로 저장한 뒤에도 이전 설정으로 예약한 긴 대기가 남지 않게 한다.
            state.clock.extra_seconds = 900
            scheduler.record_digest(0, 1000)
            scheduler.record_cold_review(0, 1000)
            before = scheduler.digest_retry_at, scheduler.cold_retry_at
            intervals = {"DIGEST_INTERVAL": 30, "COLD_REVIEW_INTERVAL": 60}
            with patch.object(main.time, "monotonic", return_value=110):
                with patch.object(main, "_write_runtime_state", side_effect=OSError("저장 실패")):
                    change(intervals)
                self.assertEqual((scheduler.digest_retry_at, scheduler.cold_retry_at), before)
                change(intervals)
                self.assertEqual((scheduler.digest_retry_at, scheduler.cold_retry_at), (1040, 1070))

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
            self.assertEqual(scheduler.digest_retry_at - state.clock.now(103), 35)
            self.assertEqual(state.recent_activity[0][0], 100)
            self.assertFalse(main._recent_activity_context(
                state, state.clock.now(103), "", limit=8, seconds=10, previous={},
            ))
            # 작업에 쓴 5초는 한 번만 흐른다. 배속을 낮춰도 이미 지난 시간은 변하지 않는다.
            self.assertEqual(state.clock.now(108), 120)
            scheduler.SLEEP_SPEED = 1
            self.assertEqual(main._advance_rest(state, emotion, scheduler, 4, 112), 4)
            self.assertEqual(state.clock.now(112), 124)

    def test_manual_wake_reports_rest_since_restart_before_processing_the_dream(self):
        self.session.action(dict(action="start", id="start", observe=False))
        with self.main_with_memory() as main:
            state = main.RuntimeState(eyes_enabled=False, settings={"SLEEP_SPEED": 20})
            state.body_state.mark_sleeping("manual")
            emotion = Mock(arousal=0., valence=0., mood=0.)
            emotion.to_prompt_token.return_value = ""
            clock, waits = [0.], []

            def wait(seconds):
                waits.append(seconds)
                # 첫 판정이 늦어져도 두 번째 판정은 누적 휴식 30초에 맞춘다.
                clock[0] += seconds + (.01 if len(waits) == 1 else 0)
                if len(waits) >= 2:
                    action = "wake" if len(waits) == 2 else "quit"
                    self.session.action(dict(action=action, id=action))

            def remember(*args):
                state.body_state.arousal = .95

            with (patch.dict("os.environ", AGI_OLLAMA_MODEL="test", AGI_ACTIVITY_LOG="off"),
                  patch.object(main.RuntimeState, "load", return_value=state),
                  patch.object(main, "EmotionEngine", return_value=emotion), patch.object(main, "MemoryManager"),
                  patch.object(main.time, "monotonic", side_effect=lambda: clock[0]),
                  patch.object(main.RestScheduler, "choose_activity", return_value="rest"),
                  patch.object(self.session, "wait", side_effect=wait),
                  patch.object(main, "_retain_dream_on_waking", side_effect=remember)):
                main.main_loop(ui=self.session, eyes_enabled=False, interval_sec=15)
            wake, = [e["value"] for e in self.session.snapshot(0)["events"] if e["kind"] == "wake"]
            self.assertEqual((wake["source"], wake["resumed"]), ("manual", True))
            self.assertAlmostEqual(waits[1], .74)
            self.assertEqual((wake["idle_seconds"], wake["recovery_seconds"]), (1.5, 30))
            self.assertEqual(wake["fatigue_added"], 0)
            self.assertAlmostEqual(wake["start_fatigue"] - wake["fatigue_recovered"], wake["body"]["fatigue"], places=4)
            self.assertNotEqual(wake["body"]["arousal"], .95)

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

    def test_relayed_speaker_stays_with_the_message_through_history_reload(self):
        self.start()
        with self.main_with_memory() as main:
            self.session.action(dict(action="send", id="one", speaker="다람", text="항구에 배가 왔어"))
            self.session.action(dict(action="send", id="two", text="봤어?"))
            message = self.session.get_and_clear()
            self.session.report("user", message)
            stimulus = main._collect_input(
                SimpleNamespace(enabled=False), Mock(), main.RuntimeState(), self.session, message,
            )
            self.assertEqual(stimulus.message, "(다람) 항구에 배가 왔어")
            event = self.session.snapshot(0)["events"][-1]
            self.assertEqual((event["speaker"], event["channel"]), ("다람", "app"))
            self.assertEqual(self.session.get_and_clear(), "봤어?")
            self.assertEqual(self.session.input_speaker, "")
            main._append_recent_context(
                dad_message=stimulus.text, speaker=stimulus.speaker, baby_response="응", inner_monologue="",
            )
            history = main._load_recent_context()
            self.assertIn(stimulus.message, main._format_recent_context(history))
            reopened = Session()
            reopened.report("history", history)
            self.assertEqual(reopened.snapshot(0)["events"][-2]["speaker"], "다람")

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

    def test_cancel_during_final_save_stops_playroom_before_queued_input(self):
        self.start()
        self.session.report("activity", "thought")
        self.session.action(dict(action="cancel", id="stop", turn=self.session.turn))
        self.session.action(dict(action="send", id="next", text="다음"))
        self.session.report("state", dict(
            eyes_enabled=False, body_state=dict(asleep=False, sleep_source=""), playroom=dict(tab_open=True),
        ))
        self.session.wait(0)
        self.assertEqual(self.session.get_and_clear(), Control.stop_playroom)
        self.assertEqual(self.session.get_and_clear(), "다음")
        self.assertFalse(self.session.cancellation_requested())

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
                retryable=False,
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

    def _cycle_with_responses(self, main, outputs, *, limit=24, recent=6, guide=1, cancel=False, selection=None,
                              conversation=None):
        state, events = main.RuntimeState(), []
        engine = main.ReasoningEngine(body_state=state.body_state)
        engine.MAX_REASONING_CALLS, engine.RECENT_STEP_LIMIT, engine.DRAWER_GUIDE = limit, recent, guide
        emotion = Mock(arousal=0., mood=0., valence=0.)
        emotion.evaluate.return_value = ("", 0., 0.)
        memory = Mock()
        memory.retrieve_memory.return_value = main.MemoryRetrieval()
        replies = [out if isinstance(out, Exception) else
                   BytesIO(json.dumps(dict(message=dict(content=json.dumps(out)))).encode()) for out in outputs]
        with patch("urllib.request.urlopen", side_effect=replies) as send:
            main._run_reasoning_cycle(
                main.VisualObserver(enabled=False), emotion, memory, main.FactNotepad(), engine, state,
                main.Stimulus("user", "확인"), report=lambda k, v: events.append((k, v)),
                interruption=lambda: "input" if cancel and send.call_count else "", recent_selection=selection,
                conversation=conversation,
            )
            prompts = [json.loads(call.kwargs["data"])["messages"][-1]["content"] for call in send.call_args_list]
        return prompts, [v for k, v in events if k == "inference"], events

    def test_browser_launch_failure_preserves_human_hint_outside_the_next_model_input(self):
        api = Mock()
        api.sync_playwright.return_value.start.side_effect = PermissionError("driver launch denied")
        with self.main_with_memory() as main, patch.dict(sys.modules, {"playwright.sync_api": api}):
            prompts, _, events = self._cycle_with_responses(main, [
                dict(thought="첫 화면 확인", tool=dict(name="browser", args=dict(action="home"))),
                dict(thought="실행 실패", response=""),
            ])
        tool, = [v for k, v in events if k == "tool"]
        self.assertEqual((tool["status"], tool["usage"]["web_requests"]), ("error", 0))
        self.assertIn("실행 권한", tool["usage"]["setup_hint"])
        self.assertIn("Sandboxed startup failed", prompts[1])
        self.assertNotIn("technical_logs", prompts[1])
        self.assertNotIn("HTTP request attempts", prompts[1])

    @staticmethod
    def _http_failure(code=500, message="prediction aborted, token repeat limit reached", headers=None):
        return HTTPError("http://localhost/api/chat", code, "error", headers or {},
                         BytesIO(json.dumps({"error": message}).encode()))

    def test_repeat_abort_reuses_a_confirmed_write_and_charges_both_attempts(self):
        with self.main_with_memory() as main:
            write = dict(name="write_file", args=dict(name="receipt.txt", text="42"))
            prompts, steps, events = self._cycle_with_responses(main, [
                dict(thought="저장", tool=write), self._http_failure(), dict(thought="확인", response="완료"),
            ], limit=3)
            self.assertEqual([v["status"] for k, v in events if k == "tool"], ["success"])
            self.assertEqual(Path("playroom/receipt.txt").read_text(encoding="utf-8"), "42")
            self.assertEqual(steps[1]["status"], "token_repeat")
            self.assertEqual(steps[2]["retry_of"], 2)
            self.assertEqual(steps[2]["finish_only_reason"], "budget")
            self.assertTrue(prompts[2].endswith(steps[2]["decision_hint"]))
            self.assertEqual(steps[2]["recent_steps"], steps[1]["recent_steps"])
            self.assertEqual(steps[2]["remaining_tokens_before"], main.ReasoningEngine.MAX_CALL_TOKENS)
            self.assertEqual(dict(events)["finish"]["calls"], 3)
            self.assertEqual(dict(events)["finish"]["reason"], "answered")

    def test_retry_uses_the_latest_due_observation_without_repeating_the_tool(self):
        first, second = "항구에 배 한 척", "항구에 배 두 척"
        with self.main_with_memory() as main:
            for recent in (0, 6):
                for due in (True, False):
                    with (self.subTest(recent=recent, due=due),
                          patch.object(main.Playroom, "due", side_effect=[True, due]),
                          patch.object(main, "_sample_watch", side_effect=[first, second]) as watch):
                        prompts, steps, events = self._cycle_with_responses(main, [
                            dict(thought="계산", tool=dict(name="calculate_math", args=dict(expression="456*789"))),
                            self._http_failure(), dict(thought="확인", response="봤어"),
                        ], limit=3, recent=recent)
                        self.assertEqual(steps[2]["retry_of"], 2)
                        self.assertEqual(watch.call_count, 1 + int(due))
                        self.assertEqual(steps[1]["observed"], first)
                        self.assertEqual(steps[2]["observed"], second if due else first)
                        self.assertEqual([v for k, v in events if k == "screen"], [first, second] if due else [first])
                        self.assertIn(first, prompts[1])
                        self.assertEqual(prompts[2].count(first), int(not due))
                        self.assertEqual(prompts[2].count(second), int(due))
                        self.assertEqual(prompts[2].count("359784"), 1)
                        self.assertEqual(sum(k == "tool" for k, _ in events), 1)

    def test_scheduled_observation_reaches_the_first_retry_and_uses_one_step(self):
        with self.main_with_memory() as main:
            for recent in (0, 6):
                with (patch.object(main, "_load_recent_context", return_value=[]),
                      patch.object(main.Playroom, "due", side_effect=[True, False]),
                      patch.object(main, "_sample_watch", return_value="배 두 척")):
                    prompts, steps, _ = self._cycle_with_responses(main, [
                        self._http_failure(), dict(thought="다시 세자", continue_thinking=True),
                        dict(thought="확인", response="두 척"),
                    ], limit=3, recent=recent)
                self.assertEqual([p.count("배 두 척") for p in prompts], [0, 1, int(bool(recent))])
                self.assertEqual([s["recent_used"] for s in steps], [0, 0, min(1, recent)])

    def test_screen_revocation_waiting_behind_a_message_blocks_only_monitor_capture(self):
        with self.main_with_memory() as main:
            state, ui, eye = main.RuntimeState(), main.InputQueue(), Mock(enabled=True)
            ui._messages.extend([(Control.screen_off, "", ""), ("새 말", "", "")])
            self.assertFalse(main._collect_input(eye, Mock(), state, ui, "첫 말").screen)
            ui._messages.pop()
            self.assertFalse(main._collect_input(eye, Mock(), state, ui, "첫 말").screen)
            eye.summarize_display.assert_not_called()
            room = state.playroom
            room.watch, room.target = "file", dict(target="file", method="ocr")
            with patch.object(main, "_sample_watch", return_value="파일 내용"):
                self.assertEqual(main._collect_input(eye, Mock(), state, ui, "첫 말").screen, "파일 내용")

    def test_turn_expiring_while_reading_chat_options_does_not_start_inference(self):
        with self.main_with_memory() as main, patch.object(main.time, "monotonic", return_value=100.) as clock:
            def slow_options():
                clock.return_value += main.ReasoningEngine.MAX_TURN_SECONDS + 1
                return {}

            chat = Mock()
            chat.chat_options.side_effect = slow_options
            prompts, steps, events = self._cycle_with_responses(main, [], conversation=chat)
        chat.chat_options.assert_called_once()
        self.assertEqual((prompts, steps), ([], []))
        self.assertNotIn("reasoning", dict(events))
        self.assertEqual(dict(events)["finish"]["calls"], 0)
        self.assertEqual(dict(events)["finish"]["reason"], "time_limit")

    def test_retry_never_overrides_stop_or_repeats_an_unrelated_failure(self):
        with self.main_with_memory() as main, patch("main.time.sleep") as sleep:
            fail = self._http_failure
            for outputs, limit, cancel, count, reason in (
                ([fail(), fail()], 24, False, 2, "token_repeat"),
                ([fail()], 1, False, 1, "token_repeat"),
                ([fail()], 24, True, 1, "interrupted"),
                ([fail(500, "out of memory")], 24, False, 1, "error"),
                ([fail(404)], 24, False, 1, "error"),
                ([fail(503, "busy", {"Retry-After": "60"})], 24, False, 1, "overloaded"),
                ([fail(503, "busy"), dict(thought="이제 됐다", response="확인")], 24, False, 2, "answered"),
            ):
                with self.subTest(reason=reason, limit=limit):
                    prompts, steps, events = self._cycle_with_responses(main, outputs, limit=limit, cancel=cancel)
                    self.assertEqual(len(prompts), count)
                    self.assertEqual(dict(events)["finish"]["reason"], reason)
                    self.assertEqual(sum("retry_of" in step for step in steps), count - 1)
            sleep.assert_called_once_with(1.0)

    def test_thought_repetition_uses_only_visible_steps_even_after_a_failed_attempt(self):
        more = dict(thought="다시 생각하자", response="", continue_thinking=True)
        with self.main_with_memory() as main:
            for recent in (8, 1, 0):
                prompts, steps, _ = self._cycle_with_responses(main, [
                    self._http_failure(), more, more, dict(thought="끝", response="마침"),
                ], recent=recent)
                self.assertEqual(steps[-1].get("thought_repeats"), 2 if recent == 8 else None)
                self.assertEqual(prompts[-1].count(more["thought"]), int(recent > 0))
                self.assertEqual("decision_hint" in steps[-1], recent == 8)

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
                    self.assertEqual(events["inference"]["sleep_tools"], "calculator" if sleep == "auto" else "manual")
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

    def test_failed_emotion_lookup_is_reported_separately_from_the_write(self):
        with self.main_with_memory() as main:
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.to_prompt_token.return_value = ""
            emotion.evaluate.side_effect = RuntimeError("정서 조회 실패")
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            pad, engine, events = main.FactNotepad(), main.ReasoningEngine(), {}
            write = dict(name="write_fact", args=dict(key="위치", value="다락방"))
            replies = [dict(thought="위치를 잊기 전에 적어 두자", tool=write),
                       dict(thought="실행 결과를 확인했다", response="적어 뒀어요")]
            with patch.object(engine, "process", side_effect=[engine._parse_response(json.dumps(r)) for r in replies]):
                main._run_reasoning_cycle(
                    SimpleNamespace(enabled=False), emotion, memories, pad, engine, main.RuntimeState(),
                    main.Stimulus("user", "적어 둬"), report=events.__setitem__,
                )
            self.assertIn("정서 조회 실패", events["error"])
            self.assertEqual(events["tool"]["status"], "success")
            self.assertEqual(main.FactNotepad().facts["위치"], "다락방")

    def test_slash_text_is_speech_and_only_app_controls_change_state(self):
        with self.main_with_memory() as main:
            self.start()
            self.session.action(dict(action="send", id="1", text="/자자"))
            self.session.action(dict(action="send", id="2", text="/사실 저장 아기 이름 = 다람"))
            self.assertEqual(self.session.interruption(autonomous=False), "input")
            self.assertFalse(self.session.snapshot(0)["pending_control"])
            self.session.action(dict(action="sleep", id="3"))
            self.session.action(dict(action="quit", id="4"))
            emotion = Mock(arousal=0.0, valence=0.0, mood=0.0)
            emotion.to_prompt_token.return_value = ""
            with (
                patch.dict("os.environ", AGI_OLLAMA_MODEL="test", AGI_ACTIVITY_LOG="off"),
                patch.object(main, "EmotionEngine", return_value=emotion),
                patch.object(main, "MemoryManager"),
                patch.object(main, "_run_reasoning_cycle") as decide,
            ):
                main.main_loop(ui=self.session, eyes_enabled=False, interval_sec=0)
            self.assertEqual([call.args[6].message for call in decide.call_args_list],
                             ["/자자", "/사실 저장 아기 이름 = 다람"])
            self.assertNotIn("아기 이름", main.FactNotepad().facts)
            self.assertEqual(main.RuntimeState.load().body_state.sleep_source, "manual")

    def test_writes_never_replace_a_different_entry_after_text_cleanup(self):
        with self.main_with_memory() as main:
            pad = main.FactNotepad()
            pad.add_fact("가람", "천 원")
            pad.add_fact("가람171", "천 원")
            before = Path("facts.json").read_bytes()
            for key, value in (("가람北", "원"), ("가람", "원北"), ("가람<FACT>", "원")):
                with self.subTest(key=key, value=value):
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

    def test_idle_drawer_and_manual_reach_the_next_decision_without_a_chat_message(self):
        with self.main_with_memory() as main:
            state = main.RuntimeState(eyes_enabled=False)
            ui, eye = main.InputQueue(), main.VisualObserver(enabled=False)
            memory, emotion = Mock(), Mock(arousal=0.0, mood=0.0, valence=0.0)
            memory.sample_recall_seed.return_value = ("", [])
            emotion.to_prompt_token.return_value = ""
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            stimulus = main._collect_input(eye, memory, state, ui, "")
            requests, events = [], []
            actions = iter([
                {"name": "drawer", "args": {"query": "곱하기"}},
                {"name": "drawer", "args": {"id": "calculate_math"}},
                {"name": "calculate_math", "args": {"expression": "12*9"}},
                None,
            ])

            def respond(request, *, data, timeout):
                requests.append(json.loads(data)["messages"])
                reply = {"thought": "확인한다.", "tool": next(actions), "response": ""}
                return BytesIO(json.dumps({"done": True, "message": {"content": json.dumps(reply)}}).encode())

            with patch("urllib.request.urlopen", side_effect=respond):
                main._run_reasoning_cycle(
                    eye, emotion, memory, main.FactNotepad(), main.ReasoningEngine(), state, stimulus,
                    report=lambda k, v: events.append((k, v)),
                )
            steps = [value for kind, value in events if kind == "inference"]
            self.assertEqual([step.get("drawer_input") for step in steps], [None, "search", "manual", None])
            self.assertEqual(steps[2]["drawer_items"], ["calculate_math"])
            self.assertNotIn("calculate_math", str(requests[0]))
            self.assertIn("[Thought]", requests[0][1]["content"])
            self.assertIn("calculate_math", requests[1][1]["content"])
            self.assertIn("expression", requests[2][1]["content"])
            self.assertIn("108", requests[3][1]["content"])
            self.assertEqual(main._load_recent_context(), [])

    def test_drawer_search_shows_a_manual_call_without_executing_the_result(self):
        with self.main_with_memory() as main:
            memory, emotion = Mock(), Mock(arousal=0.0, mood=0.0, valence=0.0)
            memory.retrieve_memory.return_value = main.MemoryRetrieval()
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            engine = main.ReasoningEngine()
            engine.MAX_REASONING_CALLS = 5
            query = {"name": "drawer", "args": {"action": "list", "query": "python run"}}
            requests, events = [], []

            def respond(request, *, data, timeout):
                system, prompt = json.loads(data)["messages"]
                requests.append(prompt["content"])
                if len(requests) == 3:
                    # 검색 뒤 모델에 보여 준 예시가 실제로 설명서를 여는지 확인한다.
                    call = prompt["content"].rsplit('"tool": ', 1)[-1]
                    action = json.JSONDecoder().raw_decode(call)[0]
                else:
                    action = query if len(requests) < 5 else None
                reply = {"thought": str(len(requests)), "tool": action, "response": "" if action else "확인"}
                return BytesIO(json.dumps({"done": True, "message": {"content": json.dumps(reply)}}).encode())

            with patch("urllib.request.urlopen", side_effect=respond), patch.dict(sys.modules, {"pydantic_monty": None}):
                main._run_reasoning_cycle(
                    main.VisualObserver(enabled=False), emotion, memory, main.FactNotepad(), engine,
                    main.RuntimeState(), main.Stimulus("user", "도구 확인"), report=lambda k, v: events.append((k, v)),
                )
            steps = [v for k, v in events if k == "inference"]
            self.assertNotIn("python_importable", steps[0])
            self.assertFalse(steps[1]["python_importable"])
            self.assertEqual(steps[2]["drawer_repeats"], 2)
            self.assertEqual(steps[3]["drawer_input"], "manual")
            self.assertEqual(steps[3]["drawer_items"], ["python"])
            self.assertIn('"action": "detail"', steps[2]["decision_hint"])
            self.assertTrue(requests[2].endswith(steps[2]["decision_hint"]))
            self.assertEqual(steps[4]["finish_only_reason"], "budget")
            self.assertNotIn("decision_hint", steps[4])
            self.assertEqual(requests[4].count("python · 파이썬 실행"), 2)  # 목록 한 번과 설명서 한 번
            self.assertEqual([v["name"] for k, v in events if k == "tool"], ["drawer"] * 4)

    def test_drawer_reuses_a_visible_manual_and_counts_repeats_even_on_the_final_call(self):
        search = dict(thought="찾기", tool=dict(name="drawer", args=dict(action="list", query="곱하기")))
        manual = dict(thought="읽기", tool=dict(name="drawer", args=dict(action="detail", id="calculate_math")))
        final = dict(thought="확인", response="끝")
        with self.main_with_memory() as main:
            prompts, steps, _ = self._cycle_with_responses(main, [manual, search, search, search, final], limit=5)
            self.assertIn("Step 1", steps[2]["decision_hint"])
            self.assertIn("One action left", steps[3]["decision_hint"])
            self.assertEqual(steps[4]["drawer_repeats"], 3)
            self.assertNotIn("decision_hint", steps[4])
            _, steps, _ = self._cycle_with_responses(main, [search, final], guide=2)
            self.assertNotIn('"action": "detail"', steps[1]["decision_hint"])

    def test_repeated_observation_costs_a_look_but_does_not_force_another_thought(self):
        with self.main_with_memory() as main:
            state = main.RuntimeState(eyes_enabled=False)
            room, trace = state.playroom, Mock()
            eye = Mock(enabled=False)
            views = iter([(b"A", "[OCR] port"), (b"B", "[OCR] port"), (b"B", "[OCR] ship")])

            def observe(image, *, on_frame, **kwargs):
                pixels, text = next(views)
                on_frame(pixels)
                return text

            eye.observe.side_effect = observe
            # 검색을 거부해도 앞서 열어 둔 탭은 유효하다.
            tab = Mock(has_tab=True, seconds_to_limit=float("inf"), used_seconds=0.0)
            with patch.object(room, "browser", tab) as browser:
                browser.screenshot.return_value = b"frame"
                room.observe(eye, "browser", method="ocr", repeat_seconds=10)
                browser.run.side_effect = PermissionError
                with self.assertRaises(PermissionError):
                    room.execute("browser", {"action": "search", "value": "배"}, eye)
                room.next_check = time.monotonic()
                result = main._collect_input(eye, Mock(), state, main.InputQueue(), "", watch_only=True, trace=trace)
                self.assertIsNone(result)
                self.assertEqual(trace.call_args.args[1]["status"], "same_summary")
                self.assertFalse(trace.call_args.args[1]["same_frame"])
                self.assertEqual(trace.call_args.args[1]["interval"], 30)
                room.next_check = time.monotonic()
                result = main._collect_input(eye, Mock(), state, main.InputQueue(), "", watch_only=True, trace=trace)
            self.assertTrue(trace.call_args.args[1]["same_frame"])
            self.assertEqual(result.screen, "browser [OCR] ship")
            self.assertFalse(room.due())

    def test_conversation_can_join_or_interrupt_the_selected_view_without_a_second_capture(self):
        with self.main_with_memory() as main:
            state, ui, eye = main.RuntimeState(), Mock(input_speaker="가람"), Mock(enabled=True)
            room = state.playroom
            eye.observe.side_effect = ["port", "ship", "wave", "bird"]
            with patch("play_files.image", return_value=b"image") as image:
                room.observe(eye, "file", name="항구.png", method="ocr", region=[0, 0, .5, 1], repeat_seconds="auto")
                self.assertFalse(room.due())
                self.assertIn("항구.png", room.pace())
                first = main._collect_input(eye, Mock(), state, ui, "뭐 보여?")
                self.assertEqual((first.speaker, first.screen), ("가람", "file 항구.png ship"))
                room.last_forwarded = first.screen

                # 같은 대상을 30초마다 보는 것으로 바꿔도 간격 변경 자체는 화면을 읽지 않는다.
                room.pace(repeat_seconds=30)
                self.assertEqual(image.call_count, 2)
                self.assertFalse(main._collect_input(eye, Mock(), state, ui, "그래?").screen)
                room.next_check = time.monotonic()
                during = main._collect_input(eye, Mock(), state, ui, "지금은?")
                self.assertEqual(during.screen, "file 항구.png wave")
                room.last_forwarded = during.screen

                # 예약 관찰을 처리하는 도중에 들어온 말은 새로 읽은 장면과 함께 들어간다.
                ui.should_interrupt_idle.side_effect = [False, True]
                room.next_check = time.monotonic()
                self.assertIsNone(main._collect_input(eye, Mock(), state, ui, "", watch_only=True))
                joined = main._collect_input(eye, Mock(), state, ui, "새야?")
                self.assertEqual(joined.screen, "file 항구.png bird")
                self.assertEqual(image.call_count, 4)
                self.assertEqual(eye.observe.call_args.kwargs["region"], [0, 0, .5, 1])
                room.pace(watch="off")
                self.assertFalse(main._collect_input(eye, Mock(), state, ui, "됐어").screen)
                eye.summarize_display.assert_not_called()

    def test_unreadable_screen_does_not_replace_or_retrigger_last_observation(self):
        with self.main_with_memory() as main:
            eye = main.VisualObserver()
            state = main.RuntimeState(last_visual_summary="[OCR fallback] Visible text: 17¹")
            memories = Mock()
            memories.sample_recall_seed.return_value = ("", [])
            ui = main.InputQueue()
            with (
                patch.object(eye, "capture_display", side_effect=[[], ["a"], ["a"], ["a"], ["b"]]),
                patch.object(eye, "_load_model"),
                patch.object(eye, "_get_screen_text", side_effect=[[], ["漢"], ["17¹"], ["171"]]),
            ):
                inputs = [main._collect_input(eye, memories, state, ui, user_message="") for _ in range(5)]
                self.assertTrue(all(item.origin == "thought" and not item.screen for item in inputs[:4]))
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
                self.assertEqual(process.call_args.kwargs["finish_only_reason"], reason)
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
                    self.assertEqual(process.call_args.kwargs["finish_only_reason"], limit or "")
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
                    response_text="", tool_results=[], inner_monologue="",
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

            # 반대로 먼저 말을 건 경우에는 그때의 예측을 다음 대화에 한 번 쓴다.
            run(dict(thought="같이 보자", response="배 구경할래?", expect=first), visual="배가 왔다", message="")
            state = main.RuntimeState.load()
            self.assertEqual(state.previous_expected_emotions, first)
            run(dict(thought="대답을 들었다", response="응", expect=second), message="좋아")
            self.assertEqual(emotion.evaluate.call_args_list[-2].kwargs["expected_emotions"], first)

    def test_correction_at_end_survives_storage_and_recent_context_reload(self):
        with self.main_with_memory() as main:

            memories = Mock()
            for size in (420, 3500):
                message = "11월까지 천 원. " + ("가" if size == 420 else "…") * size + " 12월부터 원."
                answer = "11월에는 " + "나" * size + " 12월에는 17원."
                tools = [
                    main.ToolResult("calculate_math", {}, "success", "17000"),
                    main.ToolResult("observe", {}, "success", "항구에 빨간 배"),
                    main.ToolResult("read_note", {}, "success", "Note 1\n본문은 별도 보관"),
                    main.ToolResult("browser", {"action": "close"}, "success", "Closed."),
                ]
                result = ' | [TOOL COMPLETED #4] browser({"action": "close"}): Closed.'
                main._store_interaction_memory(
                    memories, emotion_token="", current_arousal=0.4, valence=0.2, surprise=0.0,
                    memory_kind="episode", visual_summary="표", user_message=message,
                    response_text=answer, tool_results=tools, inner_monologue="확인",
                    before_prediction=None, memory_target="user input", next_prediction=None,
                )
                saved = memories.store_memory.call_args.args[0]
                self.assertLessEqual(len(saved), main.MemoryManager.MAX_MEMORY_CONTENT_CHARS)
                self.assertTrue(saved.endswith(result))
                self.assertIn("17000", saved)
                self.assertNotIn("본문은 별도 보관", saved)
                self.assertIn("12월부터 원.", saved)
                self.assertIn("12월에는 17원.", saved)
                if size == 420:
                    self.assertIn("항구에 빨간 배", saved)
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
            actions = iter(["첫 질문", "다음 질문", None])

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
                if len(requests) == 1:
                    # 자율 발화의 생략 표시와 원래 공백이 겹쳐도 같은 이력으로 인식해야 한다.
                    answer["response"] = "확인" + "가" * 127 + " " + "나" * 120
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
            # 먼저 건넨 말은 남더라도 가려 둔 교정은 후속 판단까지 빠진다.
            self.assertEqual([c["recent_count"] for c in calls], [1, 2, 2, 4])
            self.assertIn("Baby: 확인", calls[1]["initial_context"]["recent"])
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
                    self.assertEqual(snapshot["state"]["inference_index"], first["index"])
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
            self.assertEqual(followup["facts"], "- 단위: 천 원")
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
                self.assertEqual(later.count("일단 합쳤어"), 1)
                self.assertNotIn("[Recall] 주문서", later)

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
                    first = json.loads(send.call_args_list[0].kwargs["data"])["messages"]
                    self.assertIn("목요일", "\n".join(m["content"] for m in first))
                    self.assertNotIn("목요일", prompt)
                    self.assertEqual(events["inference"]["earlier_steps_omitted"], 3)
                    for item in steps[:-6]:
                        self.assertNotIn(item["thought"], prompt)
                    sent = events["inference"]["recent_steps"]
                    self.assertEqual([{k: v for k, v in row.items() if k != "time"} for row in sent], steps[-6:])
                    self.assertIn(f"[{stimulus.input_time}]", messages[-1]["content"])
                    for row in sent:
                        self.assertIn(f"Step {row['index']} [{row['time']}]", prompt)
                    for item in steps[-6:]:
                        self.assertEqual(prompt.count(item["thought"]), 1)

    def test_recent_activity_and_current_steps_share_space_in_each_request(self):
        with self.main_with_memory() as main:
            recent = main.RecentSelection([{"dad": "월요일", "baby": "확인"}], ())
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
                        state, main.Stimulus("user", "이어서"), recent_selection=recent,
                        report=lambda k, v: calls.append(v) if k == "inference" else None,
                    )
                    prompts = ["\n".join(m["content"] for m in json.loads(c.kwargs["data"])["messages"])
                               for c in send.call_args_list]
                    self.assertEqual(["이전 초안" in p for p in prompts], visible)
                    self.assertEqual([bool(c.get("initial_context", {}).get("activity") or c.get("earlier_activity"))
                                      for c in calls], visible)
                    for i, (prompt, call) in enumerate(zip(prompts, calls, strict=True)):
                        included = i + int(visible[i]) < limit
                        self.assertEqual("월요일" in prompt, included)
                        self.assertEqual(call["recent_count"], int(included))
                        self.assertEqual(prompt.count("항목"), min(limit, i))
                        self.assertEqual(len(call["recent_steps"]), min(limit, i))

    def test_actions_and_speech_displace_exchanges_without_refilling_an_omitted_slot(self):
        with self.main_with_memory() as main:
            turns = [{"dad": f"과거{i}"} for i in range(1, 9)]
            selection = main.RecentSelection(turns, (6,))
            actions = [
                dict(thought="곱을 구하자", tool=dict(name="calculate_math", args=dict(expression="137*6"))),
                dict(thought="중간 안내", response="계산 중", continue_thinking=True),
                dict(thought="계산 도구 찾기", tool=dict(name="drawer", args=dict(action="list"))),
                dict(thought="배송료", tool=dict(name="calculate_math", args=dict(expression="21*2"))),
                dict(thought="조건 검토", continue_thinking=True),
                dict(thought="완료", response="끝"),
            ]
            for limit in (4, 6):
                with self.subTest(limit=limit):
                    prompts, steps, _ = self._cycle_with_responses(main, actions, recent=limit, selection=selection)
                    self.assertEqual(len(steps), 6)
                    self.assertEqual(steps[0]["recent_count"], limit - 1)
                    self.assertEqual(steps[1]["recent_count"], limit - 2)
                    self.assertNotIn("과거6", steps[0]["initial_context"]["recent"])
                    self.assertNotIn(f"과거{8-limit}", steps[0]["initial_context"]["recent"])
                    self.assertNotIn(f"과거{9-limit}", steps[1]["recent"])
                    self.assertEqual(steps[-1]["recent_count"], int(limit == 6))
                    self.assertIn("계산 중", prompts[-1])
                    self.assertEqual("137*6" in prompts[-1], limit == 6)
                    self.assertEqual("822" in prompts[-1], limit == 6)
                    self.assertEqual(len(main._load_recent_context()), 8)

    def test_expiry_mid_task_does_not_introduce_older_chat_into_the_next_prompt(self):
        with self.main_with_memory() as main:
            state = main.RuntimeState()
            for i in (1, 2, 3):
                state.recent_activity.append((10, dict(index=i, thought=f"작업{i}")))
            stored = [{"dad": f"질문{i}"} for i in range(1, 9)]
            recent = main.RecentSelection(stored, ())
            for now, steps in [(309, []), (311, [(1, dict(time="10:00", thought="검토"))])]:
                history = main._recent_context_for_prompt(
                    state, recent, steps, None, limit=4, seconds=300, now=now, cue="", previous={}, view="", exclude=(),
                )
                self.assertEqual(len(history.activity), 3 if now == 309 else 0)
                self.assertEqual(history.used, 4 if now == 309 else 2)
                self.assertEqual(history.exchanges, 1)
                self.assertIn("질문8", history.conversation)
                self.assertNotIn("질문7", history.conversation)
            self.assertEqual(len(stored), 8)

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
                    self.assertEqual([v.get("calculation_repeats") for k, v in events if k == "inference"],
                                     [None, None, 2, None, None, None])
                    self.assertEqual([v["result"] for k, v in events if k == "tool"], ["41"] * 3)
                    results = [(k, v["requested_at_call"]) for k, v in events if k in ("tool", "recall")]
                    points = [(v["after_inference"], v["inference_index"]) for k, v in events
                              if k == "state" and "after_inference" in v]
                    self.assertEqual(points, results)
                    self.assertNotIn("inference_index", json.loads(main.RUNTIME_STATE_PATH.read_bytes()))
                    steps = [v for k, v in events if k == "inference"][-1]["recent_steps"]
                    action = json.loads(send.call_args.kwargs["data"])["messages"][-1]["content"]
                    self.assertEqual(steps[-1]["lookup"]["status"], "empty")
                    self.assertEqual(len(state.recent_activity), min(6, limit))
                    if not limit:
                        self.assertEqual([r["index"] for r in steps], [5])
                        self.assertNotIn("17+24", action)
                        self.assertNotIn("16+25", action)
                        after = json.loads(send.call_args_list[2].kwargs["data"])["messages"][-1]["content"]
                        self.assertEqual(after.count("17+24"), 1)
                        self.assertNotIn("times in a row", after)
                        continue
                    self.assertEqual([(r["index"], r.get("end_index")) for r in steps[:2]], [(1, 2), (3, None)])
                    positions = [action.index(x) for x in ("총액", "Steps 1–2", "17+24", "16+25", "부록의 표")]
                    self.assertEqual(positions, sorted(positions))
                    self.assertEqual(action.count('completed: "41"'), 2)
                    self.assertEqual(action.count("조건이 빠졌나"), 1)
                    for slots, first in ((6, 1), (5, 2)):
                        earlier = main._recent_activity_context(
                            state, main.time.monotonic(), "", limit=slots, seconds=0, previous={},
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
            limit = main.ReasoningEngine.MAX_REASONING_CALLS
            tokens = limit * main.ReasoningEngine.MAX_CALL_TOKENS
            self.assertEqual([c["remaining_tokens_before"] for c in calls if c["index"] == 1], [tokens] * 3)
            self.assertGreater(calls[11]["body_before"]["fatigue"], calls[0]["body_before"]["fatigue"])
            self.assertEqual([(e.get("interruption"), e["remaining_calls"]) for e in ends],
                             [("input", limit - 11), ("input", limit - 2), (None, limit - 2)])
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
            record = ("[Memory ID: mem_order] [VIVID/threat: 20261210_003350] "
                      "(Source: experience, Recency: now, Importance: SIGNIFICANT, Arousal: 0.63) "
                      "[TRAUMA] What dad is looking at: | Context: 묶음마다 포장 "
                      "| Expect: JOY=0.37, SAD=0.63, ANG=0.00 | Thought: 서운했다. | Spoke: 알았어요.")
            memories.retrieve_memory.side_effect = [
                main.MemoryRetrieval([main.RetrievedMemory("mem_order", record)],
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
            for text in ("묶음마다 포장", "이후 합포장", "SAD=0.63"):
                self.assertEqual([prompt.count(text) for prompt in prompts], [0, 1, 1, 1, 0])
            self.assertEqual(prompts[2].count("새 사건 "), 3)
            self.assertNotIn("묶음마다 포장", Path("runtime_state.json").read_text(encoding="utf-8"))

    def test_already_queued_message_limits_only_the_first_request_to_a_draft(self):
        with self.main_with_memory() as main:
            self.start()
            memory, emotion = Mock(), Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memory.retrieve_memory.return_value = main.MemoryRetrieval()
            eye, state = main.VisualObserver(enabled=True), main.RuntimeState()
            args = eye, emotion, memory, main.FactNotepad(), main.ReasoningEngine(), state
            for name in ("달", "별"):
                self.session.action(dict(action="send", id=name, speaker=name, text="언제 볼까?"))
            answers = [json.dumps(dict(thought="시간", response=t)) for t in ("한 시", "두 시")]
            replies = [BytesIO(json.dumps(dict(message=dict(content=a))).encode()) for a in answers]
            events = []
            with patch("urllib.request.urlopen", side_effect=replies) as send, \
                    patch.object(eye, "summarize_display", return_value="시간표") as capture:
                for _ in replies:
                    message = self.session.get_and_clear()
                    stimulus = main._collect_input(eye, memory, state, self.session, message)
                    main._run_reasoning_cycle(*args, stimulus, report=lambda k, v: events.append((k, v)),
                                              interruption=lambda: self.session.interruption(autonomous=False))
            first, second = [json.loads(c.kwargs["data"])["messages"][0]["content"] for c in send.call_args_list]
            capture.assert_called_once()
            self.assertNotIn("시간표", first)
            self.assertIn("시간표", second)
            self.assertIn("unsent draft", first)
            self.assertNotIn("Budget including", first)
            self.assertNotIn('"name":"drawer"', first)
            self.assertIn('"name":"drawer"', second)
            self.assertEqual(second.count("한 시"), 1)
            self.assertEqual([v["finish_only_reason"] for k, v in events if k == "finish"], ["input", None])
            self.assertEqual([v for k, v in events if k == "baby"], ["두 시"])

    def test_unspoken_answer_is_recent_context_only_for_new_speech(self):
        with self.main_with_memory() as main:
            emotion = Mock(arousal=0.0, mood=0.0, valence=0.0)
            emotion.evaluate.return_value = ("", 0.0, 0.0)
            memories = Mock()
            memories.retrieve_memory.return_value = main.MemoryRetrieval()
            engine = main.ReasoningEngine()
            for message, incoming, cancel in (("", "다음 질문", False), ("첫 질문", "다음 질문", False),
                                              ("취소할 질문", "다음 질문", True), ("첫 질문", "/상태", False),
                                              ("첫 질문", Control.screen_off, False)):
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
                        if isinstance(incoming, Control):
                            self.session.action(dict(action=incoming.name, id="next"))
                        else:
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
                    publish = isinstance(incoming, Control)
                    self.assertEqual(events["finish"]["reason"], "answered" if publish else "interrupted")
                    now = main.time.monotonic()
                    def recent(at):
                        return main._recent_activity_context(state, at, "", limit=engine.RECENT_STEP_LIMIT,
                                                             seconds=engine.RECENT_ACTIVITY_SECONDS, previous={})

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
            self.assertEqual(events["recall"]["matches"][0]["text"], "부록 유지")
            self.assertNotIn('"matches":', prompts[4])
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
            run(write, calc, cut)
            receipt = ["write_diary_file (날씨): completed"]
            # 저장 사실은 첫 판단에만 보충한다. 중복 검사 기록이 매번 모델의 답을 알려 주지 않는다.
            self.assertEqual(run(calc, reply), ("success", [receipt, None]))
            self.assertEqual(diary.read_text(encoding="utf-8").count("소나기"), 3)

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
        Path("facts.json").write_text('{"나이": null}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "나이"):
            records.read_page("facts", 0)

    def test_incomplete_memory_read_is_not_an_empty_page_or_a_deletion_list(self):
        collection = Mock()
        collection.count.return_value = records.PAGE_SIZE + 1
        collection.get.return_value = dict(ids=["a"], documents=["기록 漢"], metadatas=[{}])
        with patch.object(records, "collection_for", return_value=collection):
            self.assertEqual(records.read_page("cold", 1)["rows"][0]["text"], "기록 漢")
            with self.assertRaises(ValueError):
                records.read_page("cold", 0)
            with self.assertRaises(ValueError):
                records.cleanup_preview()
            collection.delete.assert_not_called()

    def test_cleanup_requires_unchanged_review_and_verifies_deletion(self):
        with patch.dict(sys.modules, {"chromadb": Mock()}):
            from web import diagnostics

            rows = {"a": "한글", "b": "한자 漢 포함"}
            collection = Mock()
            collection.count.side_effect = lambda: len(rows)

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
        for i, action in enumerate(("sleep", "wake")):
            self.session.action(dict(action=action, id=str(i)))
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

    def test_vision_specific_model_choice_applies_between_turns_and_survives_restart(self):
        import model_profiles
        from web import gguf

        tag = "baby-large:latest"
        seen = []

        def run(session, actions, step):
            # 버튼 요청을 하나 처리할 때마다 적용된 모델을 적는다. 첫 틈에 step을 하고 다음 틈에 끝낸다.
            steps = [step, lambda: session.action(dict(action="quit", id="end"))]

            def idle(_):
                seen.append(session.state["model_info"].splitlines()[0])
                steps.pop(0)()
                if len(seen) < len(actions):
                    # 실제 UI처럼 앞선 설정이 적용된 뒤에 다음 버튼을 누른다.
                    session.action(dict(action=actions[len(seen)], id=str(len(seen))))

            def report(kind, value):
                if kind == "model_done":
                    self.assertEqual(main.RuntimeState.load().model_choices, value)
                Session.report(session, kind, value)

            session.action(dict(action="start", id="start", observe=False))
            session.report("state", {"body_state": {}, "eyes_enabled": False})
            if actions:
                session.action(dict(action=actions[0], id="0"))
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
                    run(self.session, ["sleep", "wake"], lambda: self.session.choose_model("on", stream=StringIO()))
                self.assertEqual(seen, [model_profiles.MODELS[7], tag])
                self.assertIsNone(self.session.requested_model())
                # 다시 실행해도 선택은 유지한다. OCR 전용으로 바꾸면 다른 추론 모델을 쓴다.
                restarted = Session()
                self.assertEqual(restarted.model_choices, {"on": tag, "off": ""})
                self.assertIn("시각 모델 켤 때 " + tag, restarted.snapshot(0)["saved_conditions"])
                del seen[:]
                run(restarted, ["screen_on", "screen_off"],
                    lambda: restarted.action(dict(action="vision", ocr=True, id="ocr")))
                self.assertEqual(seen, [tag, model_profiles.MODELS[7]])
                self.assertIn("켜면 " + tag, restarted.state["model_info"])
                self.assertEqual(main.RuntimeState.load().model_choices, {"on": tag, "off": "", "vision": "ocr"})

                # 작업을 마치기 전에 종료를 요청해도 이미 접수한 기본 모델 복귀는 반영한다.
                final = Session()

                def reset_then_quit():
                    final.choose_model("on")
                    final.action(dict(action="quit", id="quit"))

                run(final, ["screen_off"], reset_then_quit)
                self.assertEqual(main.RuntimeState.load().model_choices, {"on": "", "off": "", "vision": "ocr"})

                # 시작 전 선택을 저장하지 못했으면 적용 완료로 알리지 않는다.
                failed = Session()
                failed.choose_model("off", tag)
                with patch.object(main, "_write_runtime_state", side_effect=OSError()), self.assertRaises(OSError):
                    run(failed, [], lambda: None)
                self.assertTrue(failed.model_pending)
                self.assertEqual(Session().model_choices, {"on": "", "off": "", "vision": "ocr"})

    def test_app_controls_reach_the_main_loop_and_survive_restart(self):
        # 모델과 DB만 대체하고 실제 버튼 처리·상태 저장·다시 읽기를 거친다.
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
            for i, action in enumerate(("sleep", "screen_off", "wake", "refresh_model")):
                self.session.action(dict(action=action, id=str(i)))
            self.session.action(dict(action="quit", id="end"))
            import model_profiles

            profile = model_profiles.Profile("Mac", 14, 32)

            # 화면을 끄는 것만으로 모델을 바꾸지 않는다. 설치 확인을 눌러 14B를 적용한다.
            def installed(*sizes):
                models = [{"name": model_profiles.MODELS[size]} for size in sizes]
                return BytesIO(json.dumps({"models": models}).encode())

            listings = [installed(7), installed(7, 14)]

            with patch.dict("os.environ", AGI_OLLAMA_MODEL="", AGI_OLLAMA_CHAT_URL=model_profiles.CHAT_URL), \
                    patch.object(model_profiles, "detect", return_value=profile), \
                    patch("urllib.request.urlopen", side_effect=listings) as request:
                main.main_loop(ui=self.session, eyes_enabled=True, interval_sec=0)
            self.assertEqual(request.call_count, 2)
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
