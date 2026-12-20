"""기질 설정과 발화 시각이 상태 파일·활동 기록에 반영되는지 확인합니다."""

from contextlib import chdir
import json
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class ActivityIOTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}))
        sys.modules.pop("main", None)
        import main

        self.main = main
        self.eye = SimpleNamespace(enabled=False)
        self.emotion = Mock(arousal=0.0, valence=0.0, mood=0.0)
        self.emotion.evaluate.return_value = ("", 0.0, 0.0)
        self.emotion.to_prompt_token.return_value = ""
        self.memory = Mock()
        self.memory.retrieve_memory.return_value = main.MemoryRetrieval()

    def test_preference_is_an_experiment_setting_across_sleep_and_restart(self):
        main = self.main
        state, rest, engine = main.RuntimeState(), main.RestScheduler(), main.ReasoningEngine()
        settings = dict(CONTACT_PREFERENCE_IN_PROMPT=0, CONTACT_PREFERENCE=-0.75)
        controls = main.experiment.controls(state.body_state, self.emotion, self.memory, rest, engine)
        main._change_settings(Mock(), state, self.eye, self.emotion, *controls, settings)
        main._set_sleep_state(state, asleep=True, source="manual")
        main._advance_rest(state, self.emotion, rest, 120, 120)
        main._set_sleep_state(state, asleep=False, source="manual")
        main._write_runtime_state(self.eye, self.emotion, state)
        restored = main.RuntimeState.load()
        self.assertEqual(restored.settings, settings)
        self.assertNotIn("social_need", restored.body_state.to_dict())
        self.assertNotIn("body_social_need", restored.body_state.to_memory_metadata())
        engine = main.ReasoningEngine()
        controls = main.experiment.controls(restored.body_state, self.emotion, self.memory, rest, engine)
        main.experiment.apply(*controls, restored.settings)
        self.assertEqual(engine.CONTACT_PREFERENCE, -0.75)
        self.assertFalse(engine.CONTACT_PREFERENCE_IN_PROMPT)
        main.experiment.apply(*controls, {})
        self.assertEqual(engine.CONTACT_PREFERENCE, -0.2)
        self.assertTrue(engine.CONTACT_PREFERENCE_IN_PROMPT)

    def test_speech_before_and_after_a_tool_shares_one_exchange(self):
        main = self.main
        state, engine = main.RuntimeState(), main.ReasoningEngine()
        engine.CONTACT_PREFERENCE = -0.8
        engine.RECENT_STEP_LIMIT = 0
        first, last = dict(JOY=0.2, SAD=0, ANG=0), dict(JOY=0.6, SAD=0, ANG=0)
        outputs = iter([
            dict(thought="덧셈부터 한다", response="두 수를 더할게요.", continue_thinking=True, expect=first),
            dict(thought="합을 확인한다", response="계산 전 초안", expect=dict(JOY=0.4, SAD=0, ANG=0),
                 tool=dict(name="calculate_math", args=dict(expression="2+3"))),
            dict(thought="계산값을 전한다", response="5예요.", continue_thinking=True, expect=last),
            dict(thought="더 할 말이 없다", response="", continue_thinking=False),
        ])
        events = []

        clock = self.enterContext(patch.object(main, "time", wraps=time))
        stamps = iter(("01", "02", "03", "04"))

        def reply(**kwargs):
            if kwargs["remaining_calls"] == engine.MAX_REASONING_CALLS - 1:
                self.assertEqual(main.RuntimeState.load().previous_expected_emotions, first)
                self.assertEqual(kwargs["recent_steps"], [
                    dict(index=1, time="2026-12-20 00:00:01", spoken="두 수를 더할게요.")
                ])
            clock.strftime.return_value = "2026-12-20 00:00:" + next(stamps)
            return engine._parse_response(json.dumps(next(outputs)))

        with patch.object(engine, "process", side_effect=reply):
            main._run_reasoning_cycle(
                self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                main.Stimulus("user", "2 더하기 3은?", input_time="2026-12-19 23:59:59"),
                report=lambda k, v: events.append((k, v)),
            )
        self.assertEqual([v for k, v in events if k in ("baby", "quiet")], ["두 수를 더할게요.", "5예요."])
        self.assertEqual([v for k, v in events if k == "reasoning"], [1, 2, 3, 4])
        finish = dict(events)["finish"]
        self.assertEqual((finish["spoke"], finish["reason"]), (True, "quiet"))
        self.assertEqual([t["baby"] for t in main._load_recent_context()], ["두 수를 더할게요.\n5예요."])
        self.assertEqual(main.RuntimeState.load().previous_expected_emotions, last)
        for kind, event in events:
            if kind == "inference":
                self.assertEqual(event["contact_preference"], -0.8)
                self.assertEqual(event["input_time"], "2026-12-19 23:59:59")
        context = main._format_recent_context(main._load_recent_context())
        self.assertIn("[2026-12-19 23:59:59] User:", context)
        self.assertIn("[2026-12-20 00:00:01 – 2026-12-20 00:00:03] Baby:", context)
        self.assertNotIn("00:00:04", context)

    def test_new_input_preserves_what_was_said_before_the_interruption(self):
        main = self.main
        state, engine = main.RuntimeState(), main.ReasoningEngine()
        events = {}
        answer = dict(thought="두 가지다", response="첫째는 비예요.", continue_thinking=True)
        with patch.object(engine, "process", return_value=engine._parse_response(json.dumps(answer))) as send:
            main._run_reasoning_cycle(
                self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                main.Stimulus("user", "날씨는?"), report=events.__setitem__,
                interruption=lambda: "input" if "baby" in events else "",
            )
        send.assert_called_once()
        self.assertEqual(events["finish"]["interruption"], "input")
        turns = main._load_recent_context()
        self.assertTrue(turns[0]["notice"])
        self.assertIn(answer["response"], main._format_recent_context(turns))
        self.assertNotIn(answer["response"], str(list(state.recent_activity)))
        self.assertNotIn(answer["response"], str(main.RuntimeState.load().last_experience))
