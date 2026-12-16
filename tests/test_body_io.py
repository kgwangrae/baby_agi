"""교류 시각과 응답 출처가 상태 파일·활동 기록에 반영되는지 확인합니다."""

from contextlib import chdir
import json
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class SocialNeedIOTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}))
        sys.modules.pop("main", None)
        import main

        self.main = main
        self.clock = self.enterContext(patch.object(main, "time", wraps=time)).monotonic
        self.clock.return_value = 0
        self.eye = SimpleNamespace(enabled=False)
        self.emotion = Mock(arousal=0.0, valence=0.0, mood=0.0)
        self.emotion.evaluate.return_value = ("", 0.0, 0.0)
        self.emotion.to_prompt_token.return_value = ""
        self.memory = Mock()
        self.memory.retrieve_memory.return_value = main.MemoryRetrieval()

    def test_setting_change_sleep_and_restart_keep_only_awake_runtime(self):
        main = self.main
        state, rest = main.RuntimeState(), main.RestScheduler()
        body = state.body_state
        body.update_social_need(0)
        self.clock.return_value = 7200
        controls = main.experiment.controls(body, self.emotion, self.memory, rest, Mock())
        settings = dict(SOCIAL_NEED_HALF_LIFE=60, SOCIAL_RELIEF_FRACTION=0.25, SOCIAL_NEED_IN_PROMPT=0)
        main._change_settings(Mock(), state, self.eye, self.emotion, *controls, settings)
        self.assertEqual(body.social_need, 0.5)
        self.clock.return_value += 60
        main._set_sleep_state(state, asleep=True, source="manual")
        rest.SLEEP_SPEED = 20
        self.clock.return_value += 120
        main._advance_rest(state, self.emotion, rest, 120, self.clock())
        main._set_sleep_state(state, asleep=False, source="manual")
        main._write_runtime_state(self.eye, self.emotion, state)
        restored = main.RuntimeState.load()
        self.assertEqual(restored.settings, settings)
        body = restored.body_state
        main.experiment.apply(*main.experiment.controls(body, self.emotion, self.memory, rest, Mock()), restored.settings)
        body.update_social_need(99999)
        self.assertEqual(body.social_need, 0.75)
        self.assertNotIn("Social need", body.to_prompt_context())
        body.update_social_need(99999 + 60)
        self.assertEqual(body.social_need, 0.875)

    def test_multiple_calls_count_once_and_only_when_answering_a_user(self):
        main = self.main
        for message, response, interrupted in (
            ("질문", "답", False), ("질문", "", False), ("", "혼잣말", False), ("질문", "답", True),
        ):
            with self.subTest(message=message, response=response, interrupted=interrupted):
                state, engine = main.RuntimeState(), main.ReasoningEngine()
                state.body_state.SOCIAL_NEED_HALF_LIFE = 20
                events = {}
                outputs = iter([
                    dict(thought="확인 중", response="", continue_thinking=True),
                    dict(response=response, continue_thinking=False),
                ])

                def reply(**kwargs):
                    self.clock.return_value += 10
                    return engine._parse_response(json.dumps(next(outputs)), allow_silence=True)

                with patch.object(engine, "process", side_effect=reply):
                    main._run_reasoning_cycle(
                        self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                        "", message, False, "", "" if message else "[Recall] 지난 기억",
                        should_interrupt=lambda: interrupted, report=events.__setitem__,
                    )
                finish = events["finish"]
                self.assertEqual(finish["calls"], 1 if interrupted else 2)
                if message and response and not interrupted:
                    self.assertAlmostEqual(finish["social_need_before"], 0.5)
                    self.assertAlmostEqual(finish["social_need_after"], 0.25)
                    self.assertAlmostEqual(main.RuntimeState.load().body_state.social_need, 0.25)
                else:
                    self.assertNotIn("social_need_after", finish)
                    self.assertAlmostEqual(state.body_state.social_need, 1 - 2 ** (-finish["seconds"] / 20))
