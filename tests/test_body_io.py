"""기질 설정과 발화 시각이 상태 파일·활동 기록에 반영되는지 확인합니다."""

from contextlib import chdir
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from reasoning import ReasoningResult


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

    def test_recent_conversation_reaches_the_model_once_before_and_after_a_tool(self):
        main = self.main
        cycle = (self.eye, self.emotion, self.memory, main.FactNotepad(), main.ReasoningEngine(), main.RuntimeState())
        outputs = [
            dict(thought="9182의 두 배에 452를 더하자", response="두 단계로 해 볼게"),
            dict(thought="먼저 두 배", tool=dict(name="calculate_math", args=dict(expression="9182*2"))),
            dict(thought="결과 확인", response="첫 계산이 끝났어"),
        ]
        replies = [BytesIO(json.dumps(dict(done=True, message=dict(content=json.dumps(a)))).encode()) for a in outputs]
        with patch("urllib.request.urlopen", side_effect=replies) as send:
            main._run_reasoning_cycle(*cycle, main.Stimulus("user", "어떻게 계산할 거야?", speaker="달"))
            main._run_reasoning_cycle(*cycle, main.Stimulus("user", "계속해 볼래?", speaker="달"))
        requests = [json.loads(call.kwargs["data"])["messages"] for call in send.call_args_list]
        prompts = ["\n".join(row["content"] for row in rows) for rows in requests]
        self.assertEqual([p.count("452를 더하자") for p in prompts], [0, 1, 1])
        self.assertEqual(prompts[-1].count("18364"), 1)

    def _followup_requests(self, turns, *, limit=6, conversation=None, interrupt_after=None):
        """여러 작업 뒤 새 질문에서 모델에 보낸 세 요청을 읽는다."""
        main = self.main
        engine = main.ReasoningEngine()
        engine.RECENT_STEP_LIMIT = limit
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine, main.RuntimeState()
        followup = [
            dict(thought="먼저 순서를 확인하자", continue_thinking=True),
            dict(thought="마지막 내용을 보자", continue_thinking=True),
            dict(thought="확인이 끝났다", response="확인했어"),
        ]
        outputs = [item for _, actions in turns for item in actions] + followup
        replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(a)))).encode()) for a in outputs]
        counts = []
        with (patch("urllib.request.urlopen", side_effect=replies) as send,
              patch.object(main, "time", wraps=time) as clock):
            # 서로 다른 작업도 같은 초에 끝나고 추론 번호는 매번 1부터 시작할 수 있다.
            clock.strftime.return_value = "2026-12-21 10:00:00"
            for stimulus, _ in turns:
                events = {}
                main._run_reasoning_cycle(
                    *args, stimulus, conversation=conversation, report=events.__setitem__,
                    interruption=lambda: "input" if interrupt_after in events else "",
                )
                if interrupt_after:
                    self.assertEqual(events["finish"]["interruption"], "input")
            send.reset_mock()
            main._run_reasoning_cycle(
                *args, main.Stimulus("user", "방금 무슨 말을 했어?"), conversation=conversation,
                report=lambda k, v: counts.append(v["recent_count"]) if k == "inference" else None,
            )
        requests = [json.loads(call.kwargs["data"])["messages"] for call in send.call_args_list]
        self.assertEqual(len(requests), 3)
        return counts, ["\n".join(row["content"] for row in rows) for rows in requests]

    def test_the_opening_cue_is_not_repeated_as_fresh_input_at_every_step(self):
        main = self.main
        for origin in ("user", "observation", "thought", "recall", "dream"):
            with self.subTest(origin=origin):
                main._save_recent_context([])
                state = main.RuntimeState(recall_cue="한 번만 떠오른 단서")
                engine = main.ReasoningEngine(body_state=state.body_state)
                engine.RECENT_STEP_LIMIT = 0
                outputs = [
                    dict(thought="확인할 것이 있다", continue_thinking=True),
                    dict(thought="여기서 마치자", response=""),
                ]
                replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(a)))).encode()) for a in outputs]
                with patch("urllib.request.urlopen", side_effect=replies) as send:
                    main._run_reasoning_cycle(
                        self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                        main.Stimulus(origin, "바다", screen="파도" if origin == "observation" else ""),
                    )
                prompts = [str(json.loads(call.kwargs["data"])["messages"]) for call in send.call_args_list]
                self.assertEqual([p.count("한 번만 떠오른 단서") for p in prompts], [1, 0])

    def test_a_scene_or_self_initiated_speech_shares_the_decision_with_its_exchange(self):
        main = self.main
        for scenes in (True, False):
            with self.subTest(scenes=scenes):
                main._save_recent_context([])
                turns = []
                for i in range(1, 7):
                    stimulus = main.Stimulus("thought")
                    if scenes or i % 2 == 0:
                        stimulus = main.Stimulus("user", f"질문{i}", screen=f"장면{i}" if scenes else "")
                    turns.append((stimulus, [dict(thought=f"판단{i}", response=f"답변{i}")]))
                counts, prompts = self._followup_requests(turns)
                self.assertEqual(counts, [6, 5, 4])
                for first, prompt in enumerate(prompts, 1):
                    for i in range(1, 7):
                        self.assertEqual(prompt.count(f"답변{i}"), int(i >= first))
                        if scenes:
                            self.assertEqual(prompt.count(f"장면{i}"), int(i >= first))
                        if scenes or i % 2 == 0:
                            self.assertEqual(prompt.count(f"질문{i}"), int(i >= first))

    def test_live_history_can_exceed_the_eight_exchanges_saved_for_restart(self):
        main = self.main
        turns = [
            (main.Stimulus("user", f"질문 {i}번"), [dict(thought="답하자", response=f"답변 {i}번")])
            for i in range(1, 13)
        ]
        counts, prompts = self._followup_requests(turns, limit=12)
        self.assertEqual(counts, [12, 11, 10])
        for i, prompt in enumerate(prompts, 1):
            self.assertIn(f"답변 {i}번", prompt)
            self.assertNotIn(f"답변 {i - 1}번", prompt)
        self.assertEqual(len(json.loads(main.RECENT_CONTEXT_PATH.read_text(encoding="utf-8"))), 8)
        counts, prompts = self._followup_requests([], limit=12)
        self.assertEqual(counts, [8, 8, 8])
        self.assertNotIn("답변 5번", prompts[0])
        self.assertIn("답변 6번", prompts[0])

    def test_a_quiet_decision_after_speaking_outlives_the_words_in_the_same_exchange(self):
        turns = [(self.main.Stimulus("user", "어디까지 했어?"), [
            dict(thought="지금 말하자", response="다 읽었어", continue_thinking=True),
            dict(thought="빠진 조건이 있다", response=""),
        ])]
        _, prompts = self._followup_requests(turns, limit=2)
        self.assertEqual([p.count("다 읽었어") for p in prompts], [1, 0, 0])
        self.assertEqual([p.count("빠진 조건이 있다") for p in prompts], [1, 1, 0])
        self.assertEqual(self.main._load_recent_context()[0]["thought"], "빠진 조건이 있다")

    def test_failed_followup_does_not_duplicate_the_last_thought_or_lose_the_query(self):
        turns = [(self.main.Stimulus("user", "전에 본 꽃이 뭐였지?"), [
            dict(thought="지난 산책을 떠올리자", recall_query="노란 꽃잎"),
            {},  # 다음 응답을 해석할 수 없어 여기서 멈춘다.
        ])]
        _, prompts = self._followup_requests(turns, limit=2)
        for text in ("지난 산책을 떠올리자", "노란 꽃잎"):
            self.assertEqual([p.count(text) for p in prompts], [1, 1, 0])

    def test_interrupted_lookup_or_refusal_stays_visible_once_with_or_without_speech(self):
        main = self.main
        for speak in (False, True):
            for action, trigger, marker in (
                (dict(recall_query="노란 꽃잎"), "recall", "노란 꽃잎"),
                (dict(tool=dict(name="unknown_flower", args={})), "tool", "unknown tool unknown_flower"),
            ):
                with self.subTest(speak=speak, trigger=trigger):
                    main._save_recent_context([])
                    outputs = [dict(thought="꽃 이름을 찾자", **action)]
                    if speak:
                        outputs.insert(0, dict(thought="색이 궁금하다", response="무슨 색이야?", continue_thinking=True))
                    turns = [(main.Stimulus("user", "무슨 꽃일까?"), outputs)]
                    _, prompts = self._followup_requests(turns, limit=2, interrupt_after=trigger)
                    for text in ("꽃 이름을 찾자", marker):
                        self.assertEqual([p.count(text) for p in prompts], [1, 1, 0])

    def test_a_separate_calculation_costs_one_slot_beside_each_reply(self):
        turns = []
        for i in range(1, 7):
            calculation = dict(name="calculate_math", args=dict(expression=f"7400+{i}"))
            turns.append((self.main.Stimulus("user", f"질문{i}"), [
                dict(thought="합을 구하자", tool=calculation), dict(thought="값을 알리자", response=f"답변{i}"),
            ]))
        counts, prompts = self._followup_requests(turns)
        self.assertEqual(counts, [3, 3, 2])
        for prompt, first_reply, first_sum in zip(prompts, (4, 4, 5), (4, 5, 5), strict=True):
            for i in range(1, 7):
                self.assertEqual(prompt.count(f"답변{i}"), int(i >= first_reply))
                self.assertEqual(prompt.count(f"7400+{i}"), int(i >= first_sum))
                self.assertEqual(prompt.count(str(7400 + i)), int(i >= first_sum))

    def test_switching_recipients_keeps_only_the_visible_part_of_a_grouped_reply(self):
        ui = Mock()
        ui.chat_options.return_value = dict(peers=["달", "별"], reply_to="달")
        ui.deliver.return_value = True
        turns = [(self.main.Stimulus("user", "어디에 있어?", speaker="달"), [
            dict(thought="달에게", to="달", response="나는 항구야", continue_thinking=True),
            dict(thought="별에게", to="별", response="배가 보여", continue_thinking=True),
            dict(thought="더 살펴보자", to="별", response="갈매기도 있어"),
        ])]
        _, prompts = self._followup_requests(turns, limit=2, conversation=ui)
        stored = self.main._load_recent_context()
        self.assertIn("나는 항구야", stored[0]["baby"])
        self.assertIn("배가 보여", stored[1]["baby"])
        self.assertIn("갈매기도 있어", stored[1]["baby"])
        self.assertEqual([p.count("나는 항구야") for p in prompts], [0, 0, 0])
        self.assertEqual([p.count("배가 보여") for p in prompts], [1, 0, 0])
        self.assertEqual([p.count("갈매기도 있어") for p in prompts], [1, 1, 0])

    def test_a_peer_starts_and_baby_switches_audience_before_a_late_reply(self):
        from peer_chat import ChatRoom
        from web.session import Session

        main = self.main
        self.enterContext(patch.object(Path, "home", return_value=Path.cwd()))
        moon, star = (ChatRoom.join("항구", name) for name in ("달", "별"))
        self.addCleanup(moon.close)
        self.addCleanup(star.close)
        ui = Session()
        ui.action(dict(action="start", id="1", observe=False, room="항구", name="해", send_limit=3))
        self.addCleanup(ui.room.close)
        self.addCleanup(ui.close)
        ui.report("state", dict(body_state={}, eyes_enabled=False))
        engine = main.ReasoningEngine()
        prediction = dict(JOY=0.6, SAD=0.2, ANG=0.1)
        deliveries = []

        def hear(*answers):
            self.assertTrue(ui.wait(3))
            stimulus = main._collect_input(self.eye, self.memory, state, ui, ui.get_and_clear())
            results = [engine._parse_response(json.dumps(dict(**a, expect=prediction))) for a in answers]
            with patch.object(engine, "process", side_effect=results) as think:
                main._run_reasoning_cycle(self.eye, self.emotion, self.memory, main.FactNotepad(), engine,
                                          state, stimulus, conversation=ui,
                                          report=lambda k, v: deliveries.append(v) if k == "delivery" else None)
            return [call.kwargs for call in think.call_args_list]

        state = main.RuntimeState()
        moon.send("해", "놀자")
        first = hear(dict(thought="달에게", response="배 볼래?", continue_thinking=True),
                     dict(thought="별에게", to="별", response="항구야?", continue_thinking=True),
                     dict(thought="배를 세자", to="달", response="초안",
                          tool=dict(name="calculate_math", args=dict(expression="1+1"))),
                     dict(thought="다시 확인", to="달", response="", continue_thinking=True),
                     dict(thought="별에게 계속", to=None, response="배가 두 척이야."))
        self.assertEqual([step["chat"]["reply_to"] for step in first], ["달", "달", "별", "별", "별"])
        self.assertEqual([(d["to"], d["explicit"]) for d in deliveries],
                         [("달", False), ("별", True), ("별", False)])
        self.assertEqual(moon.receive(), ("해", "배 볼래?"))
        self.assertEqual(star.receive(), ("해", "항구야?"))
        self.assertEqual(star.receive(), ("해", "배가 두 척이야."))
        state = main.RuntimeState.load()
        self.assertEqual(state.previous_expected_emotions, prediction)
        self.assertEqual([t["thought"] for t in main._load_recent_context()], ["", "별에게 계속"])
        moon.send("해", "응")
        later = hear(dict(thought="한도 확인", response="늦었네", continue_thinking=True),
                     dict(thought="앱에서만", response="여기야."))
        self.assertEqual([step["chat"]["reply_to"] for step in later], ["달", ""])
        for words in ("배 볼래?", "항구야?", "배가 두 척이야."):
            self.assertEqual(later[0]["recent_context"].count(words), 1)
        self.assertIsNone(moon.receive())
        self.assertIsNone(star.receive())
        recent = main._load_recent_context()
        self.assertIn("달 (이 앱에서만)", recent[-2]["baby"])
        self.assertIn("이 앱 · 여기야.", recent[-1]["baby"])
        # 똑같은 이름을 사람이 적어 주더라도 답을 자동으로 전달하지 않는다.
        ui.action(dict(action="send", id="2", speaker="달", text="응"))
        self.assertFalse(hear(dict(thought="들었어", response=""))[0]["chat"]["reply_to"])

    def test_delivery_status_and_name_survive_long_messages_and_restart(self):
        main = self.main
        engine, state, ui = main.ReasoningEngine(), main.RuntimeState(), Mock()
        ui.chat_options.return_value = dict(peers=["달1", "달１"], reply_to="달１")
        ui.deliver.side_effect = [True, False]
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine
        messages = ["먼저 전한 말" + "가" * 1800, "나" * 1800 + "내일 9시에 만나자."]
        answers = [engine._parse_response(json.dumps(dict(thought="안녕", response=text, continue_thinking=i == 0)))
                   for i, text in enumerate(messages)]
        self.emotion.evaluate.return_value = ("", 0.6, 0.0)
        with patch.object(engine, "process", side_effect=answers):
            main._run_reasoning_cycle(*args, state, main.Stimulus("user", "신호 " * 100, speaker="달  １"),
                                      conversation=ui)
        self.assertEqual([call.args[0] for call in ui.deliver.call_args_list], ["달１", "달１"])
        turns = main._load_recent_context()
        self.assertEqual(len(turns), 2)
        for text in (main._format_recent_context(turns), self.memory.store_memory.call_args.args[0]):
            self.assertIn("달１ (수신함에 보냄)", text)
            self.assertIn("달１ (이 앱에서만)", text)
            self.assertIn("내일 9시에 만나자.", text.split("달１ (이 앱에서만)")[1])
        with patch.object(engine, "process", return_value=answers[-1]) as decide:
            main._run_reasoning_cycle(*args, main.RuntimeState.load(), main.Stimulus("user", "다음 질문"),
                                      recent_selection=main.RecentSelection(turns, (1,)))
        self.assertNotIn("신호", str(decide.call_args.kwargs["previous_experience"]))

    def test_local_or_failed_speech_cannot_redirect_followups_to_the_original_sender(self):
        main, engine = self.main, self.main.ReasoningEngine()
        for target, mode in (("here", ""), ("미등록", ""), (["달"], ""), ("달", "failed"),
                             ("달", "unconfirmed"), ("달", "paused")):
            with self.subTest(target=target, mode=mode):
                ui = Mock()
                chat = dict(peers=["별", "달"], reply_to="별")
                ui.chat_options.side_effect = [dict(chat, paused=mode == "paused"), chat]
                ui.deliver.side_effect = main.DeliveryUnknown() if mode == "unconfirmed" else OSError("수신함 오류")
                deliveries = []
                replies = [
                    engine._parse_response(json.dumps(dict(thought="전환", response="이쪽", to=target, continue_thinking=True))),
                    engine._parse_response('{"thought":"계속","response":"다음 말"}'),
                ]
                with patch.object(engine, "process", side_effect=replies) as think:
                    main._run_reasoning_cycle(
                        self.eye, self.emotion, self.memory, main.FactNotepad(), engine, main.RuntimeState(),
                        main.Stimulus("user", "어디?", speaker="별"), conversation=ui,
                        report=lambda k, v: deliveries.append(v) if k == "delivery" else None,
                    )
                self.assertEqual(think.call_args.kwargs["chat"]["reply_to"], "")
                self.assertEqual([(d["to"], d["explicit"]) for d in deliveries],
                                 [(target if isinstance(target, str) else "", True), ("", False)])
                self.assertIs(deliveries[0]["queued"], None if mode == "unconfirmed" else False)
                if mode == "failed":
                    self.assertIn("수신함 오류", think.call_args.kwargs["recent_steps"][0]["spoken"])
                if mode in ("failed", "unconfirmed"):
                    ui.deliver.assert_called_once_with("달", "이쪽")
                else:
                    ui.deliver.assert_not_called()

    def test_unclear_address_never_falls_back_to_the_incoming_speaker(self):
        main, ui = self.main, Mock()
        engine = main.ReasoningEngine()
        ui.chat_options.return_value = dict(peers=["달", "별"], reply_to="달")
        for raw in ('{"thought":"여기에만","response":"안녕","To":"here"}',
                    '{"thought":"별이에게","response":"안녕","reply_to":"별"}',
                    '{"thought":"별이에게","response":"안녕","receiver":"별"}',
                    '{"thought":"별이에게","response":"안녕","tool":{"name":"none","args":{"to":"별"}}}',
                    '{"thought":"별이에게","response":"안녕","tool":"null|별"}',
                    '{"thought":"두 이름","response":"안녕","to":"달","수신자":"별"}',
                    '{"thought":"두 이름","response":"안녕","to":"달","recipient":"별"}',
                    '<THOUGHT>별이에게</THOUGHT><RESPONSE>안녕</RESPONSE><TO>별</TO>'):
            with self.subTest(raw=raw), patch.object(engine, "process", return_value=engine._parse_response(raw)):
                events = {}
                main._run_reasoning_cycle(self.eye, self.emotion, self.memory, main.FactNotepad(), engine,
                                          main.RuntimeState(), main.Stimulus("user", "누구?", speaker="달"),
                                          conversation=ui, report=events.__setitem__)
                self.assertIsNone(events["delivery"]["explicit"])
                self.assertIn("수신자 확인 불가", events["baby"])
                self.assertIn("안녕", events["baby"])
                ui.deliver.assert_not_called()

    def interrupted_calculation(self):
        main, engine, state = self.main, self.main.ReasoningEngine(), self.main.RuntimeState()
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine
        proposal = engine._parse_response(json.dumps(dict(
            thought="과일값을 계산하자", tool=dict(name="calculate_math", args=dict(expression="8571*15")),
        )))
        events = {}
        with patch.object(engine, "process", return_value=proposal):
            main._run_reasoning_cycle(*args, state, main.Stimulus("user", "사과 15상자", speaker="별"),
                                      interruption=lambda: "input" if "tool" in events else "", report=events.__setitem__)
        return args, state

    def test_changed_access_updates_only_the_manual_still_in_context(self):
        main, engine, state = self.main, self.main.ReasoningEngine(), self.main.RuntimeState()
        eye = main.VisualObserver(enabled=True)
        args = eye, self.emotion, self.memory, main.FactNotepad(), engine
        manual = engine._parse_response('{"thought":"무엇이 보일까","tool":{"name":"drawer","args":{"id":"observe"}}}')
        quiet = engine._parse_response('{"thought":"잠깐 쉬자","response":""}')
        with patch.object(engine, "process", side_effect=[manual, quiet, quiet]) as think:
            main._run_reasoning_cycle(*args, state, main.Stimulus("user", "안녕"))
            eye.disable()
            main._run_reasoning_cycle(*args, state, main.Stimulus("user", "지금도 돼?"))
        first, same, changed = [call.kwargs for call in think.call_args_list]
        self.assertIn("Monitor access: on", str(same["recent_steps"]))
        self.assertEqual((first["tool_conditions"], same["tool_conditions"]), ("", ""))
        self.assertIn("Monitor access: off", changed["tool_conditions"])
        self.assertNotIn("HTTPS", changed["tool_conditions"])

    def test_default_watch_does_not_grant_monitor_access(self):
        main = self.main
        room, eye = main.Playroom(), main.VisualObserver(enabled=False)
        manual = room.execute("drawer", {"id": "pace"}, eye)
        self.assertIn("Monitor access: off", manual)
        self.assertNotIn("vision model", manual)
        args = {"watch": "auto"}
        result = room.execute("pace", args, eye)
        self.assertIn("Monitor access: off", result)
        self.assertFalse(eye.enabled)
        step = dict(tool_result=dict(name="pace", status="success", args=args, result=result))
        self.assertFalse(room.changed_conditions(eye, [step]))
        eye.enable()
        self.assertEqual(room.changed_conditions(eye, [step]), "Monitor access: on.")

    def test_hidden_messages_stay_hidden_after_a_timeout_with_an_unread_result(self):
        args, state = self.interrupted_calculation()
        main, engine = self.main, args[-1]
        timeout = ReasoningResult("", None, "", "", status="timeout")
        with patch.object(engine, "process", return_value=timeout):
            main._run_reasoning_cycle(*args, state, main.Stimulus("user", "폭풍", speaker="해"))
        selection = main.RecentSelection(main._load_recent_context(), (1, 2))
        with patch.object(engine, "process", return_value=engine._parse_response(
            '{"thought":"다른 얘기","response":"응"}',
        )) as ask:
            main._run_reasoning_cycle(*args, main.RuntimeState.load(), main.Stimulus("user", "놀자", speaker="달"),
                                      recent_selection=selection)
        inputs = ask.call_args.kwargs
        self.assertNotIn("사과", str(inputs))
        self.assertNotIn("과일값", str(inputs))
        self.assertNotIn("폭풍", str(inputs))
        self.assertEqual(inputs["previous_experience"]["tool_result"]["result"], "128565")

    def test_omitted_thought_stays_hidden_after_its_question_leaves_the_saved_window(self):
        main, ui = self.main, Mock()
        ui.chat_options.return_value = dict(peers=["달", "별"], reply_to="달")
        ui.deliver.return_value = True
        engine = main.ReasoningEngine()
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine
        outputs = [
            dict(thought="상대를 바꾸자", to="달" if i % 2 else "별", response=f"알림{i}", continue_thinking=True)
            for i in range(main.RECENT_CONTEXT_MAX_TURNS + 1)
        ]
        outputs.append(dict(thought="가려 둔 단서", tool=dict(name="calculate_math", args=dict(expression="12*15"))))
        events = {}
        with patch.object(engine, "process", side_effect=[engine._parse_response(json.dumps(a)) for a in outputs]):
            main._run_reasoning_cycle(
                *args, main.RuntimeState(), main.Stimulus("user", "계산해 줘", speaker="달"), conversation=ui,
                report=events.__setitem__, interruption=lambda: "input" if "tool" in events else "",
            )
        turns = main._load_recent_context()
        self.assertFalse(any(t["dad"] for t in turns))
        self.assertEqual(turns[-1]["thought"], "가려 둔 단서")
        answer = engine._parse_response('{"thought":"확인","response":"응"}')
        with patch.object(engine, "process", return_value=answer) as ask:
            main._run_reasoning_cycle(*args, main.RuntimeState.load(), main.Stimulus("user", "안녕"),
                                      recent_selection=main.RecentSelection(turns, (len(turns),)))
        inputs = ask.call_args.kwargs
        self.assertNotIn("가려 둔 단서", str(inputs))
        self.assertEqual(inputs["previous_experience"]["tool_result"]["result"], "180")

    def test_two_idle_messages_in_one_exchange_shift_the_startup_omission_only_once(self):
        main, engine = self.main, self.main.ReasoningEngine()
        main._save_recent_context([dict(dad=f"표식{i}") for i in range(1, 9)])
        selection = main.RecentSelection(main._load_recent_context(), (8,))
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine, main.RuntimeState()
        outputs = [
            dict(thought="인사를 건네자", response="안녕", continue_thinking=True),
            dict(thought="놀이를 제안하자", response="같이 놀래?"),
            dict(thought="대답하자", response="응"),
        ]
        events = {}
        with patch.object(engine, "process", side_effect=[engine._parse_response(json.dumps(a)) for a in outputs]) as ask:
            main._run_reasoning_cycle(*args, main.Stimulus("thought"), recent_selection=selection)
            main._run_reasoning_cycle(*args, main.Stimulus("user", "첫 질문"), recent_selection=selection,
                                      report=events.__setitem__)
        sent = ask.call_args.kwargs["recent_context"]
        self.assertIn("표식7", sent)
        self.assertNotIn("표식8", sent)
        self.assertEqual(events["inference"]["omitted_recent"], [8])

    def test_interrupted_result_remains_in_activity_when_the_first_speaker_returns(self):
        args, state = self.interrupted_calculation()
        main, engine = self.main, args[-1]
        answer = engine._parse_response('{"thought":"다른 얘기","response":"응"}')
        with patch.object(engine, "process", return_value=answer) as ask:
            for speaker, message in (("달", "놀자"), ("별", "아까 얼마였어?")):
                main._run_reasoning_cycle(*args, state, main.Stimulus("user", message, speaker=speaker))
                inputs = ask.call_args.kwargs
                context = str(inputs["previous_experience"]) + str(inputs["activity_context"])
                self.assertEqual(context.count("128565"), 1)

    def test_misplaced_inputs_do_not_run_defaults_and_the_next_call_can_correct_them(self):
        main, engine, state = self.main, self.main.ReasoningEngine(), self.main.RuntimeState()
        Path("diary").mkdir()
        path = Path("diary/2020-02-02_daily_diary.md")
        path.write_text("별이와의 약속", encoding="utf-8")
        date = {"date": "2020-02-02"}
        actions = [
            dict(name="browser", action="close"), dict(name="read_diary_file", arguments=date),
            dict(name="read_diary_file", args={"date": ["2020-02-02"]}),
            dict(name="write_diary_file", args=dict(date, title="약속", content="변경")),
            dict(name="write_fact", args=dict(key="달", Key="별", value="변경")),
            dict(name="read_diary_file", args=date),
        ]
        replies = [engine._parse_response(json.dumps(dict(thought="살펴보자", tool=tool))) for tool in actions]
        replies.insert(1, engine._parse_response('{"thought":"닫기","tool":"browser","args":{"action":"close"}}'))
        replies.insert(2, engine._parse_response('{"thought":"찾기","tool":{"name":"read_diary_file"},"date":"2020-01-01"}'))
        replies.append(engine._parse_response('{"thought":"확인했어","response":"응"}'))
        tools = []
        with (patch.object(engine, "process", side_effect=replies) as ask,
              patch.object(state.playroom.browser, "run") as browser):
            main._run_reasoning_cycle(self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                                      main.Stimulus("user", "언제였지?"),
                                      report=lambda k, v: tools.append(v) if k == "tool" else None)
        browser.assert_not_called()
        self.assertEqual([t["status"] for t in tools], ["blocked"] * 7 + ["success"])
        self.assertIn("inside the args", ask.call_args_list[1].kwargs["recent_steps"][0]["tool_result"]["result"])
        self.assertIn("별이와의 약속", ask.call_args.kwargs["past_memories"][0])
        self.assertFalse(main.FactNotepad().facts)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_a_new_speaker_can_interrupt_before_or_during_the_first_decision_on_a_scene(self):
        main = self.main
        engine = main.ReasoningEngine()
        scene = "browser [OCR] 빨간 오리 7589"
        for during_call in (False, True):
            with self.subTest(during_call=during_call):
                self.emotion.reset_mock()
                state = main.RuntimeState()
                args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state
                draft = engine._parse_response('{"thought":"궁금하다","to":"달","response":"여기야!"}')
                with patch.object(engine, "process", return_value=draft) as think:
                    signal = think if during_call else self.emotion.evaluate
                    main._run_reasoning_cycle(
                        *args, main.Stimulus("observation", screen=scene),
                        interruption=lambda: "input" if signal.called else "",
                    )
                    self.assertEqual(think.call_count, int(during_call))
                self.assertFalse(any("여기야!" in t["baby"] for t in main._load_recent_context()))
                quiet = engine._parse_response('{"thought":"확인","response":""}', allow_silence=True)
                self.assertEqual(quiet.status, "ok")
                with patch.object(engine, "process", return_value=quiet) as hear:
                    main._run_reasoning_cycle(*args, main.Stimulus("user", "뭐 봤어?", speaker="별"))
                    activity = hear.call_args.kwargs["activity_context"]
                    self.assertEqual([row.get("observed") for row in activity], [scene])
                    self.assertEqual(activity[0].get("unsent_draft"), "→ 달 · 여기야!" if during_call else None)
                    # 다시 같은 장면을 읽었다면 과거 요약까지 중복해서 보내지 않는다.
                    main._run_reasoning_cycle(*args, main.Stimulus("user", "지금도?", screen=scene))
                    self.assertNotIn(scene, str(hear.call_args.kwargs["activity_context"]))
                self.assertFalse(main.RuntimeState.load().recent_activity)

    def test_timed_view_reaches_the_next_call_or_the_interrupting_message_once(self):
        main = self.main
        engine = main.ReasoningEngine()
        for interrupt in (False, True):
            with self.subTest(interrupt=interrupt):
                state, eye = main.RuntimeState(), Mock(enabled=True)
                scene = "[OCR] " + "가" * 185 + "매출 (천원) 42" + "나" * 180
                eye.observe.side_effect = ["항구", scene]
                room = state.playroom
                room.observe(eye, "screen", method="ocr", repeat_seconds=30)
                replies = iter([
                    '{"thought":"파도","response":"","continue_thinking":true}',
                    '{"thought":"확인","response":"응"}',
                ])

                def respond(**kwargs):
                    if not kwargs["recent_steps"]:
                        room.next_check = 0
                    return engine._parse_response(next(replies))

                with patch.object(engine, "process", side_effect=respond) as think:
                    main._run_reasoning_cycle(
                        eye, self.emotion, self.memory, main.FactNotepad(), engine, state, main.Stimulus("thought"),
                        interruption=lambda: "input" if interrupt and eye.observe.call_count == 2 else "",
                    )
                if interrupt:
                    self.assertEqual(think.call_count, 1)
                    heard = main._collect_input(eye, self.memory, state, main.InputQueue(), "뭐 보여?")
                    self.assertEqual(heard.screen, "screen " + scene)
                else:
                    self.assertEqual(think.call_count, 2)
                    history = engine._step_history(think.call_args.kwargs["recent_steps"])
                    self.assertNotIn(scene, history)
                    self.assertEqual(think.call_args.kwargs["observation"], "screen " + scene)
                    saved = main.RuntimeState.load()
                    self.assertEqual(saved.last_visual_summary, "screen " + scene)
                    self.assertTrue(saved.last_visual_time)
                self.assertEqual(eye.observe.call_count, 2)

    def test_same_selected_view_can_accompany_a_thought_without_triggering_a_lookup(self):
        main, state, eye = self.main, self.main.RuntimeState(), Mock(enabled=True)
        eye.observe.return_value = "기온 12도"
        self.memory.sample_recall_seed.return_value = ("", [])
        engine = main.ReasoningEngine()
        watch = engine._parse_response(json.dumps(dict(
            thought="확인", tool=dict(name="observe", args=dict(target="screen", repeat_seconds="auto")),
        )))
        answer = engine._parse_response('{"thought":"봤어","response":"응"}')
        cycle = eye, self.emotion, self.memory, main.FactNotepad(), engine, state
        with patch.object(engine, "process", side_effect=[watch, answer]):
            main._run_reasoning_cycle(*cycle, main.Stimulus("user", "날씨는?"))
        self.memory.reset_mock()
        self.emotion.reset_mock()
        args = eye, self.memory, state, main.InputQueue(), ""
        self.assertIsNone(main._collect_input(*args, watch_only=True))
        stimulus = main._collect_input(*args)
        self.assertEqual((stimulus.origin, stimulus.screen), ("thought", "screen 기온 12도"))
        with patch.object(engine, "process", return_value=answer) as ask:
            main._run_reasoning_cycle(*cycle, stimulus)
            self.assertEqual(state.last_visual_summary, stimulus.screen)
            self.assertTrue(state.last_visual_time)
            self.assertNotIn("기온 12도", str(ask.call_args.kwargs["activity_context"]))
            self.memory.retrieve_memory.assert_not_called()
            self.assertFalse(any(c.kwargs["allow_learning"] for c in self.emotion.evaluate.call_args_list))
            # 사이에 다른 값이 있었다면 처음 값도 남아야 한다.
            for temp in (15, 12):
                eye.observe.return_value = f"기온 {temp}도"
                main._run_reasoning_cycle(*cycle, main._collect_input(*args))
            earlier = str(ask.call_args.kwargs["activity_context"])
            self.assertLess(earlier.index("기온 12도"), earlier.index("기온 15도"))

    def test_identical_observation_joins_interruption_then_failure_is_reported_once(self):
        main, engine, state = self.main, self.main.ReasoningEngine(), self.main.RuntimeState()
        ui, eye, room = main.InputQueue(), Mock(enabled=True), state.playroom
        eye.observe.side_effect = ["42", "42", OSError("capture failed")]
        room.observe(eye, "screen", repeat_seconds=30, region=[0, 0, .5, 1])
        ui.should_interrupt_idle = Mock(side_effect=[False, True])
        room.next_check = 0
        self.assertIsNone(main._collect_input(eye, self.memory, state, ui, "", watch_only=True))
        self.assertEqual(main._collect_input(eye, self.memory, state, ui, "지금은?").screen, "screen 42")
        self.assertEqual(eye.observe.call_count, 2)
        room.next_check = 0
        failed = main._collect_input(eye, self.memory, state, ui, "또 바뀌었어?")
        self.assertFalse(failed.screen)
        result = engine._parse_response('{"thought":"확인","response":"응"}')
        args = eye, self.emotion, self.memory, main.FactNotepad(), engine, state
        with patch.object(engine, "process", side_effect=[replace(result, status="timeout"), result, result]) as ask:
            for stimulus in (failed, main.Stimulus("user", "지금은?"), main.Stimulus("thought")):
                main._run_reasoning_cycle(*args, stimulus)
        conditions = [call.kwargs["tool_conditions"] for call in ask.call_args_list]
        self.assertEqual(["capture failed" in text for text in conditions], [True, True, False])
        self.assertEqual(eye.observe.call_count, 3)

    def test_message_waiting_past_the_next_check_receives_the_new_scene(self):
        main, state, eye = self.main, self.main.RuntimeState(), Mock(enabled=True)
        room = state.playroom
        eye.observe.side_effect = ["배 한 척", "배 세 척"]
        room.observe(eye, "screen", method="ocr", repeat_seconds=30)
        room.interrupted_view = "screen 배 두 척"
        room.next_check = 0
        heard = main._collect_input(eye, self.memory, state, main.InputQueue(), "지금은?")
        self.assertEqual(heard.screen, "screen 배 세 척")
        self.assertFalse(room.interrupted_view)

    def test_observation_survives_first_call_timeout_without_recapture(self):
        main, engine, state = self.main, self.main.ReasoningEngine(), self.main.RuntimeState()
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state
        scene = "browser [OCR] 매출 (천원) 42"
        result = engine._parse_response('{"thought":"확인","response":"응"}')
        with patch.object(engine, "process", side_effect=[replace(result, status="timeout"), result]) as think:
            main._run_reasoning_cycle(*args, main.Stimulus("observation", screen=scene))
            main._run_reasoning_cycle(*args, main.Stimulus("user", "무엇이 바뀌었어?"))
        self.assertEqual(think.call_args.kwargs["activity_context"][0]["observed"], scene)
        self.assertEqual(think.call_count, 2)

    def test_new_sample_can_repeat_a_view_that_has_left_recent_context(self):
        main, state = self.main, self.main.RuntimeState()
        engine, eye = main.ReasoningEngine(body_state=state.body_state), Mock(enabled=True)
        engine.RECENT_STEP_LIMIT = 1
        eye.observe.side_effect = ["항구", "배 한 척", "배 한 척", "배 한 척"]
        state.playroom.observe(eye, "screen", repeat_seconds=30)
        again = engine._parse_response('{"thought":"확인하자","continue_thinking":true}')
        done = engine._parse_response('{"thought":"확인","response":"봤어"}')
        with (patch.object(state.playroom, "due", return_value=True),
              patch.object(engine, "process", side_effect=[again, again, again, done]) as ask):
            main._run_reasoning_cycle(eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                                      main.Stimulus("user", "배가 왔어?", screen="screen 항구"))
        requests = [c.kwargs for c in ask.call_args_list]
        self.assertEqual([c["observation"] for c in requests], ["", "screen 배 한 척", "", "screen 배 한 척"])
        self.assertEqual([str(c["recent_steps"]).count("배 한 척") for c in requests], [0, 0, 1, 0])

    def test_latest_observation_survives_a_failed_followup_and_retry_in_its_own_slot(self):
        main, state = self.main, self.main.RuntimeState()
        engine, eye = main.ReasoningEngine(body_state=state.body_state), Mock(enabled=True)
        eye.observe.side_effect = ["항구", "배 한 척", "배 두 척"]
        state.playroom.observe(eye, "screen", repeat_seconds=30)
        args = eye, self.emotion, self.memory, main.FactNotepad(), engine, state
        result = engine._parse_response('{"thought":"확인","response":"봤어"}')
        error = replace(result, status="token_repeat", retryable=True)
        outputs = [engine._parse_response('{"thought":"몇 척일까","continue_thinking":true}'), error, error, result]
        with (patch.object(state.playroom, "due", side_effect=[True, True, False]),
              patch.object(engine, "process", side_effect=outputs) as ask):
            main._run_reasoning_cycle(*args, main.Stimulus("user", "배가 왔어?", screen="screen 항구"))
            heard = main._collect_input(eye, self.memory, state, main.InputQueue(), "다시")
            main._run_reasoning_cycle(*args, heard)
        history = ask.call_args.kwargs["activity_context"]
        self.assertEqual([(row["index"], row.get("observed")) for row in history],
                         [(1, "screen 항구"), (3, "screen 배 두 척")])
        self.assertNotIn("ended_by", history[0])
        self.assertEqual(history[-1]["ended_by"], "token_repeat")
        self.assertEqual(eye.observe.call_count, 3)

    def test_unavailable_sleep_tool_does_not_disable_other_permitted_decisions(self):
        main = self.main
        for source in ("manual", "auto"):
            for origin in ("dream", "user"):
                with self.subTest(source=source, origin=origin):
                    state = main.RuntimeState()
                    state.body_state.mark_sleeping(source)
                    engine = main.ReasoningEngine(body_state=state.body_state)
                    outputs = [
                        dict(thought="날짜를 찾아보자", tool=dict(name="list_diary_files", args={})),
                        dict(thought="다른 단서를 찾자", recall_query="기억 속 날짜"),
                        dict(thought="날짜를 더하자", tool=dict(name="calculate_math", args={"expression": "6+4"})),
                        dict(thought="여기까지", response=""),
                    ]
                    replies = [BytesIO(json.dumps(dict(message=dict(content=json.dumps(a)))).encode()) for a in outputs]
                    events = []
                    with patch("urllib.request.urlopen", side_effect=replies) as send:
                        main._run_reasoning_cycle(
                            self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                            main.Stimulus(origin, "날짜"), report=lambda k, v: events.append((k, v)),
                        )
                    self.assertEqual(send.call_count, 4)
                    self.assertEqual(dict(events)["recall"]["status"], "empty")
                    denied, calc = [v for k, v in events if k == "tool"]
                    self.assertEqual(denied["status"], "blocked")
                    self.assertEqual(calc["status"], "blocked" if source == "manual" else "success")
                    if source == "auto":
                        self.assertEqual(calc["result"], "10")
                    self.assertFalse(any(v.get("finish_only_reason") for k, v in events if k == "inference"))
                    self.assertTrue(state.body_state.asleep)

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

    @unittest.skipUnless(find_spec("pydantic_monty"), "Monty 실행 환경 필요")
    def test_only_successful_inline_code_can_be_saved_by_step_in_the_same_activity(self):
        main, engine, state = self.main, self.main.ReasoningEngine(), self.main.RuntimeState()
        code = "# 제목 줄 제외\nprint(len(data.splitlines()) - 1)"
        state.playroom.FILE_BYTES = len(code.encode("utf-8"))

        def run(*actions):
            results = []
            for name, args in actions:
                raw = json.dumps(dict(thought="시험", tool=dict(name=name, args=args)))
                results.append(engine._parse_response(raw))
            results.append(engine._parse_response('{"thought":"확인","response":"끝"}'))
            events = []
            with patch.object(engine, "process", side_effect=results):
                main._run_reasoning_cycle(self.eye, self.emotion, self.memory, main.FactNotepad(), engine,
                                          state, main.Stimulus("thought"),
                                          report=lambda k, v: events.append(v) if k == "tool" else None)
            return events

        save = {"id": "rows", "from_step": 2}
        events = run(("python", {"code": "1/0"}), ("python", {"code": code, "data": "제목\n바다"}),
                     ("edit_tool", dict(save, from_step=1)), ("edit_tool", dict(save, code="print(7)")),
                     ("edit_tool", save), ("edit_tool", dict(save, id="copy")),
                     ("python", {"id": "rows", "data": "책\n항구\n하늘"}))
        self.assertEqual([e["status"] for e in events],
                         ["error", "success", "blocked", "blocked", "success", "blocked", "success"])
        self.assertEqual(main.custom_tools.load_custom(), {"rows": code})
        self.assertEqual(events[4]["args"], save)
        self.assertEqual(events[4]["usage"]["amount"], len(code.encode("utf-8")))
        self.assertTrue(events[-1]["result"].endswith("stdout:\n2"))
        state.playroom.FILE_BYTES = 0
        self.assertEqual(run(("edit_tool", dict(save, id="later")))[0]["status"], "blocked")
        self.assertEqual(main.custom_tools.load_custom(), {"rows": code})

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

    def test_local_recovery_is_not_a_reply_to_the_connected_speaker(self):
        main, engine = self.main, self.main.ReasoningEngine()
        ui = Mock()
        ui.chat_options.return_value = dict(peers=["달"], reply_to="달")
        recovered = engine._parse_response('{"thought":"봤어","response":"안녕","to":"달","tool":null')
        self.assertTrue(recovered.display_only)
        with patch.object(engine, "process", return_value=recovered):
            main._run_reasoning_cycle(self.eye, self.emotion, self.memory, main.FactNotepad(), engine,
                                      main.RuntimeState(), main.Stimulus("user", "뭐 해?", speaker="달"),
                                      conversation=ui)
        ui.deliver.assert_not_called()
        self.assertIn("이 앱 (응답 복구) · 안녕", main._load_recent_context()[-1]["baby"])

    def test_evicted_request_does_not_reappear_as_the_previous_goal(self):
        main, engine = self.main, self.main.ReasoningEngine()
        state = main.RuntimeState()
        args = self.eye, self.emotion, self.memory, main.FactNotepad(), engine
        initial = engine._parse_response('{"thought":"노란색 표지","response":"어디?"}')
        with patch.object(engine, "process", return_value=initial):
            main._run_reasoning_cycle(*args, state, main.Stimulus("user", "일기 쓰라고 했지?", speaker="별"))
        for n in range(main.RECENT_CONTEXT_MAX_TURNS):
            main._append_recent_context(dad_message="", baby_response=f"물결 {n}", inner_monologue="")
        with patch.object(engine, "process", return_value=initial) as process:
            main._run_reasoning_cycle(*args, main.RuntimeState.load(), main.Stimulus("user", "뭐 해?", speaker="달"))
        inputs = process.call_args.kwargs
        self.assertIn("물결", inputs["recent_context"])
        self.assertNotIn("일기 쓰라고 했지?", str(inputs["previous_experience"]))
        self.assertNotIn("노란색 표지", str(inputs["previous_experience"]) + inputs["previous_thought"])

    def test_new_input_preserves_what_was_said_before_the_interruption(self):
        main = self.main
        state, engine = main.RuntimeState(), main.ReasoningEngine()
        events = {}
        answer = dict(thought="두 가지다", response="첫째는 비예요.", continue_thinking=True)
        with patch.object(engine, "process", return_value=engine._parse_response(json.dumps(answer))) as send:
            main._run_reasoning_cycle(
                self.eye, self.emotion, self.memory, main.FactNotepad(), engine, state,
                main.Stimulus("user", "날씨는?", speaker="Butterfly"), report=events.__setitem__,
                interruption=lambda: "input" if "baby" in events else "",
            )
        send.assert_called_once()
        self.assertEqual(events["finish"]["interruption"], "input")
        turns = main._load_recent_context()
        self.assertIn("새 말", turns[0]["notice"])
        self.assertIn(answer["response"], main._format_recent_context(turns))
        self.assertNotIn(answer["response"], str(list(state.recent_activity)))
        self.assertNotIn(answer["response"], str(main.RuntimeState.load().last_experience))
