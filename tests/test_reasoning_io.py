import io
import json
import os
import unittest
from unittest.mock import patch

from body import BodyState
from reasoning import ReasoningEngine, Stimulus
from tools import calculate_math


class ReasoningInputTests(unittest.TestCase):
    def test_non_text_fields_identify_only_the_wrong_fields_without_echoing_contents(self):
        engine = ReasoningEngine()
        for payload, expected, excluded in [
            ({"thought": "private", "response": None}, ("답변(response)", "null"), "thought"),
            ({"thought": ["private"], "response": "ok"}, ("속생각(thought)", "배열"), "response"),
            ({"thought": False, "response": {"private": 1}}, ("참·거짓", "객체"), "private"),
        ]:
            result = engine._parse_response(json.dumps(payload))
            self.assertEqual(result.status, "invalid")
            for text in expected:
                self.assertIn(text, result.error_notice)
            self.assertNotIn(excluded, result.error_notice)
            self.assertNotIn("private", result.error_notice)

    def request_payload(
        self, memories, *, stimulus=None, previous_thought="", **kwargs,
    ):
        captured = []

        def respond(request, *, data, timeout):
            captured.append(json.loads(data.decode("utf-8")))
            return io.BytesIO(json.dumps({"done": True, "message": {"content": '{"thought":"I can confirm it.","response":"ok"}'}}).encode())

        with patch("urllib.request.urlopen", side_effect=respond):
            ReasoningEngine().process(
                "<EKMAN:JOY | VAL:0.37 | ARO:0.63>", stimulus or Stimulus("user", "928498981 - 77711 * exp(50)?"),
                memories, previous_thought, **kwargs,
            )
        return captured[0]

    @staticmethod
    def tool_step(index, tool, **fields):
        return dict(index=index, tool_result=ReasoningEngine.experience_for_prompt(tool), **fields)

    def test_changing_language_time_and_state_preserves_the_mode_and_tool_prefix(self):
        messages = []
        for phrase, language, clock, mood in (
            ("누구야?", "Korean", "10:21:33", 0.5),
            ("Who are you?", "English", "11:03:07", -0.5),
        ):
            with patch("reasoning.time.strftime", return_value=clock):
                rows = self.request_payload(
                    ["기억"], stimulus=Stimulus("user", phrase, "관찰 " + clock), current_mood=mood,
                    facts_context="수첩 " + phrase, body_state_context="몸 " + clock,
                    previous_thought="생각 " + clock, recent_context="대화 " + clock,
                )["messages"]
            system, request = (row["content"] for row in rows)
            for field in (f"mostly {language}", f"Current Time: {clock}", "몸 " + clock, "수첩 " + phrase, "생각 " + clock,
                          "관찰 " + clock, "대화 " + clock, "기억"):
                self.assertIn(field, system)
            self.assertIn(phrase, request)
            messages.append(system)
        shared = os.path.commonprefix(messages)
        self.assertIn('"name":"drawer"', shared)
        self.assertIn("calculator", shared)
        self.assertIn("recall_query", shared)
        self.assertNotIn("write_note", shared)
        dream = self.request_payload(["잠결에 떠오른 장면"], stimulus=Stimulus("dream"))["messages"][0]["content"]
        self.assertIn("잠결에 떠오른 장면", dream)
        self.assertIn("calculate_math", dream)
        self.assertNotIn("write_note", dream)

    def test_final_decision_gets_the_result_without_the_tool_manuals(self):
        calculation = dict(name="calculate_math", status="success", result="128565")
        with patch.object(ReasoningEngine, "DRAWER_GUIDE", 2):
            rows = self.request_payload([], recent_steps=[self.tool_step(1, calculation)],
                                        finish_only_reason="budget")["messages"]
        prompt = "".join(row["content"] for row in rows)
        self.assertEqual(prompt.count("128565"), 1)
        self.assertIn("last decision", prompt)
        self.assertNotIn("write_note", prompt)

    def test_temperament_is_optional_and_stays_out_of_consolidation_and_history(self):
        summary = ReasoningEngine(body_state=BodyState())._build_compress_system_prompt()
        self.assertNotIn("social preference", summary)
        self.assertNotIn("write_note", summary)
        previous = {"body_after_reasoning": {"social_need": 0.843, "fatigue": 0.723}}
        for show in (False, True):
            for value in (-1, -0.6, 0, 0.9999999, 1):
                with patch.multiple(ReasoningEngine, CONTACT_PREFERENCE_IN_PROMPT=show, CONTACT_PREFERENCE=value):
                    payload = self.request_payload([], previous_experience=previous)
                prompt = payload["messages"][0]["content"]
                self.assertEqual(prompt.count("social preference"), int(show))
                self.assertEqual(f"social preference {value} (" in prompt, show)
                self.assertEqual("prefers time alone" in prompt, show)
                self.assertNotIn("0.843", prompt)
                self.assertIn("0.723", prompt)
        self.assertEqual(previous["body_after_reasoning"]["social_need"], 0.843)

    def test_note_results_are_sent_once_without_repeating_superseded_writes(self):
        key = "n0123456789"
        old = {"id": key, "title": "지운 제목", "text": "예전 내용"}
        saved = dict(name="write_note", status="success", args=old, result=f"Updated note {key}.")
        for name in ("read_note", "search_notes"):
            with self.subTest(name=name):
                page = "[기록]\n현재 글"
                read = dict(name=name, status="success", result=page)
                steps = [self.tool_step(1, saved), self.tool_step(2, read)]
                payload = self.request_payload([page], preceding_step={"tool_result": read}, recent_steps=steps)
                prompt = "\n".join(m["content"] for m in payload["messages"])
                self.assertEqual(prompt.count("현재 글"), 1)
                self.assertIn(saved["result"], prompt)
                self.assertNotIn("지운 제목", prompt)
                self.assertNotIn("예전 내용", prompt)
        self.assertEqual(saved["args"]["text"], "예전 내용")
        diary = dict(name="write_diary_file", status="success", args=dict(title="오늘", content="일기 본문"))
        self.assertEqual(ReasoningEngine.experience_for_prompt(diary)["args"], {"title": "오늘"})
        failed = dict(saved, status="unknown")
        self.assertEqual(ReasoningEngine.experience_for_prompt(failed)["args"], old)

    def test_python_feedback_keeps_the_failing_code_without_repeating_the_input(self):
        args = {"data": "입력 자료", "code": "print(int(data))"}
        error = "Python error at line 1, column 7: ValueError"
        attempt = dict(name="python", status="error", args=args, result=error + "\nSource line: " + args["code"])
        failed = ReasoningEngine.experience_for_prompt(attempt)
        self.assertEqual(failed["args"], {"code": args["code"]})
        self.assertEqual(failed["result"], error)
        self.assertEqual(attempt["args"]["data"], "입력 자료")
        for name, target, body in [
            ("python", {}, args),
            ("python", {"id": "rows", "file": "목록.csv"}, {}),
            ("edit_tool", {"id": "rows"}, {"code": "print(data)"}),
            ("write_file", {"name": "목록.csv"}, {"text": "긴 내용"}),
        ]:
            with self.subTest(name=name, target=target):
                result = dict(name=name, args={**target, **body}, status="success")
                self.assertEqual(ReasoningEngine.experience_for_prompt(result)["args"], target)

    def test_blocked_requests_identify_the_target_without_echoing_private_inputs(self):
        private = "미전송 내용 7281"
        requests = [
            ("write_file", {"name": "비용.csv", "text": private}, "Choose a new file name."),
            ("edit_tool", {"id": "rows", "code": private}, "File write budget exceeded."),
            ("python", {"file": "표.csv", "code": private}, "Task interrupted."),
            ("browser", {"action": "open", "value": private}, "Public web is disabled."),
            ("browser", {"action": "search", "value": private}, "Public web is disabled."),
            ("write_note", {"id": {"text": private}}, "Use a note id."),
        ]
        steps = [
            self.tool_step(i, dict(name=name, args=args, status="blocked", result=reason))
            for i, (name, args, reason) in enumerate(requests, 1)
        ]
        messages = self.request_payload([], recent_steps=steps)["messages"]
        prompt = "\n".join(message["content"] for message in messages)
        for target in ("비용.csv", '"rows"', "표.csv", '"action": "open"', '"action": "search"'):
            self.assertEqual(prompt.count(target), 1)
        self.assertIn("Choose a new file name.", prompt)
        self.assertNotIn(private, prompt)
        self.assertNotIn("input {}", prompt)

    def test_relationship_in_notes_reaches_prompt_without_a_fixed_parent(self):
        for relationship in ("엄마", "선생님"):
            payload = self.request_payload([], facts_context=f"- 호칭: {relationship}")
            prompt = "\n".join(row["content"] for row in payload["messages"])
            self.assertIn(f"- 호칭: {relationship}", prompt)
            self.assertNotRegex(prompt.lower(), r"\bdad\b|아빠")
            self.assertIn("drawer", prompt)

    def test_general_recall_omits_only_the_recorded_prediction(self):
        header = (
            "[Memory ID: mem_20261210_example] [VIVID/episode: 20261210_003350] "
            "(Source: experience, Recency: now, Importance: SIGNIFICANT, Arousal: 0.63) "
        )
        prediction = " | Expect: JOY=0.37, SAD=0.63, ANG=0.00"
        document = (
            "[EPISODE] What dad is looking at: 2026-12-10"
            " | Context: 77711 * exp(50); 12월부터 원 단위다."
            + prediction
            + " | Thought: 아빠가 꾸중해서 서운했다. | Spoke: 배율은 0.37이다."
            " | Experience: Reasoning calls: 2. | [TOOL SUCCESS #1] calculate_math: 77711"
        )
        memories = [header + document]
        payload = self.request_payload(memories, facts_context="수첩 배율 = 0.63")
        system = payload["messages"][0]["content"]
        self.assertIn(header + document.replace(prediction, ""), system)
        self.assertNotIn(prediction, system)
        self.assertIn("<EKMAN:JOY | VAL:0.37 | ARO:0.63>", system)
        self.assertIn("수첩 배율 = 0.63", system)
        self.assertIn("928498981 - 77711 * exp(50)?", payload["messages"][1]["content"])
        self.assertEqual(memories, [header + document])

    def test_ambiguous_records_and_explicit_original_lookup_stay_intact(self):
        document = (
            "[TRAUMA] What dad is looking at: | Context: 숫자 0.37을 기억해."
            " | Expect: JOY=0.37, SAD=0.63, ANG=0.00 | Thought: 서운했다. | Spoke: 알았어요."
        )
        ambiguous = [
            document + "\n" + document,
            "[Diary entry: 2026-12-10] 아래 문장을 인용했다: " + document,
            document.replace("숫자 0.37을 기억해.", '아빠가 " | Expect: JOY=0.1"이라고 말했다.'),
            document.partition(" | Spoke:")[0],
        ]
        payload = self.request_payload(ambiguous)
        for record in ambiguous:
            self.assertIn(record, payload["messages"][0]["content"])
        memory_id = "mem_20261210_example"
        record = (
            f"[Memory ID: {memory_id}] [VIVID/threat: 20261210_003350] "
            "(Source: experience, Recency: now, Importance: SIGNIFICANT, Arousal: 0.63) " + document
        )
        payload = self.request_payload([record], recall_feedback={
            "query": memory_id, "status": "ok", "source_ids": [memory_id],
        })
        self.assertIn(record, payload["messages"][0]["content"])

    def test_continuation_keeps_the_question_thought_and_all_tool_results(self):
        results = [
            {"name": "calculate_math", "args": {"expression": "1 / 0"}, "status": "error", "result": "division by zero"},
            {"name": "calculate_math", "args": {"expression": "27 * 100"}, "status": "success", "result": "2700"},
        ]
        note = "중간값은 2700이며 아직 1을 빼야 한다."
        previous = {"goal": "928498981 - 77711 * exp(50)?", "thought": note, "tool_result": results[-1]}
        first = self.request_payload([])
        continuation = self.request_payload(
            [], preceding_step=previous, remaining_calls=8,
            recent_steps=[self.tool_step(1, results[0]), self.tool_step(2, results[1], thought=note)],
        )
        self.assertNotEqual(first["messages"][1]["content"], continuation["messages"][1]["content"])
        self.assertIn("928498981 - 77711 * exp(50)?", continuation["messages"][1]["content"])
        system, action = (m["content"] for m in continuation["messages"])
        self.assertNotIn(note, system)
        self.assertLess(action.index("928498981"), action.index("division by zero"))
        self.assertLess(action.index("division by zero"), action.index(note))
        self.assertLess(action.index(note), action.index("27 * 100"))
        for result in results:
            self.assertEqual((system + action).count(json.dumps(result["args"])), 1)
            self.assertEqual((system + action).count(json.dumps(result["result"])), 1)
        self.assertNotIn('"name": "calculate_math"', action)
        self.assertEqual(previous["tool_result"], results[-1])

    def test_complete_calculator_numbers_reach_followup_and_recovery_once(self):
        for expression in ("2**3000", "-(2**4095)", "exp(50)"):
            result = calculate_math(expression, raise_errors=True)
            record = dict(name="calculate_math", args={"expression": expression}, status="success", result=result)
            for same_turn in (True, False):
                with self.subTest(expression=expression, same_turn=same_turn):
                    previous = dict(model_read=False, tool_result=record)
                    original = json.dumps(previous, sort_keys=True)
                    payload = self.request_payload(
                        [], preceding_step=previous if same_turn else None,
                        previous_experience=None if same_turn else previous,
                        recent_steps=[self.tool_step(1, record)] if same_turn else None,
                    )
                    prompt = "\n".join(m["content"] for m in payload["messages"])
                    self.assertEqual(prompt.count(json.dumps(result)), 1)
                    self.assertEqual(prompt.count(json.dumps(record["args"])), 1)
                    self.assertEqual(json.dumps(previous, sort_keys=True), original)

    def test_calculator_exception_does_not_expand_other_tool_text(self):
        number = calculate_math("2**3000", raise_errors=True)
        for name, status, result in (
            ("calculate_math", "error", number),
            ("unknown_tool", "success", number),
            ("calculate_math", "success", "설명" * 500),
            ("calculate_math", "success", str(2**4096)),
            ("calculate_math", "success", "9" * 5000),
        ):
            with self.subTest(name=name, status=status, length=len(result)):
                original = dict(name=name, status=status, result=result)
                view = ReasoningEngine.experience_for_prompt(original)
                self.assertNotEqual(view["result"], result)
                self.assertIn("[excerpt; full length", view["result"])
                self.assertEqual(original["result"], result)
        diary = dict(name="read_diary_file", status="success", result="2026-12-14, next_offset: 904\n" + number)
        self.assertEqual(ReasoningEngine.experience_for_prompt(diary)["result"], diary["result"].splitlines()[0])

    def test_request_limits_are_logged_without_sending_trace_fields_to_ollama(self):
        engine = ReasoningEngine()
        for context in (0, 8192):
            for purpose in ("reasoning", "consolidation", "cold_review"):
                with self.subTest(context=context, purpose=purpose):
                    engine.NUM_CTX = context
                    events, sent = {}, {}
                    engine.trace = events.__setitem__

                    def respond(request, *, data, timeout):
                        sent.update(payload=json.loads(data), timeout=timeout)
                        content = '{"thought":"I can confirm it.","response":"ok"}' if purpose == "reasoning" else "가람은 이번 달부터 원 단위다."
                        return io.BytesIO(json.dumps(dict(done=True, message=dict(content=content))).encode())

                    with (patch("urllib.request.urlopen", side_effect=respond),
                          patch("model_profiles.runtime_snapshot", return_value={"phase": "after_response", "status": "error"})):
                        if purpose == "reasoning":
                            engine.process("", Stimulus("user", "확인"), [], remaining_seconds=1.25, max_tokens=512)
                        else:
                            engine.compress_memories("장부 기록", review_perspective="현재" if purpose == "cold_review" else None)
                    payload, event = sent["payload"], events["model_request"]
                    self.assertEqual(event["purpose"], purpose)
                    self.assertEqual(event["timeout_seconds"], sent["timeout"])
                    self.assertEqual(sent["timeout"], 1.25 if purpose == "reasoning" else engine.COMPRESS_TIMEOUT)
                    self.assertEqual(event["requested_context_tokens"], context or None)
                    self.assertEqual(event["input_chars"], sum(len(row["content"]) for row in payload["messages"]))
                    self.assertEqual(payload["options"].get("num_ctx"), context or None)
                    self.assertEqual(payload["options"]["num_predict"], 512 if purpose == "reasoning" else engine.COMPRESS_MAX_TOKENS)
                    for key in ("timeout_seconds", "requested_context_tokens", "input_chars"):
                        self.assertNotIn(key, payload)

    def test_prompt_cache_metrics_distinguish_zero_from_unsupported(self):
        for cached, expected in ((None, None), (0, 0), (18, 18), (True, None), (-1, None)):
            reply = dict(done=True, message=dict(content='{"thought":"I can confirm it.","response":"ok"}'), prompt_eval_duration=1000)
            if cached is not None:
                reply["prompt_eval_cached_count"] = cached
            with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
                result = ReasoningEngine().process("", Stimulus("user", "확인"), [])
            self.assertEqual((result.cached_tokens, result.prompt_ns, result.generation_ns), (expected, 1000, None))

    def test_runtime_samples_follow_responses_once_per_model_and_context(self):
        engine = ReasoningEngine()
        engine.NUM_CTX = 0
        events = []

        def run(purpose="reasoning", *, length=False):
            content = '{"thought":"I can confirm it.","response":"ok"}' if purpose == "reasoning" else "가람은 이번 달부터 원 단위다."
            reply = dict(done=True, message=dict(content=content), done_reason="length" if length else "stop")
            with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
                if purpose == "reasoning":
                    return engine.process("", Stimulus("user", "확인"), [])
                return engine.compress_memories("장부 기록", review_perspective="현재" if purpose == "cold_review" else None)

        with patch("model_profiles.runtime_snapshot", side_effect=[
            dict(phase="after_response", status="loaded", context_length=4096),
            dict(phase="after_response", status="loaded", context_length=8192),
            dict(phase="after_response", status="error", error="조회 실패"),
        ]) as sample:
            run()
            sample.assert_not_called()
            engine.trace = lambda kind, value: events.append((kind, value))
            run()
            sample.assert_called_once_with(engine.ollama_chat_url, engine.model_name)
            run("consolidation")
            self.assertEqual(sample.call_count, 1)
            engine.NUM_CTX = 8192
            self.assertEqual(run("cold_review", length=True), "")
            self.assertEqual(sample.call_count, 2)
            run()
            self.assertEqual(sample.call_count, 2)
            engine.model_name = "other:latest"
            run()
            run()
            self.assertEqual(sample.call_count, 3)
        snapshots = [value for kind, value in events if kind == "model_runtime"]
        self.assertEqual([value["requested_context_tokens"] for value in snapshots], [None, 8192, 8192])
        self.assertEqual([value["status"] for value in snapshots], ["loaded", "loaded", "error"])
        for index, (kind, value) in enumerate(events):
            if kind == "model_runtime":
                self.assertEqual(events[index - 1][0], "model_response")

    def test_autonomous_followup_preserves_the_cue_and_actual_lookup(self):
        memory_id = "mem_20261214_fixture"
        document = (
            "[EPISODE] Screen observation: none | Context: 카피바라를 봤다."
            " | Expect: JOY=0.37, SAD=0.63, ANG=0.00"
            " | Thought: 신기했다. | Spoke: 귀엽다."
        )
        projected = document.replace(" | Expect: JOY=0.37, SAD=0.63, ANG=0.00", "")
        note = {"origin": "dream", "goal": "예전 여행이 궁금하다.", "thought": "동물원에 갔던 기억"}
        related = "[Memory ID: mem_related] 다른 동물을 봤던 경험"
        for dreaming, label in ((True, "Dream"), (False, "Recall")):
            with self.subTest(dreaming=dreaming):
                seed = f"[{label}] [Remembered source: {memory_id}] {document}"
                first = self.request_payload([], stimulus=Stimulus(label.lower(), seed))
                self.assertIn(projected, first["messages"][1]["content"])
                self.assertNotIn(" | Expect:", first["messages"][1]["content"])
                lookup = dict(query="다른 동물", status="ok", source_ids=["mem_related"], requested_at_call=1)
                later = self.request_payload(
                    [related], stimulus=Stimulus(label.lower(), seed),
                    preceding_step=note, recent_steps=[dict(index=1, thought=note["thought"], lookup=lookup)],
                    previous_thought=note["goal"], remaining_calls=6, recall_feedback=lookup,
                )
                system, action = (message["content"] for message in later["messages"])
                self.assertIn(f"[{label}] [Remembered source: {memory_id}] {projected}", action)
                self.assertNotIn(memory_id, system)
                self.assertLess(action.index(note["thought"]), action.index("다른 동물"))
                self.assertEqual((system + action).count('"query": "다른 동물"'), 1)
                self.assertIn(note["goal"], system)
                self.assertNotIn('"goal":', system)
                self.assertIn(related, system)
                self.assertEqual(note["goal"], "예전 여행이 궁금하다.")
                self.assertIn("recall_query", system)

    def test_explicit_seed_lookup_does_not_duplicate_or_strip_the_original(self):
        memory_id = "mem_20261214_fixture"
        document = (
            "[EPISODE] Screen observation: none | Context: 이전 사건."
            " | Expect: JOY=0.2, SAD=0.1, ANG=0.0 | Thought: 기억. | Spoke: 답변."
        )
        record = (
            f"[Memory ID: {memory_id}] [VIVID/episode: 20261214_010101] "
            "(Source: experience, Recency: now) " + document
        )
        payload = self.request_payload(
            [record],
            stimulus=Stimulus("dream", f"[Dream] [Remembered source: {memory_id}] {document}"),
            recall_feedback={"query": memory_id, "status": "ok", "source_ids": [memory_id]},
            preceding_step={"origin": "dream", "goal": "Self-directed recall", "thought": "다시 찾아봤다."},
        )
        system = payload["messages"][0]["content"]
        self.assertIn(record, system)
        self.assertEqual(system.count("[EPISODE] Screen observation: none"), 1)
        self.assertIn(f"[Dream] [Remembered source: {memory_id}]", payload["messages"][1]["content"])
        self.assertNotIn(document, payload["messages"][1]["content"])
        self.assertNotIn('"goal":', system)
        self.assertNotIn("Self-directed recall", system)

    def test_autonomous_followup_keeps_actual_tool_results_distinct_from_new_user_input(self):
        outcomes = [
            dict(name="calculate_math", args={"expression": "2 + 2"}, status="success", result="4"),
            dict(name="calculate_math", args={"expression": "1 / 0"}, status="error", result="division by zero"),
        ]
        for dreaming in (True, False):
            for outcome in outcomes:
                with self.subTest(dreaming=dreaming, status=outcome["status"]):
                    previous = {"origin": "dream" if dreaming else "thought", "thought": "결과를 확인하자",
                                "tool_result": outcome}
                    payload = self.request_payload(
                        [], stimulus=Stimulus(previous["origin"]),
                        preceding_step=previous, recent_steps=[self.tool_step(1, outcome, thought=previous["thought"])],
                    )
                    system, action = (message["content"] for message in payload["messages"])
                    status = "completed" if outcome["status"] == "success" else "error"
                    returned = status + ": " + json.dumps(outcome["result"])
                    self.assertEqual((system + action).count(returned), 1)
                    self.assertLess(action.index(previous["thought"]), action.index(returned))
                    self.assertIn("[Dream]" if dreaming else "[Thought]", action)
                    self.assertNotIn("[User]", action)
                    self.assertEqual(previous["tool_result"], outcome)

    def test_seedless_thought_and_screen_observation_are_distinct(self):
        note = {"origin": "thought", "goal": "스스로 고른 놀이", "thought": "중간 생각"}
        thought = self.request_payload(
            [], stimulus=Stimulus("thought"), preceding_step=note, recent_steps=[dict(index=1, thought=note["thought"])],
        )
        system = thought["messages"][0]["content"]
        self.assertIn(note["thought"], thought["messages"][1]["content"])
        self.assertNotIn('"goal":', system)
        self.assertIn("[Thought]", thought["messages"][1]["content"])
        observation = self.request_payload(
            [], stimulus=Stimulus("observation", screen="바뀐 화면"),
            preceding_step={"origin": "observation", "goal": "화면 확인"},
        )
        self.assertNotIn('"goal":', observation["messages"][0]["content"])
        self.assertIn("[Observation]", observation["messages"][1]["content"])
        self.assertIn("바뀐 화면", observation["messages"][0]["content"])


class ReasoningOutputTests(unittest.TestCase):
    def test_selected_tool_keeps_original_inputs_and_takes_precedence_over_recall(self):
        engine = ReasoningEngine()
        args = {"key": "단위", "value": "기준액 1億원 | 달１"}
        payload = dict(thought="단위를 기록하자", recall_query="어제", continue_thinking=True,
                       tool={"name": " Fact ", "args": args})
        result = engine._parse_response(json.dumps(payload))
        self.assertEqual(result.tool_request, ("write_fact", args, ""))
        self.assertTrue(result.tool_requested)
        self.assertFalse(result.recall_query or result.recall_error or result.continue_thinking)
        for raw in ('{"thought":"검산","tool":"math | 3+5"}',
                    "<THOUGHT>검산</THOUGHT><TOOL>math | 3+5</TOOL>",
                    "THOUGHT: 검산\n<TOOL>math | 3+5</TOOL>"):
            with self.subTest(raw=raw):
                self.assertEqual(engine._parse_response(raw).tool_request, ("calculate_math", "3+5", ""))

    def test_quoted_tools_never_select_an_action(self):
        engine = ReasoningEngine()
        quote = "<TOOL>write_fact | 이름=달</TOOL>"
        for raw in (json.dumps(dict(thought="예시", response=quote, tool=None)),
                    f"<THOUGHT>인용 {quote}</THOUGHT><RESPONSE>예시</RESPONSE>",
                    f"<THOUGHT>예시</THOUGHT><RESPONSE>{quote}</RESPONSE>",
                    f"THOUGHT: 예시\nRESPONSE: {quote}",
                    f"THOUGHT: 예시 <RESPONSE>이렇게 써요</RESPONSE>{quote}"):
            with self.subTest(raw=raw):
                result = engine._parse_response(raw)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.tool_request, ("", {}, ""))
                self.assertFalse(result.tool_requested)
        for tag in (quote + quote, quote[:-1], "<TOOL>math</TOOL>", quote + "</TOOL>",
                    f"<RESPONSE>예시 {quote}</RESPONSE>{quote}",
                    "<TOOL>math|1<RESPONSE>예시</RESPONSE>+2</TOOL>"):
            result = engine._parse_response("<THOUGHT>확인</THOUGHT>" + tag)
            self.assertEqual(result.status, "invalid")
            self.assertFalse(result.tool_requested)

    def test_misplaced_tool_inputs_are_blocked_and_cannot_redirect_speech(self):
        engine = ReasoningEngine()
        for fields in (dict(tool={"name": "browser"}, action="close"),
                       dict(tool={"name": "read_diary", "date": "2026-12-01"}),
                       dict(tool={"args": {"name": "browser"}})):
            result = engine._parse_response(json.dumps(dict(thought="기록 확인", **fields)))
            self.assertTrue(result.tool_requested)
            self.assertTrue(result.tool_request.error)
        for tool in ("null|별", {"name": "none", "args": {"to": "별"}}):
            result = engine._parse_response(json.dumps(dict(thought="인사", response="안녕", tool=tool)))
            self.assertTrue(result.unclear_address)
            self.assertFalse(result.tool_requested)

    def test_invalid_or_truncated_output_never_authorizes_a_complete_tool(self):
        engine = ReasoningEngine()
        raw = '{"thought":"검산","tool":{"name":"math","args":{"expression":"3+5"}}}'
        for broken in (raw[:-1], raw[:-1] + ',"tool":null}', raw[:-1] + ',"continue_thinking":"true"}'):
            self.assertEqual(engine._parse_response(broken).tool_request, ("", {}, ""))
        for flags in (dict(done=False), dict(done=True, done_reason="length")):
            reply = dict(flags, message={"content": raw})
            with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
                result = engine.process("", Stimulus("user", "계산해 줘"), [])
            self.assertEqual(result.status, "truncated")
            self.assertEqual(result.tool_request, ("", {}, ""))

    def test_each_decision_requires_a_reason_after_cleaning(self):
        engine = ReasoningEngine()
        for request in (
            '{"response":"완료"}', '{"thought":"...", "response":"", "continue_thinking":false}',
            '{"thought":"<THOUGHT>  </THOUGHT>", "response":"", "continue_thinking":true}',
            '{"thought":"文字", "recall_query":"그때는?"}', '<TOOL>calculate_math | 2+2</TOOL>',
            '{"response":"복구", "tool":null',
            '{"tool":{"name":"write_fact"}, "thought":"뒤늦은 이유"}',
            '<RESPONSE>완료</RESPONSE><THOUGHT>나중에 적은 이유</THOUGHT>',
        ):
            with self.subTest(request=request):
                result = engine._parse_response(request)
                self.assertEqual(result.status, "invalid")
                self.assertIn("이유", result.error_notice)
                self.assertFalse(result.tool_requested or result.recall_query or result.continue_thinking)
                self.assertFalse(result.response_text)
        reason = "마지막 식은 4가 되니 나눗셈으로 바꿔 보자."
        for fields in ({"response": ""}, {}):
            result = engine._parse_response(json.dumps(dict(thought=reason, continue_thinking=True, **fields)))
            self.assertEqual((result.status, result.inner_monologue, result.continue_thinking), ("ok", reason, True))
        typo = engine._parse_response(json.dumps(dict(thought=reason, reponse="네", continue_thinking=True)))
        self.assertEqual(typo.status, "invalid")

    def test_incomplete_unicode_is_rejected_before_speech_or_tool_execution(self):
        engine = ReasoningEngine()
        valid = r'{"thought":"인사","response":"반가워\ud83d\ude03","tool":null}'
        self.assertEqual(engine._parse_response(valid).response_text, "반가워😃")
        broken = valid.replace(r"\ude03", "")
        tool = r'{"thought":"저장","tool":{"name":"write_note","args":{"text":"\udc00"}}}'
        for line in (broken, broken[:-1], tool):
            result = engine._parse_response(line)
            self.assertEqual(result.status, "invalid")
            self.assertFalse(result.tool_requested or result.response_text)

    def test_tool_result_quotation_is_preserved(self):
        engine = ReasoningEngine()
        text = ":) 오늘 보관함 표시는 자두 731\nif x:\n    print(x)  # 표시:"
        payload = json.dumps({"thought": "확인한 표시를 전하자", "response": text})
        reply = engine._parse_response(payload, has_result_feedback=True)
        self.assertEqual(reply.response_text, text)

    def test_speech_keeps_words_and_marks_unsupported_units(self):
        engine = ReasoningEngine()
        text = "In fact, I found the tool you wanted."
        for raw in (f"<THOUGHT>I checked</THOUGHT><RESPONSE>{text}</RESPONSE>",
                    f"THOUGHT: I checked\nRESPONSE: {text}\nEXPECT: JOY:0 SAD:0 ANG:0"):
            self.assertEqual(engine._parse_response(raw).response_text, text)
        reply = engine._parse_response('{"thought":"금액","response":"기준은 1億원"}')
        self.assertEqual(reply.response_text, "기준은 1[한자 생략]원")
        reply = engine._parse_response('{"thought":"달１  파일에 1億원","response":"응"}')
        self.assertEqual(reply.inner_monologue, "달１  파일에 1[한자 생략]원")
        reply = engine._parse_response('{"thought":"文字。","tool":{"name":"write_fact"}}')
        self.assertEqual(reply.status, "invalid")

    def test_only_explicit_complete_predictions_survive_parsing(self):
        engine = ReasoningEngine()
        zero = dict(JOY=0, SAD=0, ANG=0)
        for value in (None, {"JOY": 1}, dict(zero, SAD=True), dict(zero, ANG=1.2), dict(zero, JOY="nan"), zero):
            with self.subTest(value=value):
                reply = engine._parse_response(json.dumps(dict(thought="확인했으니 알리자", response="ok", expect=value)))
                self.assertEqual(reply.response_text, "ok")
                self.assertEqual(reply.expected_emotions, zero if value == zero else None)
        for fields, reason in (({}, "omitted"), ({"expect": None}, "empty"), ({"expect": {"JOY": 1}}, "invalid")):
            reply = engine._parse_response(json.dumps(dict(thought="확인했으니 알리자", response="ok", **fields)))
            self.assertEqual(reply.prediction_issue, reason)
        quoted = "<THOUGHT>예시를 보여 주자</THOUGHT><RESPONSE>JOY:1 SAD:0 ANG:0</RESPONSE>"
        self.assertIsNone(engine._parse_response(quoted).expected_emotions)
        self.assertEqual(engine._parse_response(quoted + "<EXPECT>JOY:0 SAD:0 ANG:0</EXPECT>").expected_emotions, zero)

    def test_only_completed_summaries_can_replace_records(self):
        engine = ReasoningEngine()
        summary = "가람은 이번 달부터 원 단위다."
        for flags, expected in (({}, ""), ({"done": False}, ""), ({"done": True, "done_reason": "length"}, ""),
                                ({"done": True}, summary)):
            reply = dict(flags, message={"content": summary})
            with self.subTest(flags=flags), patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
                self.assertEqual(engine.compress_memories("장부 기록", fallback_text="원본"), expected)
        reply = dict(done=True, message={"content": "기억" * (engine.MAX_COMPRESSED_MEMORY_CHARS + 1)})
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
            self.assertEqual(engine.compress_memories("장부 기록", fallback_text="원본"), "")

    def test_review_decisions_never_replace_the_records_being_summarized(self):
        engine = ReasoningEngine()
        for answer, decision in (("UNCHANGED。", "UNCHANGED"), ("ＵＳＥ＿ＯＲＩＧＩＮＡＬ", "USE_ORIGINAL")):
            for perspective, expected in ((None, ""), ("현재", decision)):
                reply = dict(done=True, message={"content": answer})
                with (self.subTest(answer=answer, perspective=perspective),
                      patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode()))):
                    self.assertEqual(engine.compress_memories("장부 기록", review_perspective=perspective), expected)

    def test_summary_never_drops_a_unit_to_make_text_valid(self):
        engine = ReasoningEngine()
        with patch("urllib.request.urlopen") as request:
            self.assertEqual(engine.compress_memories("기준액은 1億원으로 고쳤다."), "")
            request.assert_not_called()
        for content, expected in (
            ("기준액은 1億원으로 고쳤다.", ""),
            ("기준액은 1억원으로 고쳤다.", "기준액은 1억원으로 고쳤다."),
            ("코드文件에 기준액을 남겼다.", "코드 파일에 기준액을 남겼다."),
            ("‘달１’의 기록은 그대로다。", "‘달１’의 기록은 그대로다。"),
        ):
            reply = dict(done=True, message={"content": content})
            response = io.BytesIO(json.dumps(reply).encode())
            with self.subTest(content=content), patch("urllib.request.urlopen", return_value=response):
                self.assertEqual(engine.compress_memories("장부 기록"), expected)

    def test_repaired_reply_cannot_acknowledge_a_tool_result(self):
        engine = ReasoningEngine()
        payload = json.dumps({
            "thought": "working note", "response": "Seven.", "tool": None, "expect": dict(JOY=1, SAD=0, ANG=0),
        })
        pending = {
            "model_read": False,
            "tool_result": {"name": "calculate_math", "status": "success", "result": "7"},
        }

        def process(content, **kwargs):
            reply = {"done": True, "message": {"content": content}}
            with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
                return engine.process("", Stimulus("user", "How many?"), [], **kwargs)

        repaired = process(payload[:-1])
        self.assertEqual((repaired.status, repaired.response_text, repaired.inner_monologue), ("ok", "Seven.", ""))
        self.assertTrue(repaired.display_only)
        self.assertEqual(repaired.tool_request, ("", {}, ""))
        self.assertEqual(repaired.prediction_issue, "recovered")
        self.assertIsNone(repaired.expected_emotions)
        dream = engine._parse_response(payload[:-1], allow_silence=True)
        self.assertEqual(dream.status, "invalid")
        self.assertEqual(process(payload[:-1], previous_experience=pending).status, "invalid")
        self.assertEqual(process(payload[:-1], recent_steps=[dict(index=1, **pending)]).status, "invalid")
        completed = process(payload, previous_experience=pending)
        self.assertEqual((completed.status, completed.response_text), ("ok", "Seven."))
