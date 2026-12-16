import io
import json
import unittest
from unittest.mock import patch

from reasoning import ReasoningEngine


class ReasoningInputTests(unittest.TestCase):
    def request_payload(self, memories, **kwargs):
        captured = []

        def respond(request, *, data, timeout):
            captured.append(json.loads(data.decode("utf-8")))
            return io.BytesIO(json.dumps({"done": True, "message": {"content": '{"response": "ok"}'}}).encode())

        with patch("urllib.request.urlopen", side_effect=respond):
            ReasoningEngine().process(
                "<EKMAN:JOY | VAL:0.37 | ARO:0.63>", "", memories,
                "928498981 - 77711 * exp(50)?", "", **kwargs,
            )
        return captured[0]

    def test_relationship_in_notes_reaches_prompt_without_a_fixed_parent(self):
        for relationship in ("엄마", "선생님"):
            payload = self.request_payload([], facts_context=f"- 호칭: {relationship}")
            prompt = "\n".join(row["content"] for row in payload["messages"])
            self.assertIn(f"- 호칭: {relationship}", prompt)
            self.assertNotRegex(prompt.lower(), r"\bdad\b|아빠")
            self.assertIn("write_fact", prompt)
            self.assertIn("write_diary_file", prompt)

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

    def test_continuation_keeps_the_goal_working_note_and_all_tool_results(self):
        results = [
            {"name": "calculate_math", "args": {"expression": "1 / 0"}, "status": "error", "result": "division by zero"},
            {"name": "calculate_math", "args": {"expression": "27 * 100"}, "status": "success", "result": "2700"},
        ]
        note = "중간값은 2700이며 아직 1을 빼야 한다."
        previous = {"goal": "928498981 - 77711 * exp(50)?", "thought": note, "tool_result": results[-1]}
        first = self.request_payload([])
        continuation = self.request_payload(
            [], same_turn=True, previous_experience=previous, tool_feedback=results, remaining_calls=8,
        )
        self.assertNotEqual(first["messages"][1]["content"], continuation["messages"][1]["content"])
        self.assertIn("928498981 - 77711 * exp(50)?", continuation["messages"][1]["content"])
        system = continuation["messages"][0]["content"]
        self.assertIn(note, system)
        for result in results:
            self.assertEqual(system.count(json.dumps(result, ensure_ascii=False)), 1)
        self.assertEqual(previous["tool_result"], results[-1])


class ReasoningOutputTests(unittest.TestCase):
    def test_tool_result_quotation_is_preserved(self):
        engine = ReasoningEngine()
        text = "오늘 보관함 표시는 자두 731"
        payload = json.dumps({"response": text})
        reply = engine._parse_response(payload, has_result_feedback=True)
        self.assertEqual(reply.response_text, text)

    def test_only_explicit_complete_predictions_survive_parsing(self):
        engine = ReasoningEngine()
        zero = dict(JOY=0, SAD=0, ANG=0)
        for value in (None, {"JOY": 1}, dict(zero, SAD=True), dict(zero, ANG=1.2), dict(zero, JOY="nan"), zero):
            with self.subTest(value=value):
                reply = engine._parse_response(json.dumps(dict(response="ok", expect=value)))
                self.assertEqual(reply.response_text, "ok")
                self.assertEqual(reply.expected_emotions, zero if value == zero else None)
        for fields, reason in (({}, "omitted"), ({"expect": None}, "empty"), ({"expect": {"JOY": 1}}, "invalid")):
            reply = engine._parse_response(json.dumps(dict(response="ok", **fields)))
            self.assertEqual(reply.prediction_issue, reason)
        quoted = "<RESPONSE>JOY:1 SAD:0 ANG:0</RESPONSE>"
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
                return engine.process("", "", [], "How many?", "", **kwargs)

        repaired = process(payload[:-1])
        self.assertEqual((repaired.status, repaired.response_text, repaired.inner_monologue), ("ok", "Seven.", ""))
        self.assertTrue(repaired.display_only)
        self.assertEqual(repaired.prediction_issue, "recovered")
        self.assertIsNone(repaired.expected_emotions)
        dream = engine._parse_response(payload[:-1], allow_silence=True)
        self.assertEqual(dream.status, "invalid")
        self.assertEqual(process(payload[:-1], previous_experience=pending).status, "invalid")
        self.assertEqual(process(payload[:-1], tool_feedback=[pending["tool_result"]]).status, "invalid")
        completed = process(payload, previous_experience=pending)
        self.assertEqual((completed.status, completed.response_text), ("ok", "Seven."))
