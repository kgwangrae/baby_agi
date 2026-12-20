"""활동 기록의 파일 저장·분할·기록 수준 검증."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from activity_log import ActivityLog


class ActivityLogTest(unittest.TestCase):
    def test_rotation_and_summary(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "summary"}):
            with patch.object(ActivityLog, "SEGMENT_BYTES", 350):
                log = ActivityLog({"model": "fixture"}, directory)
                log.event("user", "hello")
                log.event("activity", "rest")
                log.event("model_request", {"messages": ["private"], "model": "fixture"})
                log.event("model_response", {"message": "private", "eval_count": 2})
            paths = sorted(log.directory.glob("*.jsonl"))
            self.assertGreater(len(paths), 1)
            rows = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["sequence"] for row in rows], list(range(1, len(rows) + 1)))
            self.assertNotIn("private", json.dumps(rows))
            self.assertNotIn("rest", [row["value"] for row in rows])
            self.assertEqual(rows[-1]["work"], 1)
            self.assertEqual(rows[-1]["value"]["eval_count"], 2)

    def test_off_and_failed_write(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "off"}):
                log = ActivityLog({}, directory)
                log.event("user", "hello")
                self.assertFalse(log.directory.exists())
            with patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "detail"}):
                log = ActivityLog({}, directory)
                with patch.object(log, "_write", side_effect=OSError("fixture")):
                    log.event("user", "hello")
                self.assertTrue(log.failed)
                log.event("user", "still running")


    def test_malformed_record_and_control_grouping(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "detail"}):
            with patch.object(ActivityLog, "SEGMENT_BYTES", 350):
                log = ActivityLog({"model": "fixture"}, directory)
                log.event("control", "sleep")
                log.event("notice", "잠들었어요.")
                log.event("input", "다음 작업")
                log.event("model_response", {"bad": float("nan")})
                log.event("finish", {"calls": 1})
            paths = sorted(log.directory.glob("*.jsonl"))
            rows = [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
            events = [row for row in rows if row["kind"] not in ("session_start", "segment_start")]
            self.assertEqual([row["sequence"] for row in rows], list(range(1, len(rows) + 1)))
            self.assertEqual([row["work"] for row in events], [1, 1, 2, 2, 2])
            self.assertEqual(events[-2]["kind"], "record_error")
            self.assertEqual(events[-1]["kind"], "finish")
            self.assertFalse(log.failed)


    def test_summary_keeps_lookup_ids_and_separates_cold_review_work(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "summary"}):
            log = ActivityLog({}, directory)
            log.event("activity", "cold_review")
            log.event("model_request", {"purpose": "cold_review", "messages": ["private"]})
            log.event("cold_review_done", {"status": "unchanged"})
            log.event("input", "next")
            log.event("emotion_candidates", {"embedding_view": "private", "candidates": [{"id": "emo_a"}]})
            assessment = {"embedding_view": "private", "sources": [{"excerpt": "private"}], "error": None}
            log.event("tool_assessment", assessment)
            log.event("inference", {
                "assessment": assessment,
                "memories": [{"memory_id": "mem_a", "storage": "cold", "text": "private"}],
                "recent_steps": [{"index": 1, "end_index": 3, "thought": "private"}],
                "earlier_activity": [{"thought": "private"}],
                "facts": "private",
                "earlier_experience": {"writes_before_interruption": ["private"]}, "recent": "private",
                "initial_context": {"facts": "private"}, "thought": "note", "prompt_tokens": 12,
            })
            self.assertIn("sources", assessment)  # 같은 평가를 앱에도 보낸다.
            self.assertEqual(assessment["embedding_view"], "private")
            log.event("finish", {"calls": 1})
            log.event("activity", "digest")
            log.event("digest_result", {
                "id": "mem_a", "source_ids": ["a", "b"], "archive_excerpt": "private", "archive_text": "private",
                "archive_sources": [{"id": "a", "text": "private", "thought": "private"}],
            })
            rows = [
                json.loads(line)
                for path in sorted(log.directory.glob("*.jsonl"))
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertNotIn("private", json.dumps(rows))
            review = next(row for row in rows if row["kind"] == "cold_review_done")
            inference = next(row for row in rows if row["kind"] == "inference")
            candidates = next(row for row in rows if row["kind"] == "emotion_candidates")
            self.assertEqual(candidates["value"]["candidates"], [{"id": "emo_a"}])
            self.assertEqual(review["work"], 1)
            self.assertEqual(inference["work"], 2)
            self.assertEqual(inference["value"]["memory_ids"], ["mem_a"])
            self.assertEqual(inference["value"]["memory_storage"], ["cold"])
            self.assertEqual(inference["value"]["recent_step_indices"], [1, 2, 3])
            self.assertEqual(inference["value"]["prompt_tokens"], 12)
            self.assertEqual(inference["value"]["thought"], "note")
            digest = next(row for row in rows if row["kind"] == "digest_result")
            self.assertEqual(digest["value"], {"id": "mem_a", "source_ids": ["a", "b"]})

    def test_detail_keeps_archived_text_and_source_order_without_copying_display_fields(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "detail"}):
            log = ActivityLog({}, directory)
            sources = [{"id": "b", "time": "20261202_120000", "text": "Context: 눈 | Thought: 설렘 | Spoke: 반가워"},
                       {"id": "a", "time": "20261201_120000", "text": "어제"}]
            digest = {"id": "mem_a", "source_ids": ["a", "b"], "archive_text": "기억" * 200,
                      "archive_sources": [dict(sources[0], context="눈", thought="설렘", response="반가워"), sources[1]]}
            log.event("digest_result", digest)
            row = json.loads(next(log.directory.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(row["value"], dict(digest, archive_sources=sources))
            self.assertEqual(digest["archive_sources"][0]["thought"], "설렘")


if __name__ == "__main__":
    unittest.main()
