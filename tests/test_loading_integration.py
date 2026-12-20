"""실제 모델·DB 없이 모델 연결과 터미널 입출력을 확인한다."""

import importlib.util
import io
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch


def load_module(name):
    path = Path(__file__).resolve().parents[1] / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"loading_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


class LoadingIntegrationTests(unittest.TestCase):
    def test_failed_emotion_lookup_cannot_write_a_new_record(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            emotion = load_module("emotion")
        with patch.object(emotion.EmotionEngine, "_open_chroma_client"):
            engine = emotion.EmotionEngine(encoder=Mock())
        engine.CHROMA_RETRY_BASE_DELAY = 0
        engine.db.count.return_value = 5
        for failure in (OSError("read failed"), {"distances": [[]], "metadatas": [[]]}):
            with self.subTest(failure=failure):
                engine.db.query.side_effect = failure if isinstance(failure, Exception) else None
                engine.db.query.return_value = failure
                with self.assertRaises((OSError, ValueError)):
                    engine.evaluate("", "입력", "", dict(JOY=1, SAD=0, ANG=0))
                engine.db.upsert.assert_not_called()

    def test_report_distinguishes_missing_prediction_from_a_write_of_zero(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            emotion = load_module("emotion")
        with patch.object(emotion.EmotionEngine, "_open_chroma_client"):
            engine = emotion.EmotionEngine(encoder=Mock())
        engine.encoder.encode.return_value.tolist.return_value = [1.0]
        engine.db.count.return_value = 1
        engine.db.query.return_value = {
            "distances": [[0]], "metadatas": [[{"valence": 0}]], "ids": [["seed_1"]], "documents": [["단서"]],
        }
        engine.LEARNING_THRESHOLD = 0
        engine.SURPRISE_ENCODING_GAIN = 0
        report = {}
        engine.evaluate("", "입력", "", None, assessment=report)
        self.assertIsNone(report["error"])
        self.assertEqual(report["sources"], [dict(id="seed_1", share=1, valence=0, excerpt="단서")])
        self.assertIsNone(report["stored"])
        engine.db.upsert.assert_not_called()
        engine.evaluate("", "입력", "", dict(JOY=1, SAD=0, ANG=0), assessment=report)
        engine.db.upsert.assert_called_once()
        self.assertEqual(report["stored"], 0)

        # 관찰용 전후값을 받아도 내부 해석을 새 외부 경험으로 쓰거나 두 번 조회하지 않는다.
        before = dict(valence=engine.valence, arousal=engine.arousal, mood=engine.mood)
        engine.db.upsert.reset_mock()
        queries = engine.db.query.call_count
        engine.evaluate("", "", "생각", dict(JOY=1, SAD=0, ANG=0),
                        allow_learning=False, assessment=report)
        self.assertEqual(report["before"], before)
        self.assertEqual(report["after"]["valence"], engine.valence)
        self.assertEqual(report["learning_reason"], "internal")
        self.assertFalse(report["allow_learning"])
        self.assertIsNone(report["stored"])
        self.assertEqual(engine.db.query.call_count, queries + 1)
        engine.db.upsert.assert_not_called()

        # 평가할 입력이 없으면 예측이 있어도 오차·검색 근거를 만든 것처럼 기록하지 않는다.
        queries = engine.db.query.call_count
        for allow_learning in (True, False):
            engine.evaluate("", "", "", dict(JOY=1, SAD=0, ANG=0),
                            allow_learning=allow_learning, assessment=report)
            self.assertEqual(report["learning_reason"], "no_input")
            self.assertIsNone(report["error"])
            self.assertNotIn("estimate", report)
        self.assertEqual(engine.db.query.call_count, queries)
        engine.db.upsert.assert_not_called()

    def test_emotion_comparison_changes_only_the_lookup_input_for_messages(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            emotion = load_module("emotion")
        with patch.object(emotion.EmotionEngine, "_open_chroma_client"):
            engine = emotion.EmotionEngine(encoder=Mock(max_seq_length=None))
        engine.encoder.encode.return_value.tolist.return_value = [1.0]
        engine.db.count.return_value = 1
        engine.db.query.return_value = {"distances": [[0]], "metadatas": [[{"valence": 0}]]}
        engine.LEARNING_THRESHOLD = 0
        inputs = dict(visual_summary="화면", user_message="교정", internal_thought="생각",
                      expected_emotions=dict(JOY=1, SAD=0, ANG=0),
                      retrieved_memory_context="과거 대화")
        with patch.dict(os.environ, AGI_EMOTION_VIEW="compact"):
            engine.evaluate(allow_learning=False, **inputs)
            self.assertIn("과거 대화", engine.encoder.encode.call_args.args[0])
        with patch.dict(os.environ, AGI_EMOTION_VIEW="without_retrieved"):
            engine.evaluate(allow_learning=False, **inputs)
            preview = engine.encoder.encode.call_args.args[0]
            report = {}
            engine.evaluate(**inputs, assessment=report)
            saved = engine.db.upsert.call_args.kwargs
            self.assertIn("과거 대화", saved["documents"][0])
            self.assertEqual(saved["metadatas"][0]["embedding_view"], preview)
            self.assertTrue(report["excluded_retrieved"])
            self.assertEqual(report["embedding_view"], preview)
            self.assertNotIn("과거 대화", preview)
            for cue in ("화면", "교정", "생각"):
                self.assertIn(cue, preview)
            engine.evaluate(allow_learning=False, **{**inputs, "user_message": ""})
            self.assertIn("과거 대화", engine.encoder.encode.call_args.args[0])

        with patch.dict(os.environ, AGI_EMBEDDING_VIEW="raw"):
            os.environ.pop("AGI_EMOTION_VIEW", None)
            self.assertEqual(emotion.embedding_mode(emotion=True), "blend")
            self.assertEqual(emotion.embedding_mode(), "raw")
            engine.CURRENT_VIEW_WEIGHT = 0.2
            engine.encoder.encode.return_value.tolist.return_value = [[5., 0.], [0., 5.]]
            engine.evaluate(allow_learning=False, **inputs)
            current, together = engine.encoder.encode.call_args.args[0]
            self.assertEqual(current, preview)
            self.assertIn("과거 대화", together)
            self.assertEqual(engine.db.query.call_args.kwargs["query_embeddings"], [[1., 4.]])
            report = {}
            engine.db.reset_mock()
            engine.evaluate(**inputs, assessment=report)
            engine.db.query.assert_called_once()
            engine.db.upsert.assert_called_once()
            self.assertEqual(report["current_weight"], 0.2)
            saved = engine.db.upsert.call_args.kwargs
            self.assertEqual(saved["embeddings"], [[1., 4.]])
            self.assertIn("과거 대화", saved["documents"][0])
            self.assertEqual(saved["metadatas"][0]["embedding_view"], report["embedding_view"])
            self.assertIn("20%", report["embedding_view"])
            self.assertIn("80%", report["embedding_view"])
            self.assertEqual(saved["metadatas"][0]["embedding_mode"], "blend")
            self.assertEqual(saved["metadatas"][0]["current_weight"], 0.2)
            description = emotion.EmotionQuery("함께", "blend", "따로", 0.005).description()
            self.assertIn("0.5%", description)
            self.assertIn("99.5%", description)

            for weight in (0, 1):
                engine.CURRENT_VIEW_WEIGHT = weight
                engine.encoder.encode.reset_mock()
                engine.encoder.encode.return_value.tolist.return_value = [1., 0.]
                engine.evaluate(allow_learning=False, **inputs)
                engine.encoder.encode.assert_called_once()
                chosen = engine.encoder.encode.call_args.args[0]
                self.assertIsInstance(chosen, str)
                self.assertEqual("과거 대화" in chosen, weight == 0)
                engine.evaluate(**inputs, assessment=report)
                self.assertEqual(report.get("current_weight"), 0 if weight == 0 else None)
                self.assertEqual(bool(report.get("excluded_retrieved")), weight == 1)

            engine.encoder.encode.return_value.tolist.return_value = [1., 0.]
            engine.db.reset_mock()
            engine.evaluate(**{**inputs, "user_message": "", "retrieved_memory_context": "",
                               "observation": "도구 결과"}, assessment=report)
            self.assertNotIn("current_weight", report)
            self.assertEqual(engine.db.upsert.call_args.kwargs["metadatas"][0]["embedding_mode"], "compact")

    def test_split_records_and_queries_keep_one_vector_per_event(self):
        import memory_lab

        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        encoder = Mock(max_seq_length=6)
        tokenizer = encoder.tokenizer
        tokenizer.num_special_tokens_to_add.return_value = 2

        def measure(s, *, add_special_tokens, verbose=True):
            ids = list(s) + [0, 0] * add_special_tokens
            if len(ids) > encoder.max_seq_length:
                self.assertFalse(verbose)
            return ids

        def offsets(s, *, add_special_tokens, return_offsets_mapping, verbose=True):
            self.assertFalse(verbose)
            return {"offset_mapping": [(i, i + 1) for i in range(len(s))]}

        tokenizer.encode.side_effect = measure
        tokenizer.side_effect = offsets

        def encode(texts):
            output = Mock()
            vectors = [[0., 1.] if "단위" in text else [1., 0.] for text in texts]
            output.tolist.return_value = vectors
            return output

        encoder.encode.side_effect = encode
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(encoder=encoder)
        manager.hot_storage, manager.cold_storage = Mock(), Mock()
        manager.hot_storage.count.return_value = 1
        manager.hot_storage.query.return_value = {}
        manager.cold_storage.count.return_value = 0
        docs = ["시작부분단위변경끝", "시작부분" * 3, "시작부분"]
        with patch.dict(os.environ, AGI_EMBEDDING_VIEW="split"):
            for fast in (True, False):
                tokenizer.is_fast = fast
                manager.store_memory(docs[0], "", 0)
                saved = manager.hot_storage.add.call_args.kwargs
                self.assertEqual(saved["documents"], [docs[0]])
                self.assertEqual(saved["metadatas"][0]["embedding_chunks"], 3)
                self.assertEqual(encoder.encode.call_args.args[0], ["시작부분", "단위변경", "끝"])
                self.assertEqual(len(saved["embeddings"]), 1)
                x, y = saved["embeddings"][0]
                self.assertAlmostEqual(x / y, 5 / 4)
                self.assertAlmostEqual(x * x + y * y, 1.)
                result = manager.retrieve_memory(docs[0])
                self.assertFalse(result.errors)
                self.assertEqual(manager.hot_storage.query.call_args.kwargs["query_embeddings"], [[x, y]])

            collection = Mock()
            rows = dict(ids=["A", "B", "C"], documents=docs, metadatas=[{"review_text": "교정"}, {}, {}])
            collection.get.return_value = rows
            with patch.object(memory_lab, "collections", return_value=[("cold", collection)]):
                memory_lab.reindex(encoder, apply=True)
            batch = collection.update.call_args.kwargs
            self.assertEqual(batch["ids"], rows["ids"])
            self.assertEqual(batch["metadatas"][0]["review_text"], "교정")
            self.assertEqual(batch["embeddings"], [[x, y], [1., 0.], [1., 0.]])

            # 조각 하나의 결과가 빠지면 뒤의 사건에 잘못된 벡터가 연결될 수 있습니다.
            encoder.encode.side_effect = lambda texts: encode(texts[:-1])
            with patch.object(memory_lab, "collections", return_value=[("cold", collection)]):
                with self.assertRaises(ValueError):
                    memory_lab.reindex(encoder, apply=True)
            collection.update.assert_called_once()

    def test_initial_limit_preserves_search_pool_and_deliberate_recall(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        body = Mock()
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(body_state=body, encoder=Mock(max_seq_length=None))
        manager.hot_storage, manager.cold_storage = Mock(), Mock()
        manager.cold_storage.count.return_value = 0
        manager.hot_storage.count.return_value = 12
        keys = [f"mem_{i}" for i in range(8)]
        manager.hot_storage.query.return_value = dict(
            ids=[keys], documents=[keys], metadatas=[[{} for _ in keys]], distances=[list(range(8))],
        )
        for limit, detail, expected in [(2, False, 2), (1, False, 1), (1, True, 4)]:
            manager.INITIAL_EPISODE_COUNT = limit
            found = manager.retrieve_memory("질문", detail=detail)
            self.assertEqual(found.errors, [])
            self.assertEqual(len(found.memories), expected)
            self.assertEqual({item.storage for item in found.memories}, {"hot"})
            self.assertEqual(manager.hot_storage.query.call_args.kwargs["n_results"], 8)
            body.on_memory_read.assert_called_with(expected)
        manager.hot_storage.get.return_value = {"ids": []}
        review = {"review_text": "12월부터 원", "review_evidence_id": "mem_9",
                  "embedding_mode": "split", "embedding_chunks": 3}
        original = (
            "[EPISODE] Screen observation: 표 | Context: 예전에는 천 원"
            " | Expect: next user input = none | Before user input = none"
            " | Thought: " + ("긴 기록 " * 568).strip() + " | Spoke: 부록은 그대로"
        )
        manager.hot_storage.count.return_value = 0
        manager.cold_storage.count.return_value = 1
        manager.cold_storage.query.return_value = dict(
            ids=[["mem_0"]], documents=[[original]], metadatas=[[review]], distances=[[0.1]],
        )
        for detail in (False, True):
            result = manager.retrieve_memory("가람의 단위는?", detail=detail)
            self.assertEqual(len(result.memories), 1)
            item = result.memories[0]
            text = item.text
            self.assertEqual((item.embedding_mode, item.embedding_chunks), ("split", 3))
            self.assertNotIn("split", text)
            self.assertIn("12월부터 원", text)
            self.assertIn("mem_9", text)
            self.assertNotIn("Expect:", text)
            self.assertEqual("예전에는 천 원" in text, detail)
            self.assertEqual("부록은 그대로" in text, detail)
            self.assertEqual("[Excerpt truncated]" in text, detail)
            self.assertLessEqual(len(text), manager.MAX_RETRIEVED_MEMORY_CHARS)
        manager.cold_storage.get.return_value = dict(ids=["mem_0"], documents=[original], metadatas=[review])
        archived = manager.retrieve_memory("mem_0", detail=True)
        self.assertEqual(archived.memories[0].storage, "cold")
        self.assertIn("[DISTANT/episode:", archived.memories[0].text)
        self.assertIn(original, archived.memories[0].text)
        self.assertNotIn("12월부터 원", archived.memories[0].text)
        self.assertEqual(archived.current_interpretation, "12월부터 원")

    def test_recall_seed_trace_records_existing_candidates_without_another_read(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        body = Mock()
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(body_state=body, encoder=Mock(max_seq_length=None))
        manager.hot_storage, manager.cold_storage = Mock(), Mock()
        manager.hot_storage.count.return_value = 3
        manager.cold_storage.count.return_value = 0
        manager.hot_storage.get.return_value = {
            "ids": ["mem_real", "mem_dream", "mem_empty"],
            "documents": ["실제 동물원", "상상 속 동물원", ""],
            "metadatas": [{"source": "experience"}, {"source": "dream"}, {}],
        }
        manager.trace = Mock()
        seed, ids = manager.sample_recall_seed()
        self.assertEqual(ids, ["mem_real"])
        self.assertIn("실제 동물원", seed)
        manager.hot_storage.get.assert_called_once()
        manager.hot_storage.query.assert_not_called()
        body.on_memory_read.assert_called_once_with(3, effort=manager.FLASHBACK_MEMORY_READ_EFFORT)
        kind, report = manager.trace.call_args.args
        self.assertEqual(kind, "recall_seed_candidates")
        self.assertEqual(report["selected"], ids[0])
        self.assertEqual({row["id"]: row.get("excluded") for row in report["candidates"]},
                         {"mem_real": None, "mem_dream": "dream", "mem_empty": "empty"})
        self.assertEqual(report["errors"], [])
        self.assertFalse(report["cue_embedding_ready"])
        self.assertNotIn("동물원", str(report))

    def test_recall_seed_trace_distinguishes_empty_reads_from_failed_reads(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        reports = {}
        for label, count, failure in (
            ("empty", 0, ""), ("missing_document", 1, ""), ("count", 0, "count"), ("related_empty", 2, ""),
            ("query", 2, "query"), ("get", 1, "get"), ("embedding", 2, "embedding"),
        ):
            with self.subTest(label=label), patch.object(memory.MemoryManager, "CHROMA_RETRY_BASE_DELAY", 0):
                body = Mock()
                with patch.object(memory.MemoryManager, "_open_chroma_client"):
                    manager = memory.MemoryManager(body_state=body, encoder=Mock(max_seq_length=None))
                manager.hot_storage, manager.cold_storage = Mock(), Mock()
                manager.hot_storage.count.return_value = count
                manager.cold_storage.count.return_value = 0
                manager.hot_storage.query.return_value = {}
                manager.hot_storage.get.return_value = {
                    "ids": ["mem_real"], "documents": ["실제 동물원"], "metadatas": [{"source": "experience"}],
                }
                if label == "missing_document":
                    manager.hot_storage.get.return_value["documents"] = [None]
                manager.encoder.encode.return_value.tolist.return_value = [1.0]
                if failure:
                    operation = manager.encoder.encode if failure == "embedding" else getattr(manager.hot_storage, failure)
                    operation.side_effect = OSError("read failed")
                manager.trace = Mock()
                seed, ids = manager.sample_recall_seed("동물원")
                report = manager.trace.call_args.args[1]
                reports[label] = (seed, ids, report)
                self.assertEqual(len(report["errors"]), int(bool(failure)))
                if failure:
                    expected = "Embedding:" if failure == "embedding" else f"HOT {failure}:"
                    self.assertTrue(report["errors"][0].startswith(expected))
                    self.assertLessEqual(len(report["errors"][0]), 240)
                    self.assertEqual(operation.call_count, 1 if failure == "embedding" else manager.CHROMA_RETRY_COUNT)
                self.assertEqual(report["cue_embedding_ready"], count > 1 and failure != "embedding")
                self.assertEqual(manager.encoder.encode.call_count, int(count > 1))
                if label == "missing_document":
                    self.assertEqual((seed, ids), ("", []))
                    self.assertEqual(report["candidates"], [{"id": "mem_real", "excluded": "empty"}])
                    body.on_memory_read.assert_called_once_with(1, effort=manager.FLASHBACK_MEMORY_READ_EFFORT)
                elif label in {"related_empty", "query", "embedding"}:
                    manager.hot_storage.get.assert_called_once()
                    self.assertEqual(ids, ["mem_real"])
                    body.on_memory_read.assert_called_once_with(1, effort=manager.FLASHBACK_MEMORY_READ_EFFORT)
                else:
                    self.assertEqual(ids, [])
                    body.on_memory_read.assert_called_once_with(0, effort=manager.FLASHBACK_MEMORY_READ_EFFORT)
        self.assertEqual(reports["empty"][:2], reports["count"][:2])
        self.assertEqual(reports["related_empty"][:2], reports["query"][:2])
        self.assertEqual(reports["related_empty"][2]["candidates"], reports["query"][2]["candidates"])

    def test_placeholder_in_a_correction_survives_storage_and_cleanup(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(encoder=Mock())
        manager.hot_storage, manager.cold_storage = Mock(), Mock()
        doc = "[EPISODE] Context： N/A는 ‘달１’의 결측입니다. ｜ Spoke： N/A"
        manager.store_memory(doc, "", 1.0)
        row = manager.hot_storage.add.call_args.kwargs
        self.assertEqual(row["documents"], [doc])
        manager.cold_storage.get.return_value = {"ids": [], "metadatas": []}
        manager.hot_storage.count.return_value = manager.RESTRUCTURE_BATCH_SIZE + 1
        manager.hot_storage.get.return_value = {
            "ids": [row["ids"][0], "empty"], "documents": [doc, "Context: N/A | Spoke: N/A"],
            "metadatas": [row["metadatas"][0], {}],
        }
        with patch.object(memory.random, "betavariate", return_value=0.99):
            manager.restructure_hierarchical_memory(Mock())
        self.assertEqual(manager.hot_storage.get.call_args.kwargs["offset"], 1)
        manager.hot_storage.delete.assert_called_once_with(ids=["empty"])

    def test_archive_honors_interrupt_until_storage_starts(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(encoder=Mock())
        message = ("[EPISODE] Screen observation: 화면 | Context: (달) 오늘 놀자 | Expect: none"
                   " | Thought: 내일은 어떨까 | Spoke: 그래 | Experience: 일기")
        candidates = [
            ("a", "first episode", {"time": "20261201_120000"}),
            ("b", message, {"time": "20261202_120000", "surprise": 1.0}),
        ]

        cortex = Mock()
        for empty in ("Context: N/A | Spoke: N/A", "Context： N/A ｜ Spoke： N/A"):
            with self.subTest(empty=empty):
                cortex.compress_memories.return_value = empty
                self.assertEqual(manager._archive_hot_memories(candidates, cortex), 0)
                manager.cold_storage.upsert.assert_not_called()
                manager.hot_storage.delete.assert_not_called()

        for stage in ("compress", "embed", "store"):
            with self.subTest(stage=stage):
                interrupted = False

                def finish(step, value):
                    def run(*args, **kwargs):
                        nonlocal interrupted
                        interrupted |= step == stage
                        return value
                    return run

                cortex = Mock()
                summary = "앞부분 " * 40 + "친구보다 아빠와 노는 게 좋다." + " 뒷부분" * 40
                cortex.compress_memories.side_effect = finish("compress", summary)
                manager.encoder.encode.side_effect = finish("embed", Mock())
                manager.cold_storage = Mock()
                manager.hot_storage = Mock()
                manager.cold_storage.upsert.side_effect = finish("store", None)
                digest = {}
                moved = manager._archive_hot_memories(
                    candidates, cortex, should_interrupt=lambda: interrupted, digest=digest,
                )
                self.assertTrue(interrupted)
                if stage == "store":
                    self.assertEqual(moved, 2)
                    self.assertEqual(digest["source_ids"], ["a", "b"])
                    self.assertEqual(digest["archive_text"], manager.cold_storage.upsert.call_args.kwargs["documents"][0])
                    self.assertIn(summary, digest["archive_text"])
                    prompt = cortex.compress_memories.call_args.args[0]
                    self.assertLess(prompt.index("오늘 놀자"), prompt.index("first episode"))
                    self.assertEqual(digest["archive_sources"], [
                        {"id": "b", "time": "20261202_120000", "text": message,
                         "context": "(달) 오늘 놀자", "thought": "내일은 어떨까", "response": "그래"},
                        {"id": "a", "time": "20261201_120000", "text": "first episode"},
                    ])
                    manager.hot_storage.delete.assert_called_once_with(ids=["a", "b"])
                else:
                    self.assertEqual(moved, 0)
                    self.assertEqual(digest, {})
                    manager.cold_storage.upsert.assert_not_called()
                    manager.hot_storage.delete.assert_not_called()

    def test_archive_skips_ambiguous_units_without_blocking_other_records(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(encoder=Mock())
        manager.hot_storage, manager.cold_storage = Mock(), Mock()
        cortex = Mock()
        cortex.compress_memories.return_value = "기준액은 1원으로 신고했다."
        documents = ["기준액은 1億원이다.", "(달１) 신고 단위는 원이다."]
        rows = [("a", documents[0], {}), ("b", documents[1], {})]
        digest = {}
        self.assertEqual(manager._archive_hot_memories(rows, cortex, digest=digest), 1)
        self.assertEqual(digest, {"id": "b", "source_ids": ["b"], "archive_text": documents[1]})
        manager.hot_storage.delete.assert_called_once_with(ids=["b"])
        self.assertEqual(manager.cold_storage.upsert.call_args.kwargs["documents"], documents[1:])
        # 사본에서 두 기록을 직접 지정했다면 한쪽만 빠진 채로 요약하지 않는다.
        summary, _, _ = manager._consolidate_memories(documents, [{}, {}], cortex, source_ids=["a", "b"])
        self.assertFalse(summary)
        cortex.compress_memories.assert_not_called()

    def test_archive_keeps_record_times_and_resumes_only_the_interrupted_move(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(encoder=Mock())
        manager.CHROMA_RETRY_BASE_DELAY = 0
        rows = [
            ("a", "가람은 천 원", {"time": "20261201_120000", "source_ids": '["earlier"]'}),
            ("b", "가람은 오늘부터 원", {"time": "20261202_120000"}),
        ]
        cortex = Mock()
        cortex.compress_memories.return_value = "단위 변경"
        manager.hot_storage.delete.side_effect = OSError("interrupted")
        digest = {}
        with self.assertRaises(OSError):
            manager._archive_hot_memories(rows, cortex, digest=digest)
        self.assertEqual(digest, {})
        prompt = cortex.compress_memories.call_args.args[0]
        for _, _, metadata in rows:
            self.assertIn(metadata["time"], prompt)
        archive = manager.cold_storage.upsert.call_args.kwargs
        self.assertTrue(archive["metadatas"][0]["move_pending"])
        manager.hot_storage.delete.reset_mock(side_effect=True)
        manager.hot_storage.count.return_value = 0
        manager.cold_storage.get.return_value = {**archive, "documents": ["Context: N/A | Spoke: N/A"]}
        with self.assertRaisesRegex(ValueError, "장기기억 본문"):
            manager.restructure_hierarchical_memory(cortex)
        manager.hot_storage.delete.assert_not_called()
        manager.cold_storage.get.return_value = archive
        digest = {}
        self.assertEqual(manager.restructure_hierarchical_memory(cortex, digest=digest), 2)
        self.assertTrue(digest["resumed"])
        self.assertEqual(digest["source_ids"], ["a", "b"])
        self.assertEqual(digest["id"], archive["ids"][0])
        self.assertIn("단위 변경", digest["archive_text"])
        self.assertEqual(digest["archive_period"], ["20261201_120000", "20261202_120000"])
        self.assertNotIn("archive_sources", digest)
        manager.hot_storage.delete.assert_called_once_with(ids=["a", "b"])
        cortex.compress_memories.assert_called_once()

    def test_recollection_update_keeps_archived_document_and_metadata(self):
        with patch.dict(sys.modules, {"chromadb": Mock(), "sentence_transformers": Mock()}):
            memory = load_module("memory")
        with patch.object(memory.MemoryManager, "_open_chroma_client"):
            manager = memory.MemoryManager(encoder=Mock())

        original = "과거의 경험 기록 " * 100 + "끝"
        metadata = {"time": "20260501_120000", "source": "experience", "kind": "episode",
                    "arousal": 0.6, "valence": -0.4, "source_ids": "[]"}
        stored = dict(metadata)
        cold = manager.cold_storage
        cold.count.return_value = 1
        cold.query.return_value = {
            "ids": [["mem_old"]], "documents": [[original]], "metadatas": [[stored]], "distances": [[0.1]],
        }
        manager._recent_review_evidence = Mock(return_value=[("20261205_120000", "mem_new", "새 경험", [0.1])])

        def update(**kwargs):
            self.assertEqual(set(kwargs), {"ids", "metadatas"})
            self.assertEqual(kwargs["ids"], ["mem_old"])
            stored.update(kwargs["metadatas"][0])

        cold.update.side_effect = update
        cold.get.side_effect = lambda **kwargs: {"ids": ["mem_old"], "metadatas": [dict(stored)]}
        cortex = Mock()
        cortex.compress_memories.return_value = "짧은 회상"
        first = manager.review_cold_memory(cortex, "current")
        self.assertEqual(first["status"], "changed")
        self.assertEqual(first["original_text"], original)
        self.assertEqual(first["original_time"], metadata["time"])
        self.assertEqual(first["review_input"], cortex.compress_memories.call_args.args[0])
        self.assertEqual(first["evidence_excerpt"], "새 경험")
        self.assertEqual(first["evidence_time"], "20261205_120000")
        self.assertIn(metadata["time"], cortex.compress_memories.call_args.args[0])
        self.assertEqual(stored["review_text"], "짧은 회상")
        self.assertEqual(stored["review_evidence_id"], "mem_new")
        self.assertEqual(stored["review_evidence_excerpt"], "새 경험")
        self.assertEqual({key: stored[key] for key in metadata}, metadata)
        cold.delete.assert_not_called()
        cold.upsert.assert_not_called()

        # 유지하면 활동 기록에도 실제 남은 표현이 보입니다.
        manager._recent_review_evidence.return_value = [("20261205_123000", "mem_next", "별개 경험", [0.1])]
        cortex.compress_memories.return_value = "UNCHANGED"
        record = manager.review_cold_memory(cortex, "current")
        self.assertEqual(record["status"], "unchanged")
        self.assertEqual(record["review"], "짧은 회상")
        self.assertEqual(record["evidence_id"], "mem_next")
        self.assertEqual(record["review_evidence_id"], "mem_new")
        self.assertEqual(record["evidence_excerpt"], "별개 경험")
        self.assertEqual(record["review_evidence_excerpt"], "새 경험")
        self.assertEqual(first["evidence_excerpt"], "새 경험")
        self.assertEqual(stored["review_evidence_id"], "mem_new")

        # 출력 한도보다 긴 원문도 다시 베껴 쓰지 않고 이전 해석만 제거합니다.
        manager._recent_review_evidence.return_value = [("20261205_130000", "mem_later", "후속 경험", [0.1])]
        cortex.compress_memories.return_value = "USE_ORIGINAL"
        restored = manager.review_cold_memory(cortex, "current")
        self.assertEqual(restored["status"], "changed")
        self.assertEqual(restored["original_text"], original)
        self.assertEqual(restored["review"], "")
        self.assertEqual(restored["review_evidence_excerpt"], "")
        self.assertEqual(stored["review_text"], "")
        self.assertEqual(stored["review_evidence_id"], "")
        self.assertEqual({key: stored[key] for key in metadata}, metadata)
        cold.delete.assert_not_called()
        cold.upsert.assert_not_called()

    def test_main_processes_input_before_eof(self):
        stubs = {}
        for name, symbols in {
            "emotion": ("EmotionEngine",),
            "memory": ("FactNotepad", "MemoryManager", "MemoryRetrieval", "RetrievedMemory"),
            "perception": ("VisualObserver",),
            "reasoning": ("ReasoningEngine", "Stimulus"),
        }.items():
            stubs[name] = types.ModuleType(name)
            for symbol in symbols:
                setattr(stubs[name], symbol, Mock())
        stubs["perception"].VisualObserver.UNAVAILABLE_SUMMARIES = ()
        with patch.dict(sys.modules, stubs):
            app = load_module("main")

        ui = Mock()
        ui.requested_settings.return_value = None
        ui.requested_model.return_value = None
        ui.get_and_clear.side_effect = ["마지막 입력", None]
        with (
            patch.dict("os.environ", {"AGI_ACTIVITY_LOG": "off"}),
            patch.object(app.RuntimeState, "load", return_value=app.RuntimeState()),
            patch.object(app, "_load_recent_context"),
            patch.object(app, "_run_reasoning_cycle") as dispatch,
            patch.object(app, "_write_runtime_state") as save_state,
            patch.object(sys, "stdout", io.StringIO()),
        ):
            app.main_loop(interval_sec=0, ui=ui)
        dispatch.assert_called_once()
        self.assertEqual(app.Stimulus.call_args.args[1], "마지막 입력")
        ui.wait.assert_called_once_with(0)
        self.assertEqual(save_state.call_count, 2)
        ui.close.assert_called_once()

    def test_engines_share_only_the_encoder_and_keep_separate_databases(self):
        chroma = types.ModuleType("chromadb")
        transformers = types.ModuleType("sentence_transformers")
        transformers.SentenceTransformer = Mock(side_effect=AssertionError("Unexpected model load"))
        with patch.dict(sys.modules, {"chromadb": chroma, "sentence_transformers": transformers}):
            emotion = load_module("emotion")
            memory = load_module("memory")

        encoder = object()
        emotion_client, memory_client = Mock(), Mock()
        emotion_client.get_or_create_collection.return_value.count.return_value = 1
        with (
            patch.object(emotion, "load_embedding_model", return_value=encoder) as load,
            patch.object(memory, "load_embedding_model", side_effect=AssertionError("Duplicate model load")),
            patch.object(emotion.EmotionEngine, "_open_chroma_client", return_value=emotion_client),
            patch.object(memory.MemoryManager, "_open_chroma_client", return_value=memory_client),
        ):
            emotion_engine = emotion.EmotionEngine()
            memory_manager = memory.MemoryManager(encoder=emotion_engine.encoder)
        load.assert_called_once()
        self.assertIs(emotion_engine.encoder, encoder)
        self.assertIs(memory_manager.encoder, encoder)
        self.assertIsNot(emotion_engine.client, memory_manager.client)

    def test_vision_keeps_streams_visible_and_falls_back_after_loading_failure(self):
        vision = types.ModuleType("mlx_vlm")
        pil = types.ModuleType("PIL")
        pil.Image = Mock()
        output, errors = io.StringIO(), io.StringIO()
        model = object()
        processor = Mock()
        processor.apply_chat_template.return_value = "assistant"

        def load(path):
            self.assertEqual(path, "/cached/vision")
            self.assertIs(sys.stdout, output)
            self.assertIs(sys.stderr, errors)
            print("loading warning", file=sys.stderr)
            return model, processor

        def generate(*args, **kwargs):
            self.assertIs(sys.stdout, output)
            self.assertIs(sys.stderr, errors)
            self.assertFalse(kwargs["verbose"])
            print("inference warning", file=sys.stderr)
            return types.SimpleNamespace(text="화면 요약")

        vision.load, vision.generate = load, generate
        with (
            patch.dict(sys.modules, {
                "mss": types.ModuleType("mss"),
                "pyautogui": types.ModuleType("pyautogui"),
                "PIL": pil,
                "mlx_vlm": vision,
            }),
            patch.object(sys, "stdout", output),
            patch.object(sys, "stderr", errors),
        ):
            perception = load_module("perception")
            with patch.object(perception, "resolve_visual_model_path", return_value="/cached/vision") as resolve:
                eye = perception.VisualObserver(enabled=False)
                self.assertEqual(eye.generate_summary(["unused.jpg"]), "")
                resolve.assert_not_called()
                eye.enable()
                self.assertEqual(eye.generate_summary(["unused.jpg"]), "화면 요약")
                resolve.assert_called_once()
                with (
                    patch.object(vision, "load", side_effect=ImportError("MLX unavailable")),
                    patch.object(perception.VisualObserver, "_get_screen_text", return_value=["화면 글자"]),
                ):
                    fallback = perception.VisualObserver()
                    with self.assertLogs("baby", level="WARNING") as messages:
                        self.assertIn("[OCR fallback]", fallback.generate_summary(["unused.jpg"]))
                    eye.set_ocr_only(True)
                    self.assertIsNone(eye.model)
                    self.assertTrue(eye.enabled)
                    self.assertIn("[OCR]", eye.generate_summary(["unused.jpg"]))
                self.assertFalse(fallback.available)
        self.assertIn("loading warning", errors.getvalue())
        self.assertIn("inference warning", errors.getvalue())
        self.assertIn("MLX unavailable", messages.output[0])


if __name__ == "__main__":
    unittest.main()
