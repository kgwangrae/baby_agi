import io
import json
import os
import sys
import unittest
from unittest.mock import Mock, patch

import model_profiles as profiles
from perception import VisualObserver
from reasoning import ReasoningEngine


class ModelProfileTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, AGI_OLLAMA_MODEL="", AGI_OLLAMA_CHAT_URL=profiles.CHAT_URL,
                                    CUDA_VISIBLE_DEVICES="0"))

    def test_memory_limits_for_apple_and_visible_gpu(self):
        with patch("platform.system", return_value="Darwin"):
            for gb, pair in [(16, (7, 7)), (24, (7, 14)), (32, (14, 14)), (36, (14, 32)), (48, (32, 32)), (64, (32, 32))]:
                with patch.object(profiles, "_read", side_effect=["Apple M4 Pro", str(gb << 30)]):
                    p = profiles.detect()
                    self.assertEqual((p.screen_on, p.screen_off), pair)
        with patch("platform.system", return_value="Windows"):
            cards = "0, RTX 5070, 12227, GPU-a\n1, RTX 5090, 32607, GPU-b"
            with patch.object(profiles, "_read", return_value=cards):
                for visible, pair in [("0", (7, 14)), ("1,0", (14, 32)), ("GPU-b", (14, 32)), ("-1", (7, 7))]:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                    p = profiles.detect()
                    self.assertEqual((p.screen_on, p.screen_off), pair)
            with patch.object(profiles, "_read", side_effect=FileNotFoundError):
                self.assertEqual(profiles.detect().screen_off, 7)

    def test_only_installed_sizes_within_limit_and_no_automatic_pull(self):
        p = profiles.Profile("test", 14, 32)
        tags = {"models": [{"name": profiles.MODELS[7].lower()}, {"model": profiles.MODELS[32]}]}
        with patch("urllib.request.urlopen", return_value=io.StringIO(json.dumps(tags))):
            model, label, note = profiles.select(p, True, "http://localhost")
            self.assertEqual(model, profiles.MODELS[7])
            self.assertIn("7B", label)
            self.assertIn("14B 미설치", label)
            self.assertIn("끄면 32B", note)
            self.assertIn("14B 설치 필요", note)
        with patch("urllib.request.urlopen", return_value=io.StringIO(json.dumps({"models": tags["models"][1:]}))):
            model, label, note = profiles.select(p, True, "http://localhost")
            self.assertEqual(model, profiles.MODELS[14])
            self.assertIn("설치 필요", label)
        with patch("urllib.request.urlopen", side_effect=TimeoutError):
            self.assertEqual(profiles.select(p, False, "http://localhost")[0], profiles.MODELS[7])
            for eyes, expected in [(False, 32), (True, 7)]:
                name, label, _ = profiles.select(p, eyes, "http://localhost", current=profiles.MODELS[32])
                self.assertEqual(name, profiles.MODELS[expected])
                self.assertIn("설치 확인 실패", label)

    def test_pinned_and_remote_do_not_manage_server_models(self):
        with patch("urllib.request.urlopen") as request, patch.object(
            profiles, "detect", return_value=profiles.Profile("Mac", 7, 14)
        ) as detect:
            for engine, name in [(ReasoningEngine("custom"), "custom"),
                                 (ReasoningEngine(ollama_chat_url="https://example.org/api/chat"), profiles.MODELS[7])]:
                engine.select_model(False)
                self.assertFalse(engine.automatic_model)
                if name == "custom":
                    self.assertIn("고정 (기본 14B)", engine.model_label)
                engine.select_model(True)
                self.assertEqual(engine.model_name, name)
                engine._model_used = True
                engine.release_model()
            detect.assert_called_once()
            request.assert_not_called()

    def test_runtime_snapshot_keeps_reported_context_and_lookup_failures_distinct(self):
        entry = {"name": "custom:latest", "context_length": 8192, "digest": "abc", "size_vram": 123}
        for payload, status in (({"models": [entry]}, "loaded"), ({"models": []}, "not_loaded"), ({}, "error")):
            with self.subTest(status=status), patch(
                "urllib.request.urlopen", return_value=io.StringIO(json.dumps(payload))
            ) as request:
                value = profiles.runtime_snapshot(profiles.CHAT_URL, "custom")
                self.assertEqual(value["status"], status)
                request.assert_called_once_with("http://localhost:11434/api/ps", timeout=1)
                if status == "loaded":
                    self.assertEqual(value["context_length"], 8192)
                    self.assertEqual(value["digest"], "abc")
        with patch("urllib.request.urlopen", side_effect=TimeoutError("fixture")):
            self.assertEqual(profiles.runtime_snapshot(profiles.CHAT_URL, "custom")["status"], "error")
        with patch("urllib.request.urlopen") as request:
            value = profiles.runtime_snapshot("https://example.org/api/chat", "custom")
            self.assertEqual(value["status"], "external_server")
            request.assert_not_called()

    def test_switch_affects_both_chat_and_summary_and_releases_used_model(self):
        sent = []
        summary = "화면을 다시 켠 뒤 앞의 대화를 요약했다."
        installed = [profiles.MODELS[7]]

        def respond(request, data=None, timeout=None):
            if isinstance(request, str):
                self.assertTrue(request.endswith("/api/tags"))
                payload = {"models": [{"name": name} for name in installed]}
            else:
                body = json.loads(data or request.data)
                sent.append((request.full_url, body))
                if request.full_url.endswith("/api/generate"):
                    payload = {"done": True}
                else:
                    answer = json.dumps({"response": "확인했어요.", "expect": {"JOY": 0.3, "SAD": 0, "ANG": 0}})
                    content = answer if body.get("format") == "json" else summary
                    payload = {"done": True, "message": {"content": content}}
            return io.BytesIO(json.dumps(payload).encode("utf-8"))

        with patch.object(profiles, "detect", return_value=profiles.Profile("Mac", 7, 14)), \
                patch("urllib.request.urlopen", side_effect=respond):
            engine = ReasoningEngine()
            notice = engine.select_model(False)
            self.assertEqual(engine.model_name, profiles.MODELS[7])
            self.assertIn("14B 미설치", engine.model_label)
            self.assertIn("14B 설치 필요", notice)
            installed.append(profiles.MODELS[14])
            engine.select_model(False)
            result = engine.process("", "", [], "질문", "")
            self.assertEqual(result.status, "ok", result.error)
            self.assertEqual(result.response_text, "확인했어요.")
            engine.select_model(True)
            self.assertEqual(engine.compress_memories("메모"), summary)
        self.assertEqual([v["model"] for _, v in sent], [profiles.MODELS[i] for i in (14, 14, 7)])
        self.assertTrue(sent[1][0].endswith("/api/generate"))
        self.assertEqual(sent[1][1]["keep_alive"], 0)

    def test_local_choice_survives_screen_switch_and_can_return_to_original_policy(self):
        tag = "baby-test:latest"
        with patch.object(profiles, "detect", return_value=profiles.Profile("Mac", 7, 14)), \
                patch.object(profiles, "installed_models", return_value={profiles.MODELS[7].lower()}), \
                patch.object(profiles, "release") as release:
            for fixed in ("pinned", None):
                engine = ReasoningEngine(fixed)
                engine.select_model(False, choice=tag)
                engine.select_model(True)
                self.assertEqual(engine.model_name, tag)
                self.assertFalse(engine.automatic_model)
                engine._model_used = True
                engine.select_model(True, choice="")
                self.assertEqual(engine.model_name, fixed or profiles.MODELS[7])
                release.assert_called_with("http://localhost:11434", tag)

    def test_exit_releases_used_gguf_but_keeps_small_and_pinned_models(self):
        with patch.object(profiles, "detect", return_value=profiles.Profile("Mac", 7, 14)), \
                patch.object(profiles, "release") as release:
            engine = ReasoningEngine("pinned")
            engine.select_model(False, choice="baby-large:latest")
            engine.release_model(exiting=True)
            release.assert_not_called()
            engine._model_used = True
            engine.release_model(exiting=True)
            engine.release_model(exiting=True)
            release.assert_called_once_with("http://localhost:11434", "baby-large:latest")
            release.reset_mock()
            engine.select_model(False, choice="pinned:latest")
            engine._model_used = True
            engine.select_model(False, choice=profiles.MODELS[7].lower())
            engine._model_used = True
            engine.release_model(exiting=True)
            release.assert_not_called()

    def test_prepare_skips_installed_tags_and_recognizes_untagged_pins(self):
        os.environ["AGI_OLLAMA_MODEL"] = "custom"
        with patch("urllib.request.urlopen", return_value=io.StringIO('{"models":[{"name":"custom:latest"}]}')):
            self.assertEqual(profiles.missing_models()[1], [])
        with patch("urllib.request.urlopen", return_value=io.StringIO('{"models":{}}')):
            with self.assertRaisesRegex(ValueError, "설치 목록"):
                profiles.missing_models()
        os.environ["AGI_OLLAMA_CHAT_URL"] = "https://example.org/api/chat"
        with patch("urllib.request.urlopen") as request, self.assertRaisesRegex(ValueError, "별도"):
            profiles.missing_models()
        request.assert_not_called()

    def test_pull_requires_completion_and_reports_file_progress(self):
        def respond(request, timeout):
            self.assertTrue(request.full_url.endswith("/api/pull"))
            self.assertEqual(json.loads(request.data), {"model": "custom", "stream": True})
            return io.BytesIO(b'{"status":"pulling","total":4,"completed":1}\n{"status":"success"}\n')

        progress = Mock()
        with patch("urllib.request.urlopen", side_effect=respond):
            profiles.pull_model("http://localhost", "custom", progress, lambda: False)
        progress.assert_called_once_with("custom · 파일 다운로드 25%")
        for raw, message in [(b'{"status":"pulling"}', "연결"), (b'{"error":"disk full"}', "disk full")]:
            with patch("urllib.request.urlopen", return_value=io.BytesIO(raw)), self.assertRaisesRegex(ValueError, message):
                profiles.pull_model("http://localhost", "custom", progress, lambda: False)

    def test_prepare_pulls_each_requested_size_once(self):
        with patch.object(profiles, "detect", return_value=profiles.Profile("Studio", 32, 32)), \
                patch("subprocess.run") as run:
            profiles.prepare()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ["ollama", "pull", profiles.MODELS[32]])

    def test_screen_off_releases_vision_and_next_observation_can_reload_it(self):
        eye = VisualObserver()
        core, vlm = Mock(), Mock()
        vlm.load.side_effect = [(object(), object()), (object(), object())]
        with patch.dict(sys.modules, {"mlx": Mock(core=core), "mlx.core": core, "mlx_vlm": vlm}), \
                patch("perception.resolve_visual_model_path", return_value="/cached"):
            eye._load_model()
            original = eye.model
            eye.disable()
            self.assertIsNone(eye.model)
            self.assertIsNone(eye.processor)
            core.clear_cache.assert_called_once()
            eye.enable()
            self.assertIsNone(eye.model)
            eye._load_model()
            self.assertIsNot(eye.model, original)
