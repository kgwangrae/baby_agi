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
                    self.assertEqual((p.screen_on, p.screen_off, p.kind), (*pair, "apple"))
        with patch("platform.system", return_value="Windows"):
            cards = "0, RTX 5070, 12227, GPU-a\n1, RTX 5090, 32607, GPU-b"
            with patch.object(profiles, "_read", return_value=cards):
                for visible, pair in [("0", (7, 14)), ("1,0", (14, 32)), ("GPU-b", (14, 32)), ("-1", (7, 7))]:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                    p = profiles.detect()
                    self.assertEqual((p.screen_on, p.screen_off), pair)
                    # 추천 목록은 VRAM 크기와 상관없이 보이고, 고른 카드가 없으면 기본 모델만 남는다.
                    self.assertEqual(p.kind, "" if visible == "-1" else "nvidia")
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

    def test_choices_follow_the_screen_state_and_an_empty_choice_returns_to_the_original_policy(self):
        on, off = "baby-small:latest", "baby-large:latest"
        with patch.object(profiles, "detect", return_value=profiles.Profile("Mac", 7, 14)), \
                patch.object(profiles, "installed_models", return_value={profiles.MODELS[7].lower()}), \
                patch.object(profiles, "capabilities", return_value={"completion"}), \
                patch.object(profiles, "release") as release:
            for fixed in ("pinned", None):
                engine = ReasoningEngine(fixed)
                note = engine.select_model(False, choices={"on": on, "off": off})
                self.assertEqual(engine.model_name, off)
                self.assertIn("켜면 " + on, note)
                self.assertFalse(engine.automatic_model)
                engine._model_used = True
                engine.select_model(True)
                self.assertEqual(engine.model_name, on)
                release.assert_called_with("http://localhost:11434", off)
                engine._model_used = True
                # 켤 때만 기본으로 돌려도 끌 때 고른 모델과 그 안내는 남는다.
                note = engine.select_model(True, choices={"off": off})
                self.assertEqual(engine.model_name, fixed or profiles.MODELS[7])
                self.assertIn("끄면 " + off, note)
                self.assertNotIn("미설치", engine.model_label)
                release.assert_called_with("http://localhost:11434", on)

    def test_chosen_thinking_model_is_asked_not_to_think_and_a_removed_choice_falls_back(self):
        sent = []
        summary = "고른 모델로 앞의 대화를 요약했다."

        def respond(request, data=None, timeout=None):
            body = json.loads(data or request.data)
            sent.append(body)
            answer = json.dumps({"response": "확인했어요.", "expect": {"JOY": 0.3, "SAD": 0, "ANG": 0}})
            content = answer if body.get("format") == "json" else summary
            return io.BytesIO(json.dumps({"done": True, "message": {"content": content}}).encode("utf-8"))

        def ask(engine):
            with patch("urllib.request.urlopen", side_effect=respond):
                self.assertEqual(engine.process("", "", [], "질문", "").status, "ok")
                self.assertEqual(engine.compress_memories("메모"), summary)

        with patch.object(profiles, "detect", return_value=profiles.Profile("PC", 7, 14)), \
                patch.object(profiles, "installed_models", return_value={profiles.MODELS[7].lower()}), \
                patch.object(profiles, "capabilities",
                             side_effect=[{"completion", "thinking"}, LookupError("thinker")]), \
                patch.object(profiles, "release"):
            engine = ReasoningEngine()
            engine.select_model(True, choices={"on": "thinker:latest"})
            ask(engine)
            note = engine.select_model(True)
            self.assertEqual(engine.model_name, profiles.MODELS[7])
            self.assertIn("선택한 모델 없음", engine.model_label)
            self.assertIn("thinker:latest", note)
            self.assertTrue(engine.automatic_model)
            ask(engine)
        self.assertEqual([body["model"] for body in sent], ["thinker:latest"] * 2 + [profiles.MODELS[7]] * 2)
        self.assertEqual([body.get("think") for body in sent], [False, False, None, None])

    def test_catalog_separates_screen_states_and_limits_downloads_to_recommended_tags(self):
        pc = profiles.Profile("RTX 5070 · VRAM 12GB", 7, 14, "nvidia")
        exaone, e4b = (item.tag for item in profiles.CHOICES["nvidia"]["on"][1:])
        moe = profiles.CHOICES["nvidia"]["off"][1].tag
        # 설치 목록의 표기가 달라도 같은 모델로 보고, 로컬 GGUF가 아닌 항목은 선택지에 넣지 않는다.
        listed = {profiles.MODELS[7]: True, exaone.upper(): True, "baby-x:latest": True, "cloud:latest": False}
        slots = profiles.catalog(pc, listed)["slots"]
        on = {item["tag"]: item for item in slots["on"]["recommended"]}
        self.assertEqual([item["name"] for item in slots["on"]["recommended"][:3]], ["", exaone.upper(), e4b])
        self.assertEqual((on[exaone]["installed"], on[exaone]["download"]), (True, False))
        self.assertEqual((on[e4b]["installed"], on[e4b]["download"], on[e4b]["gb"]), (False, True, 6.6))
        self.assertEqual((on[moe]["blocked"], on[moe]["download"]), ("화면 관찰을 끄고 사용", False))
        self.assertEqual([item["name"] for item in slots["on"]["installed"]], ["baby-x:latest"])
        default, first_moe = slots["off"]["recommended"][:2]
        # 없는 기본 모델은 더 작은 설치본으로 대신하므로 선택만으로 받지 않는다.
        self.assertEqual((default["label"], default["installed"], default["download"]),
                         ("Qwen2.5 14B · 기본", False, False))
        self.assertEqual((first_moe["tag"], first_moe["download"], first_moe["blocked"]), (moe, True, ""))
        self.assertEqual([item["label"] for item in slots["off"]["installed"]],
                         ["EXAONE 3.5 7.8B", "baby-x:latest", "Qwen2.5 7B"])
        with self.assertRaisesRegex(ValueError, "끌 때"):
            profiles.choice_target(pc, "on", moe)
        self.assertEqual(profiles.choice_target(pc, "off", moe.upper()), (moe, True))
        self.assertEqual(profiles.choice_target(pc, "on", "baby-x:latest"), ("baby-x:latest", False))
        plain = profiles.Profile("장비 미확인", 7, 7)
        self.assertEqual(len(profiles.catalog(plain, listed)["slots"]["on"]["recommended"]), 1)
        self.assertEqual(profiles.choice_target(plain, "off", moe), (moe, False))
        with patch.object(profiles, "detect", return_value=pc):
            self.assertEqual(profiles.preparation_targets(["off"])[1], [profiles.MODELS[14]])

    def test_one_list_per_device_kind_marks_the_default_of_each_memory_size(self):
        def shown(profile, slot):
            return [(item["label"], item["name"] == "", bool(item["blocked"]), item["note"])
                    for item in profiles.catalog(profile, {})["slots"][slot]["recommended"]]

        note = "통합 메모리 36GB 이상에서 권장"
        small = [("EXAONE 3.5 7.8B", False, False, ""), ("Gemma 4 E4B", False, False, "")]
        middle = [("Gemma 4 12B", False, False, ""), ("Qwen3 14B", False, False, "")]
        laptop = profiles.Profile("Apple M4 Pro · 통합 메모리 24GB", 7, 14, "apple")
        self.assertEqual(shown(laptop, "on"), [
            ("Qwen2.5 7B · 기본", True, False, ""), *small, ("Qwen2.5 32B", False, False, note)])
        self.assertEqual(shown(laptop, "off"), [
            ("Qwen2.5 14B · 기본", True, False, ""), *middle, ("Qwen2.5 32B", False, False, note)])
        # 기본 모델이 목록에 없으면 맨 위에 더하고, 목록 안에 있으면 제자리에서 안내 없이 기본으로 둔다.
        self.assertEqual(shown(profiles.Profile("Mac 32GB", 14, 14, "apple"), "on"), [
            ("Qwen2.5 14B · 기본", True, False, ""), ("Qwen2.5 7B", False, False, ""), *small,
            ("Qwen2.5 32B", False, False, note)])
        studio = profiles.Profile("Mac Studio 128GB", 32, 32, "apple")
        self.assertEqual(shown(studio, "off"), [
            ("Qwen2.5 14B", False, False, ""), *middle, ("Qwen2.5 32B · 기본", True, False, "")])
        self.assertEqual(profiles.choice_target(studio, "on", profiles.MODELS[7].upper()), (profiles.MODELS[7], True))
        moe = [("Gemma 4 26B-A4B (MoE)", False, True, ""), ("Qwen3 30B-A3B (MoE)", False, True, "")]
        card = profiles.Profile("RTX 5090 · VRAM 32GB", 14, 32, "nvidia")
        self.assertEqual(shown(card, "on"), [
            ("Qwen2.5 14B · 기본", True, False, ""), ("Qwen2.5 7B", False, False, ""), *small, *moe])
        self.assertEqual([item[0] for item in shown(card, "off")], [
            "Qwen2.5 32B · 기본", "Qwen2.5 14B", "Gemma 4 26B-A4B (MoE)", "Qwen3 30B-A3B (MoE)"])

    def test_show_reports_capabilities_and_distinguishes_a_missing_model(self):
        import urllib.error

        with patch("urllib.request.urlopen", return_value=io.StringIO('{"capabilities":["completion","thinking"]}')) as call:
            self.assertEqual(profiles.capabilities("http://localhost", "custom"), {"completion", "thinking"})
            self.assertEqual(json.loads(call.call_args.args[0].data), {"model": "custom"})
        missing = urllib.error.HTTPError("http://localhost/api/show", 404, "Not Found", None, None)
        with patch("urllib.request.urlopen", side_effect=missing), self.assertRaises(LookupError):
            profiles.capabilities("http://localhost", "custom")
        with patch("urllib.request.urlopen", side_effect=TimeoutError), self.assertRaises(OSError):
            profiles.capabilities("http://localhost", "custom")

    def test_exit_releases_used_gguf_but_keeps_small_and_pinned_models(self):
        with patch.object(profiles, "detect", return_value=profiles.Profile("Mac", 7, 14)), \
                patch.object(profiles, "capabilities", return_value=set()), \
                patch.object(profiles, "release") as release:
            engine = ReasoningEngine("pinned")
            engine.select_model(False, choices={"off": "baby-large:latest"})
            engine.release_model(exiting=True)
            release.assert_not_called()
            engine._model_used = True
            engine.release_model(exiting=True)
            engine.release_model(exiting=True)
            release.assert_called_once_with("http://localhost:11434", "baby-large:latest")
            release.reset_mock()
            engine.select_model(False, choices={"off": "pinned:latest"})
            engine._model_used = True
            engine.select_model(False, choices={"off": profiles.MODELS[7].lower()})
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
