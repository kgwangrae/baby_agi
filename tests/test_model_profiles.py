from contextlib import chdir
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

import model_profiles as profiles
from body import BodyState
from perception import VisualObserver
from playroom import Playroom
from reasoning import ReasoningEngine, Stimulus


class ModelProfileTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, AGI_OLLAMA_MODEL="", AGI_OLLAMA_CHAT_URL=profiles.CHAT_URL,
                                    CUDA_VISIBLE_DEVICES="0"))

    def test_memory_limits_for_apple_and_visible_gpu(self):
        with patch("platform.system", return_value="Darwin"):
            for gb, pair in [(16, (7, 7)), (24, (7, 14)), (32, (14, 14)), (36, (14, 32)), (48, (32, 32)), (64, (32, 32))]:
                with patch.object(profiles, "_read", side_effect=["Apple M4 Pro", str(gb << 30)]):
                    p = profiles.detect()
                    self.assertEqual((p.vlm_on, p.vlm_off, p.kind), (*pair, "apple"))
        with patch("platform.system", return_value="Windows"):
            cards = "0, RTX 5070, 12227, GPU-a\n1, RTX 5090, 32607, GPU-b"
            with patch.object(profiles, "_read", return_value=cards):
                for visible, pair in [("0", (7, 14)), ("1,0", (14, 32)), ("GPU-b", (14, 32)), ("-1", (7, 7))]:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                    p = profiles.detect()
                    self.assertEqual((p.vlm_on, p.vlm_off), pair)
                    # 추천 목록은 VRAM 크기와 상관없이 보이고, 고른 카드가 없으면 기본 모델만 남는다.
                    self.assertEqual(p.kind, "" if visible == "-1" else "nvidia")
            with patch.object(profiles, "_read", side_effect=FileNotFoundError):
                self.assertEqual(profiles.detect().vlm_off, 7)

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
            for vlm_enabled, expected in [(False, 32), (True, 7)]:
                name, label, _ = profiles.select(p, vlm_enabled, "http://localhost", current=profiles.MODELS[32])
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
        summary = "시각 모델을 다시 켠 뒤 앞의 대화를 요약했다."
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
                    answer = json.dumps({"thought": "확인 결과를 전하자", "response": "확인했어요.", "expect": {"JOY": 0.3, "SAD": 0, "ANG": 0}})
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
            result = engine.process("", Stimulus("user", "질문"), [])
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
            answer = json.dumps({"thought": "확인 결과를 전하자", "response": "확인했어요.", "expect": {"JOY": 0.3, "SAD": 0, "ANG": 0}})
            content = answer if body.get("format") == "json" else summary
            return io.BytesIO(json.dumps({"done": True, "message": {"content": content}}).encode("utf-8"))

        def ask(engine):
            with patch("urllib.request.urlopen", side_effect=respond):
                self.assertEqual(engine.process("", Stimulus("user", "질문"), []).status, "ok")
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
            self.assertIn("선택한 모델 미설치", engine.model_label)
            self.assertIn("기본 설정", note)
            self.assertTrue(engine.automatic_model)
            ask(engine)
        self.assertEqual([body["model"] for body in sent], ["thinker:latest"] * 2 + [profiles.MODELS[7]] * 2)
        self.assertEqual([body.get("think") for body in sent], [False, False, None, None])

    def test_catalog_limits_downloads_to_known_tags_and_keeps_local_names(self):
        pc = profiles.Profile("RTX 5070 · VRAM 12GB", 7, 14, "nvidia")
        exaone = "exaone3.5:7.8b-instruct-q4_K_M"
        listed = {profiles.MODELS[7]: True, exaone.upper(): True, "baby-x:latest": True, "cloud:latest": False}
        slots = profiles.catalog(pc, listed)["slots"]
        on = {item["tag"]: item for item in slots["on"]["recommended"]}
        self.assertEqual((on[exaone]["name"], on[exaone]["download"]), (exaone.upper(), False))
        self.assertTrue(on[exaone]["experimental"])
        self.assertEqual([item["name"] for item in slots["on"]["installed"]], ["baby-x:latest"])
        default = slots["off"]["recommended"][0]
        self.assertEqual((default["label"], default["installed"], default["download"]),
                         ("Qwen2.5 14B · 기본", False, False))
        self.assertEqual(profiles.choice_target(pc, exaone.upper()), (exaone, True))
        self.assertEqual(profiles.choice_target(pc, "baby-x:latest"), ("baby-x:latest", False))
        plain = profiles.Profile("장비 미확인", 7, 7)
        self.assertEqual(len(profiles.catalog(plain, listed)["slots"]["on"]["recommended"]), 1)
        self.assertEqual(profiles.choice_target(plain, exaone), (exaone, False))
        with patch.object(profiles, "detect", return_value=pc):
            self.assertEqual(profiles.preparation_targets(["off"])[1], [profiles.MODELS[14]])

    def test_default_and_size_warning_follow_device_without_limiting_comparison(self):
        for pc in (profiles.Profile("RTX 5070", 7, 14, "nvidia"), profiles.Profile("RTX 5090", 14, 32, "nvidia"),
                   profiles.Profile("M4 Pro", 7, 14, "apple"), profiles.Profile("Studio", 32, 32, "apple")):
            for slot, group in profiles.catalog(pc, {})["slots"].items():
                with self.subTest(device=pc.device, slot=slot):
                    items = group["recommended"]
                    default = pc.target(slot == "on")
                    self.assertEqual([x["tag"] for x in items if not x["name"]], [profiles.MODELS[default]])
                    self.assertCountEqual([x["tag"] for x in items], [x.tag for x in profiles.CHOICES])
                    large = next(x for x in items if x["tag"] == profiles.MODELS[32])
                    self.assertEqual(large["large"], default < 32)
                    self.assertFalse(large["experimental"])
                    self.assertEqual(large["download"], default < 32)
                    self.assertTrue(next(x["download"] for x in items if "26B-A4B" in x["label"]))

    def test_restored_model_must_still_be_local_and_support_chat(self):
        for info in [{"capabilities": ["completion"], "remote_host": "example.org"}, {"capabilities": ["embedding"]}]:
            with patch("urllib.request.urlopen", return_value=io.StringIO(json.dumps(info))), \
                    patch.object(profiles, "detect", return_value=profiles.Profile("PC", 7, 14)), \
                    patch.object(profiles, "installed_models", return_value={profiles.MODELS[7].lower()}):
                engine = ReasoningEngine()
                engine.select_model(True, choices={"on": "old:latest"})
                self.assertEqual(engine.model_name, profiles.MODELS[7])
                self.assertIn("확인 실패", engine.model_label)

    def test_show_reports_capabilities_and_distinguishes_a_missing_model(self):
        import urllib.error

        with patch("urllib.request.urlopen", return_value=io.StringIO('{"capabilities":["completion","thinking"]}')) as call:
            self.assertEqual(profiles.capabilities("http://localhost", "custom"), {"completion", "thinking"})
            self.assertEqual(json.loads(call.call_args.args[0].data), {"model": "custom"})
        levels = {"capabilities": ["completion", "thinking"], "thinking": {"values": ["low", "high"]}}
        with patch("urllib.request.urlopen", return_value=io.StringIO(json.dumps(levels))):
            self.assertNotIn("thinking", profiles.capabilities("http://localhost", "levels"))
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
        for name in ("custom:latest", "custom"):
            with patch("urllib.request.urlopen", return_value=io.StringIO(json.dumps({"models": [{"name": name}]}))):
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

    def test_vlm_off_releases_vision_and_next_observation_can_reload_it(self):
        eye = VisualObserver()
        core, vlm = Mock(), Mock()
        vlm.load.side_effect = [(object(), object()), (object(), object())]
        with patch.dict(sys.modules, {"mlx": Mock(core=core), "mlx.core": core, "mlx_vlm": vlm}), \
                patch("perception.resolve_visual_model_path", return_value="/cached"):
            eye._load_model()
            original = eye.model
            eye.disable()
            self.assertIs(eye.model, original)
            eye.set_ocr_only(True)
            self.assertIsNone(eye.model)
            self.assertIsNone(eye.processor)
            core.clear_cache.assert_called_once()
            eye.set_ocr_only(False)
            self.assertIsNone(eye.model)
            eye._load_model()
            self.assertIsNot(eye.model, original)

    def test_failed_vision_and_ocr_fallback_each_cost_one_attempt(self):
        body = BodyState()
        eye = VisualObserver(body_state=body)
        eye.trace = Mock()
        eye.model = eye.processor = Mock()
        vlm = Mock()
        vlm.generate.side_effect = RuntimeError("generation failed")
        with patch.dict(sys.modules, {"mlx_vlm": vlm}), patch.object(eye, "_load_model"), \
                patch.object(eye, "_get_screen_text", return_value=["선착장"]):
            self.assertIn("선착장", eye.generate_summary(["frame"]))
            self.assertEqual(eye.generate_summary([]), eye.SCREEN_UNAVAILABLE_SUMMARY)
        attempts = [event.args[1] for event in eye.trace.call_args_list]
        self.assertEqual([(row["method"], row["success"]) for row in attempts], [("vlm", False), ("ocr", True)])
        self.assertGreater(attempts[0]["fatigue_delta"], attempts[1]["fatigue_delta"])
        self.assertAlmostEqual(body.fatigue, sum(row["fatigue_delta"] for row in attempts))

    def test_rejected_observation_does_not_read_the_source_or_create_a_watch(self):
        room, eye = Playroom(), VisualObserver(enabled=False)
        room.set_ocr_only(eye, True)
        with (patch.object(room.browser, "screenshot") as capture, patch("play_files.image") as read,
              patch.object(eye, "capture_display") as monitor):
            for target, args in (("screen", {}), ("browser", {}), ("file", {"name": "항구.png"})):
                with self.subTest(target=target), self.assertRaises(PermissionError):
                    room.observe(eye, target, method="vlm", repeat_seconds=30, **args)
            with self.assertRaisesRegex(TypeError, "region"):
                room.observe(eye, "browser", region=[.7, .7, .1, .1])
            with self.assertRaisesRegex(TypeError, "focus"):
                room.observe(eye, "file", name="항구.png", focus=2)
            capture.assert_not_called()
            read.assert_not_called()
            monitor.assert_not_called()
            self.assertFalse(room.target)

    def test_watch_tracks_the_available_method_and_only_the_question_sent_to_vision(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("이미지 관찰에는 Pillow가 필요합니다.")
        frame = io.BytesIO()
        Image.new("RGB", (16, 8)).save(frame, format="PNG")
        room, eye, vlm = Playroom(), VisualObserver(enabled=False), Mock()
        vlm.load.side_effect = [OSError("missing"), (object(), Mock())]
        vlm.generate.return_value.text = "배"
        question = "어떤 배?" * 100
        with patch.dict(sys.modules, {"mlx_vlm": vlm}), patch("perception.resolve_visual_model_path"), \
                patch.object(eye, "_get_screen_text", return_value=["항구"]), \
                patch("play_files.image", return_value=frame.getvalue()):
            result = room.observe(eye, "file", name="항구.png", focus=question, repeat_seconds="auto")
            self.assertIn("OCR fallback", result)
            self.assertIn("failed to load", room.conditions(eye, "observe"))
            self.assertNotIn("어떤 배", room.activity_status(eye))
            self.assertFalse(room.set_ocr_only(eye, True))
            self.assertIn("OCR only", room.execute("pace", {}, eye))
            with self.assertRaisesRegex(PermissionError, "OCR"):
                room.observe(eye, "browser", method="vlm", repeat_seconds=30)
            self.assertIn("file 항구.png [OCR]", room.sample(eye)[0])
            room.set_ocr_only(eye, False)
            self.assertIn("vision model", room.conditions(eye, "observe"))
            self.assertIn("[VLM]", room.sample(eye)[0])
            sent = eye.processor.apply_chat_template.call_args.kwargs["conversation"][-1]["content"][-1]["text"]
            self.assertTrue(sent.endswith(question[:eye.MAX_FOCUS_CHARS]))
            self.assertIn(question[:eye.MAX_FOCUS_CHARS], room.activity_status(eye))
            self.assertNotIn(question, room.activity_status(eye))
            room.observe(eye, "file", name="항구.png", method="ocr", focus=question, repeat_seconds=30)
            self.assertNotIn("어떤 배", room.activity_status(eye))
            room.observe(eye, "file", name="항구.png", method="vlm", repeat_seconds=30)
            self.assertTrue(room.set_ocr_only(eye, True))
            self.assertFalse(room.target)
            self.assertIn("stopped", room.activity_status(eye))

    def test_desktop_images_are_removed_after_observation_even_if_ocr_fails(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("이미지 관찰에는 Pillow가 필요합니다.")
        mss, pointer = MagicMock(), Mock()
        pointer.position.return_value = (4, 4)
        display = mss.MSS.return_value.__enter__.return_value
        display.monitors = [None, dict(left=0, top=0, width=100, height=50)]
        display.grab.return_value = Mock(width=100, height=50, bgra=bytes(100 * 50 * 4))
        eye = VisualObserver()
        eye.set_ocr_only(True)
        sizes = {}
        answers = iter([["123"], []])

        def read(paths):
            with Image.open(paths[0]) as image:
                sizes[Path(paths[0])] = image.size
            return next(answers)

        quartz = Mock()
        quartz.CGPreflightScreenCaptureAccess.side_effect = [False, False, True, True, True]
        quartz.CGRequestScreenCaptureAccess.return_value = False
        eye.capture_notice = Mock()
        with TemporaryDirectory() as folder, chdir(folder), patch("sys.platform", "darwin"), \
                patch.dict(sys.modules, mss=mss, pyautogui=pointer, Quartz=quartz), \
                patch.object(eye, "_get_screen_text", side_effect=read):
            for _ in range(2):
                self.assertEqual(eye.summarize_display(), eye.SCREEN_UNAVAILABLE_SUMMARY)
            eye.capture_notice.assert_called_once()
            quartz.CGRequestScreenCaptureAccess.assert_called_once()
            self.assertIn("last capture failed", Playroom().conditions(eye, "observe"))
            pointer.position.return_value = (-50, 3)
            self.assertEqual(eye.summarize_display(), eye.SCREEN_UNAVAILABLE_SUMMARY)
            display.grab.assert_not_called()
            pointer.position.return_value = (4, 4)
            self.assertIn("123", eye.summarize_display())
            self.assertFalse(eye.capture_failed)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                eye.observe(region=[0, 0, .25, 1])
            full, crop = sizes.values()
            self.assertEqual(crop, (full[0] // 4, full[1]))
            self.assertFalse(any(path.exists() for path in sizes))
            self.assertEqual(list(Path.cwd().iterdir()), [])

    def test_image_region_and_attention_do_not_require_desktop_capture(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("이미지 관찰에는 Pillow가 필요합니다.")
        image = io.BytesIO()
        # 휴대폰에서 오른쪽으로 90도 돌려 보이는 사진의 오른쪽은 저장된 픽셀의 위쪽이다.
        photo = Image.new("RGB", (120, 60), "blue")
        photo.paste("red", (0, 0, 120, 30))
        orientation = Image.Exif()
        orientation[274] = 6
        photo.save(image, format="JPEG", exif=orientation)

        def read(paths):
            with Image.open(paths[0]) as selected:
                self.assertEqual(selected.size, (30, 120))
                self.assertGreater(selected.getpixel((15, 60))[0], 240)
            return ["123"]

        eye = VisualObserver(enabled=False)
        with patch.object(eye, "capture_display") as capture, patch.object(eye, "_get_screen_text", side_effect=read):
            with self.assertRaisesRegex(PermissionError, "Screen capture"):
                eye.observe()
            text = eye.observe(image.getvalue(), method="ocr", region=[.5, 0, 1, 1])
            self.assertIn("[OCR] Visible text: 123", text)
            capture.assert_not_called()
        with patch.object(eye, "_get_screen_text", side_effect=[[""], []]):
            self.assertIn("No readable text", eye.observe(image.getvalue(), method="ocr"))
            with self.assertRaisesRegex(ValueError, "unavailable"):
                eye.observe(image.getvalue(), method="ocr")
        vlm = Mock()
        vlm.generate.return_value.text = "파란 배"
        eye.model = eye.processor = Mock()
        focus = "assistant.txt 옆 배의 색은?"
        template = f"{focus}<|im_end|>\n<|im_start|>assistant\n"
        eye.processor.apply_chat_template.return_value = template
        with patch.dict(sys.modules, {"mlx_vlm": vlm}), patch.object(eye, "_load_model"):
            self.assertEqual(eye.observe(image.getvalue(), focus=focus), "[VLM] 파란 배")
            prompt = eye.processor.apply_chat_template.call_args.kwargs["conversation"]
            self.assertIn(focus, prompt[-1]["content"][-1]["text"])
            self.assertEqual(vlm.generate.call_args.args[2], template)
