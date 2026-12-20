"""실제 가중치 없이 로컬 Ollama와 주고받는 파일·등록 요청을 확인한다."""

from contextlib import chdir
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, patch

import model_profiles
from web import gguf
from web.session import Session


def body(parts):
    header = {"name": "qwen-test", "files": [[key, len(part)] for key, part in parts.items()]}
    return json.dumps(header).encode() + b"\n" + b"".join(parts.values())


class ImportTests(unittest.TestCase):
    def setUp(self):
        # 실행 폴더에 저장된 모델 선택이 시험에 섞이지 않게 빈 폴더에서 시작한다.
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.session = Session()
        self.files = {f"qwen-0000{i}-of-00002.gguf": b"GGUF" + bytes([i]) * 42 for i in (1, 2)}

    def send(self, parts):
        data = body(parts)
        self.session.choose_model("off", stream=BytesIO(data), length=len(data))

    def test_split_upload_reuses_blobs_checks_registration_and_keeps_existing_tags(self):
        digests = {key: "sha256:" + sha256(part).hexdigest() for key, part in self.files.items()}
        cached, new = digests.values()
        uploads, models, creates, deletes = [], [], [], []
        lag = [True]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, data=None):
                self.send_response(code)
                self.end_headers()
                if data:
                    self.wfile.write(json.dumps(data).encode())

            def do_HEAD(self):
                self.reply(200 if self.path == "/api/blobs/" + cached else 404)

            def do_GET(self):
                self.reply(200, {"models": [] if models and lag and lag.pop() else models})

            def do_DELETE(self):
                deletes.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                models.clear()
                self.reply(200)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/api/create":
                    creates.append(json.loads(raw))
                    models.append({"name": creates[-1]["model"], "digest": "original", "details": {"format": "gguf"}})
                    self.reply(200, {"status": "success"})
                elif self.path == "/api/show":
                    self.reply(200, {"capabilities": ["completion"]})
                else:
                    uploads.append((self.path, raw))
                    self.reply(201)

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 1)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/api/chat"
        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL=url), patch.object(gguf, "CHUNK", 16):
            self.send(self.files)
            name = "baby-qwen-test:latest"
            self.assertEqual(self.session.requested_model(), {"on": "", "off": name})
            self.assertEqual(uploads, [("/api/blobs/" + new, list(self.files.values())[1])])
            self.assertEqual(creates, [{"model": name, "files": digests, "stream": False}])
            with self.assertRaisesRegex(ValueError, "이미"):
                self.send(self.files)
            self.assertEqual(len(creates), 1)
            self.assertEqual(self.session.requested_model(), {"on": "", "off": name})

            self.session.choose_model("on", name)
            with self.assertRaisesRegex(ValueError, "바뀌었"):
                self.session.delete_model(name, "stale")
            models[0]["remote_host"] = "remote"
            with self.assertRaisesRegex(ValueError, "바뀌었"):
                self.session.delete_model(name, "original")
            del models[0]["remote_host"]
            self.session.delete_model(name, "original")
            self.assertEqual(deletes, [("/api/delete", {"model": name})])
            self.assertEqual(self.session.requested_model(), {"on": "", "off": ""})
            self.assertFalse(self.session.installing)

    def test_registration_recognizes_an_omitted_latest_tag_before_and_after_upload(self):
        tag = "baby-qwen-test"
        self.enterContext(patch.dict(os.environ, AGI_OLLAMA_CHAT_URL=model_profiles.CHAT_URL))
        with patch.object(gguf, "request") as call, patch.object(gguf, "upload") as upload:
            call.return_value = {"models": {}}
            with self.assertRaisesRegex(ValueError, "설치 목록"):
                self.send(self.files)
            call.return_value = {"models": [{"model": tag}]}
            with self.assertRaisesRegex(ValueError, "이미"):
                self.send(self.files)
            upload.assert_not_called()
        with patch.object(gguf, "models", side_effect=[{}, {tag: False}, {}, {}, {tag: True}]), \
                patch.object(gguf, "request") as call:
            # 전송 중 같은 이름이 생기면 로컬에서 쓸 수 없는 모델도 덮어쓰지 않는다.
            call.return_value = True
            with self.assertRaisesRegex(ValueError, "이미"):
                self.send(self.files)
            self.assertFalse(any(c.args[2] == "/api/create" for c in call.call_args_list))
            call.side_effect = [True, True, {"status": "success"}, {"capabilities": ["completion"]}]
            self.send(self.files)
            self.assertEqual(self.session.requested_model()["off"], tag)

    def test_deletion_survives_exit_before_start_without_saving_pending_changes(self):
        tag = "baby-test:latest"
        path = Path("runtime_state.json")
        saved = dict(model_choices=dict(on=tag, off="keep:latest", vision="ocr"),
                     body_state={"fatigue": 0.2}, last_response="원문", settings={"NUM_CTX": 4096})
        path.write_text(json.dumps(saved), encoding="utf-8")
        session = Session()
        session.choose_model("off")
        row = {"digest": "original", "details": {"format": "gguf"}}
        with patch.object(gguf, "inventory", return_value={tag: row}), patch.object(gguf, "request") as call:
            call.side_effect = ValueError("삭제 실패")
            with self.assertRaisesRegex(ValueError, "실패"):
                session.delete_model(tag, "original")
            self.assertEqual(json.loads(path.read_bytes()), saved)
            call.side_effect = None
            session.delete_model(tag, "original")
        saved["model_choices"]["on"] = ""
        self.assertEqual(json.loads(path.read_bytes()), saved)
        self.assertEqual(Session().model_choices, saved["model_choices"])
        self.assertEqual(session.model_choices["off"], "")

    def test_invalid_safetensors_sets_are_rejected_before_upload(self):
        support = {"config.json": b"{}", "tokenizer.json": b"{}"}
        shard = "model-00001-of-00002.safetensors"
        with patch.object(gguf, "request") as call:
            for parts in [{shard: b"x", **support}, {"model.safetensors": b"x"},
                          {"../model.safetensors": b"x", **support},
                          {"model.safetensors": b"x", "extra.py": b"x", **support},
                          {"model.safetensors": b"x", "other.gguf": b"GGUF" * 10, **support}]:
                with self.subTest(parts=parts), self.assertRaises(ValueError):
                    self.send(parts)
            call.assert_not_called()

    def test_active_model_cannot_be_deleted_even_when_chosen_automatically(self):
        self.session.phase = "running"
        self.session.state["model_info"] = "qwen:latest\nApple"
        with patch.object(gguf, "request") as call, self.assertRaisesRegex(ValueError, "전환"):
            self.session.delete_model("qwen:latest", "digest")
        call.assert_not_called()

    def test_selection_requires_local_completion_and_keeps_the_latest_request(self):
        tag = "qwen:latest"
        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL="http://localhost:11434/api/chat"), \
                patch.object(model_profiles, "detect", return_value=model_profiles.Profile("Mac", 7, 14)), \
                patch.object(gguf, "models", return_value={tag: True}), patch.object(gguf, "request") as show:
            for info in ({"capabilities": ["embedding"]}, {"capabilities": "no-completion"},
                         {"capabilities": ["completion"], "remote_host": "cloud"}):
                show.return_value = info
                with self.assertRaises(ValueError):
                    self.session.choose_model("on", tag)
                self.assertIsNone(self.session.requested_model())
                self.assertEqual(self.session.install_note, "")
            show.return_value = {"capabilities": ["completion"]}
            # 설치 목록과 표기가 달라도 목록에 있는 이름으로 요청한다.
            self.session.choose_model("on", tag.upper())
            self.session.report("model_done", {"on": "", "off": ""})
            self.assertEqual(self.session.requested_model(), {"on": tag, "off": ""})
            self.session.report("model_done", {"on": tag, "off": ""})
            self.assertIsNone(self.session.requested_model())
            self.session.choose_model("on")
            self.assertEqual(self.session.requested_model(), {"on": "", "off": ""})

    def test_recommended_model_is_downloaded_only_on_request_and_applied_after_install(self):
        pc = model_profiles.Profile("RTX 5070", 7, 14, "nvidia")
        exaone = "exaone3.5:7.8b-instruct-q4_K_M"
        moe = "gemma4:26b-a4b-it-q4_K_M"
        listed = {}
        failures = [OSError("디스크 공간 부족")]

        def pull(server, name, report, stopped):
            if failures:
                raise failures.pop()
            listed[name] = True

        def settle():
            for _ in range(500):
                if not self.session.installing:
                    return
                time.sleep(0.01)
            self.fail("설치가 끝나지 않았습니다.")

        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL="http://localhost:11434/api/chat", AGI_OLLAMA_MODEL=""), \
                patch.object(model_profiles, "detect", return_value=pc), \
                patch.object(gguf, "models", side_effect=lambda server: dict(listed)), \
                patch.object(gguf, "request", return_value={"capabilities": ["completion"]}), \
                patch.object(model_profiles, "pull_model", side_effect=pull) as download:
            for slot, name, message in (("both", exaone, "켤 때와 끌 때"), ("on", moe, "다운로드"),
                                        ("on", exaone, "다운로드"), ("on", "other:latest", "목록")):
                with self.subTest(slot=slot, name=name), self.assertRaisesRegex(ValueError, message):
                    self.session.choose_model(slot, name)
                self.assertFalse(self.session.installing)
            download.assert_not_called()
            self.session.choose_model("on", exaone, download=True)
            settle()
            # 받지 못한 모델로는 바꾸지 않는다.
            self.assertIn("디스크 공간 부족", self.session.install_note)
            self.assertIsNone(self.session.requested_model())
            self.session.choose_model("on", exaone, download=True)
            settle()
            download.assert_called_with("http://localhost:11434", exaone, ANY, ANY)
            self.assertIn("설치 완료 · EXAONE 3.5 7.8B", self.session.install_note)
            self.assertEqual(self.session.requested_model(), {"on": exaone, "off": ""})

    def test_temporary_space_is_checked_per_shard_before_writing(self):
        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL="http://localhost:11434/api/chat"), \
                patch.object(gguf, "models", return_value={}), patch.object(gguf, "upload") as upload, \
                patch.object(gguf, "disk_usage") as usage:
            usage.side_effect = [SimpleNamespace(free=64), SimpleNamespace(free=32)]
            with self.assertRaisesRegex(ValueError, "임시 공간.*00002"):
                self.send(self.files)
            upload.assert_called_once()
            self.assertFalse(self.session.installing)
            self.assertIsNone(self.session.requested_model())

    def test_bad_input_remote_server_and_unconfirmed_create_do_not_change_model(self):
        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL="https://example.org/api/chat"), \
                patch.object(gguf, "request") as call:
            with self.assertRaises(ValueError):
                self.send(self.files)
            call.assert_not_called()

        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL="http://localhost:11434/api/chat"), \
                patch.object(gguf, "models", return_value={}), patch.object(gguf, "request") as call:
            for parts in (dict(list(self.files.items())[:1]), {"../a.gguf": b"GGUF"*8},
                          {"a.gguf": b"html"*8}, {"a.gguf": b"GGUF"*8, "b.gguf": b"GGUF"*8}):
                with self.subTest(parts=parts), self.assertRaises(ValueError):
                    self.send(parts)
            call.assert_not_called()
            call.side_effect = [True, True, {"status": "success"}]
            with self.assertRaisesRegex(ValueError, "목록"):
                self.send(self.files)
            self.assertFalse(self.session.installing)
            self.assertIsNone(self.session.requested_model())
