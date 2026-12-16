"""실제 가중치 없이 로컬 Ollama와 주고받는 파일·등록 요청을 확인한다."""

from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from web import gguf
from web.session import Session


def body(parts):
    header = {"name": "qwen-test", "files": [[key, len(part)] for key, part in parts.items()]}
    return json.dumps(header).encode() + b"\n" + b"".join(parts.values())


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        self.files = {f"qwen-0000{i}-of-00002.gguf": b"GGUF" + bytes([i]) * 42 for i in (1, 2)}

    def send(self, parts):
        data = body(parts)
        self.session.use_gguf(stream=BytesIO(data), length=len(data))

    def test_split_upload_reuses_blobs_checks_registration_and_keeps_existing_tags(self):
        digests = {key: "sha256:" + sha256(part).hexdigest() for key, part in self.files.items()}
        cached, new = digests.values()
        uploads, models, creates = [], [], []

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
                self.reply(200, {"models": models})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/api/create":
                    creates.append(json.loads(raw))
                    models.append({"name": creates[-1]["model"], "details": {"format": "gguf"}})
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
            self.assertEqual(self.session.requested_model(), name)
            self.assertEqual(uploads, [("/api/blobs/" + new, list(self.files.values())[1])])
            self.assertEqual(creates, [{"model": name, "files": digests, "stream": False}])
            with self.assertRaisesRegex(ValueError, "이미"):
                self.send(self.files)
            self.assertEqual(len(creates), 1)
            self.assertEqual(self.session.requested_model(), name)

    def test_selection_requires_local_completion_and_keeps_the_latest_request(self):
        tag = "qwen:latest"
        with patch.dict(os.environ, AGI_OLLAMA_CHAT_URL="http://localhost:11434/api/chat"), \
                patch.object(gguf, "models", return_value={tag: True}), patch.object(gguf, "request") as show:
            for info in ({"capabilities": ["embedding"]}, {"capabilities": ["completion"], "remote_host": "cloud"}):
                show.return_value = info
                with self.assertRaises(ValueError):
                    self.session.use_gguf(tag)
                self.assertIsNone(self.session.requested_model())
            show.return_value = {"capabilities": ["completion"]}
            self.session.use_gguf(tag)
            self.session.report("model_done", "")
            self.assertEqual(self.session.requested_model(), tag)
            self.session.report("model_done", tag)
            self.assertIsNone(self.session.requested_model())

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
