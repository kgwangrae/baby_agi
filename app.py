"""로컬 브라우저에서 대화하고 실행 기록을 확인한다. python app.py"""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryFile
import threading
import webbrowser

from interaction import single_runtime
from technical_log import configure, log
from web import archive
from web.records import COLLECTIONS, PAGE_SIZE, cleanup_preview, export_records, read_page, remove_reviewed
from web.session import Session

ROOT = Path(__file__).resolve().parent
FILES = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/app.css": ("web/app.css", "text/css; charset=utf-8"),
    "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
    "/models.js": ("web/models.js", "text/javascript; charset=utf-8"),
    "/activity.js": ("web/activity.js", "text/javascript; charset=utf-8"),
    "/experiment.js": ("web/experiment.js", "text/javascript; charset=utf-8"),
    "/storage.js": ("web/storage.js", "text/javascript; charset=utf-8"),
    "/records.js": ("web/records.js", "text/javascript; charset=utf-8"),
    "/logo.svg": ("assets/logo.svg", "image/svg+xml"),
}


class LocalServer(ThreadingHTTPServer):
    def __init__(self, session: Session):
        super().__init__(("127.0.0.1", 0), Handler)
        self.session = session
        self.host = f"127.0.0.1:{self.server_port}"
        self.key = secrets.token_urlsafe(32)
        self.records_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server: LocalServer

    def log_message(self, *args):
        pass

    def send(self, status, body, mime="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_headers(status, mime, len(body))
        self.wfile.write(body)

    def send_headers(self, status, mime, size, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or self.path not in FILES:
            return self.send(404, {})
        path, mime = FILES[self.path]
        self.send(200, (ROOT / path).read_bytes(), mime)

    def finish_rollback(self):
        # 복구 중에도 파일이 잠겨 있으면 절반만 교체된 자료로 모델을 시작하거나 내보내지 않는다.
        if (archive.TRANSACTION / "originals.json").exists():
            archive.recover()

    def record_call(self, function, *args):
        self.finish_rollback()
        if function is read_page and args[0] == "custom":
            # 적용 대기 중인 설정은 아직 Baby가 보는 순서에 반영하지 않는다.
            return function(*args, settings=self.server.session.state.get("settings", {}))
        if self.server.session.phase != "ready":
            return function(*args)
        keys = (args[0],) if function is read_page else COLLECTIONS
        folders = {Path(COLLECTIONS[key][0]) for key in keys if key in COLLECTIONS}
        existing = [folder for folder in folders if folder.exists()]
        if not existing:
            return function(*args)
        if function is remove_reviewed:
            # 실제 삭제는 원본에서 실행하고, 이후 폴더 교체를 위해 DB 연결을 닫는다.
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                return pool.submit(function, *args).result()
        return archive.inspect_databases(existing, function, *args)

    def restore(self, size):
        if not 0 < size <= archive.LIMIT + 64 * 1024 ** 2:
            raise ValueError("지원하는 ZIP 크기를 넘었거나 빈 파일입니다.")
        scope = self.headers.get("X-Baby-Scope", "")
        archive.groups(scope)
        version = int(self.headers.get("X-Baby-Version", "-1"))
        self.server.session.verify_storage(version)
        with TemporaryFile() as upload:
            while size:
                block = self.rfile.read(min(size, 1024 * 1024))
                if not block:
                    raise ValueError("백업 파일을 끝까지 받지 못했어요.")
                upload.write(block)
                size -= len(block)
            with self.server.records_lock:
                snapshot = self.server.session.change_storage(
                    scope, version, upload, confirmed_empty=self.headers.get("X-Baby-Empty", ""),
                )
        self.send(200, snapshot)

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or not secrets.compare_digest(self.headers.get("X-Baby", "").encode(), self.server.key.encode())
        ):
            return self.send(403, {"error": "실행 창에 표시된 주소로 다시 열어 주세요."})
        session = self.server.session
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path == "/restore":
                return self.restore(size)
            if self.path == "/model-import":
                if size <= 0 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("모델 파일 크기를 확인할 수 없어요.")
                self.connection.settimeout(120)
                session.choose_model(self.headers.get("X-Baby-Slot"), stream=self.rfile, length=size)
                return self.send(200, {})
            if not 0 < size <= 65536:
                raise ValueError("한 번에 보낼 내용이 너무 길어요. 나눠 보내 주세요.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("요청 내용을 확인해 주세요.")
            if self.path == "/state":
                out = session.snapshot(
                    int(data.get("since", 0)), int(data.get("version", -1)), data.get("request_id"),
                    presence=data.get("presence"),
                )
            elif self.path == "/trend":
                out = session.trend_snapshot()
            elif self.path == "/storage-options":
                out = {"labels": archive.LABELS, "memory": archive.MEMORY, "empty_labels": archive.EMPTY_LABELS}
            elif self.path == "/reset":
                with self.server.records_lock:
                    out = session.change_storage(data.get("scope"), data.get("version"))
            elif self.path == "/backup":
                with TemporaryFile() as export:
                    with self.server.records_lock:
                        session.verify_storage(data.get("version"))
                        self.finish_rollback()
                        filename = archive.backup(export, include_cookies=data.get("include_cookies") is True)
                    self.send_headers(200, "application/zip", export.tell(), filename)
                    export.seek(0)
                    try:
                        shutil.copyfileobj(export, self.wfile)
                    except OSError:
                        self.close_connection = True
                return
            elif self.path == "/model-plan":
                out = {"names": session.plan_models()}
            elif self.path == "/model-catalog":
                out = session.model_catalog()
            elif self.path == "/model-delete":
                with self.server.records_lock:
                    self.finish_rollback()
                    session.delete_model(data.get("name"), data.get("digest"))
                out = {}
            elif self.path == "/model-select" and isinstance(data.get("name"), str):
                session.choose_model(data.get("slot"), data["name"], download=data.get("download") is True)
                out = {}
            elif self.path == "/invite":
                out = session.invite(data.get("ip"))
            elif self.path == "/action":
                # 정리 도중 다른 탭에서 모델을 시작하거나 앱을 종료하지 않도록 순서를 지킨다.
                if data.get("action") in ("start", "quit"):
                    with self.server.records_lock:
                        if data.get("action") == "start" and session.phase == "ready":
                            session.verify_storage(data.get("version", 0))
                            self.finish_rollback()
                        session.action(data)
                else:
                    session.action(data)
                out = {}
            elif self.path == "/records" and data.get("key") in (*COLLECTIONS, "facts", "notes", "custom", "playroom"):
                with self.server.records_lock:
                    out = self.record_call(read_page, data["key"], max(0, int(data.get("page", 0))))
                    out["size"] = PAGE_SIZE
            elif self.path == "/export":
                # 방금 만든 파일만 전송한다. 브라우저가 받는 동안 다른 조작을 막지 않는다.
                with self.server.records_lock:
                    if session.phase in ("closing", "closed"):
                        raise ValueError("앱을 종료하고 있어요.")
                    review = data.get("review") is True
                    path = self.record_call(export_records, review)
                with path.open("rb") as file:
                    mime = "application/zip" if review else "text/plain; charset=utf-8"
                    self.send_headers(200, mime, path.stat().st_size, path.name)
                    try:
                        shutil.copyfileobj(file, self.wfile)
                    except OSError:
                        # 전송을 시작한 뒤에는 오류 JSON을 파일 끝에 붙이지 않는다.
                        self.close_connection = True
                return
            elif self.path in ("/preview", "/remove"):
                with self.server.records_lock:
                    if session.phase in ("closing", "closed"):
                        raise ValueError("앱을 종료하고 있어요.")
                    if session.phase != "ready":
                        raise ValueError("삭제할 기억을 확인하거나 지우려면 Baby를 시작하기 전 화면을 이용해 주세요.")
                    if self.path == "/preview":
                        out = self.record_call(cleanup_preview)
                    else:
                        session.verify_storage(data.get("version", 0))
                        try:
                            removed = self.record_call(remove_reviewed, data.get("revision"), data.get("confirmation"))
                        finally:
                            # 일부만 삭제된 뒤 실패해도 다른 탭의 목록과 시작 요청은 이전 상태에 속한다.
                            session.reload_saved_state()
                        out = session.snapshot(0)
                        out["removed"] = removed
            else:
                return self.send(404, {})
            self.send(200, out)
            if out.get("phase") == "closed":
                session.seen_exit.set()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            if isinstance(error, ValueError) and not error.__cause__:
                log.warning("요청 거절 · %s", str(error)[:512])
            else:
                log.exception("앱 요청 실패")
            self.send(400, {"error": str(error) or type(error).__name__})


def run():
    archive.recover()
    session = Session()
    with LocalServer(session) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://{server.host}/#{server.key}"
            print(
                f"브라우저에서 아래 주소를 여세요. 주소는 공유하지 마세요.\n{url}\n"
                "탭을 닫아도 실행됩니다. 끝낼 때는 앱에서 ‘종료’를 눌러 주세요.",
                flush=True,
            )
            webbrowser.open(url)
            session.run()
        finally:
            server.shutdown()


if __name__ == "__main__":
    with single_runtime():
        configure()
        try:
            run()
        except Exception:
            log.exception("앱 실행 실패")
            raise
