"""한 번 실행한 Baby를 여러 탭에서 본다. 화면을 새로 열어도 입력과 추론은 반복하지 않는다."""

from collections import deque
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
import threading
import time
from urllib.parse import urlsplit

import model_loading
import model_profiles
from technical_log import log
from experiment import DEFAULTS, checked, saved_conditions, saved_settings
from interaction import Control, DeliveryUnknown, InputQueue, RecentSelection, load_recent_context, speaker_name
from lan_chat import LanRoom
from play_browser import BrowserUnavailable, prepare_browser, public_web_enabled
from peer_chat import ChatRoom
from tools import parse_emotion_prediction, replace_state_file
from web import archive, gguf
from web.records import read_object


class Session(InputQueue):
    CHAT_LIMIT = 24
    # 0.9초마다 화면을 갱신한다. 다른 탭의 빈 요청으로 지우지 않고 갱신이 끊기면 만료한다.
    PRESENCE_TTL = 2.5

    def __init__(self) -> None:
        super().__init__()
        self._presence = ("", 0.0)
        self.start_requested = threading.Event()
        self.exit_requested = threading.Event()
        self.seen_exit = threading.Event()
        self.phase = "ready"
        self.activity = ""
        self.state_version = -1
        self.recent_selection: RecentSelection | None = None
        self.model_choices = model_profiles.slot_choices(None)
        self.model_pending = False
        self._changing_runtime = False
        self.reload_saved_state()
        self.trend = deque(maxlen=400)
        self.trend_count = 0
        chat_url = os.getenv("AGI_OLLAMA_CHAT_URL", model_profiles.CHAT_URL)
        host = urlsplit(chat_url).hostname
        self.local_models = bool(model_profiles.local_server(chat_url))
        self.remote = host if host not in ("localhost", "127.0.0.1", "::1") else None
        self.public_web = public_web_enabled()
        self.room: ChatRoom | LanRoom | None = None
        self._lan_routes = {}
        self.chat = None
        self._peer_sources: dict[int, str] = {}
        self.events = deque(maxlen=400)
        self.serial = 0
        self.specs = {}
        self.model_plan: tuple[str, list[str]] | None = None
        self.profile: model_profiles.Profile | None = None
        self.model_revision = 0
        self.installing = False
        self.install_note = ""
        self.settings_request = None
        self.settings_error = ""
        self.turn = 0
        self.reasoning: tuple[int, float] | None = None
        self.requests = deque(maxlen=512)
        self.cancel = False

    def reload_saved_state(self):
        with self._condition:
            self.problem = ""
            self.state = {}
            self.recent = []
            self.recent_limit = DEFAULTS["RECENT_STEP_LIMIT"]
            try:
                self.state = read_object("runtime_state.json")
                if "settings" in self.state:
                    self.state["settings"] = saved_settings(self.state["settings"])
                    limit = self.state["settings"].get("RECENT_STEP_LIMIT", self.recent_limit)
                    if type(limit) is not int or limit < 0:
                        raise ValueError("저장된 최근 기록 수를 확인해 주세요.")
                    self.recent_limit = limit
                if "previous_expected_emotions" in self.state:
                    self.state["previous_expected_emotions"] = parse_emotion_prediction(self.state["previous_expected_emotions"])
                self.recent = load_recent_context()
            except (OSError, ValueError, RuntimeError) as error:
                self.problem = str(error)
            self.observe = self.state.get("eyes_enabled") is True
            # 이번 실행에서 고르고 아직 적용하지 않은 모델은 저장 상태를 다시 읽어도 유지한다.
            if not self.model_pending:
                self.model_choices = model_profiles.slot_choices(self.state.get("model_choices"))
            self.state_version += 1

    def verify_storage(self, version: int) -> None:
        if self.phase != "ready":
            raise ValueError("Baby를 종료한 뒤 앱을 다시 열어 시작 전 화면에서 진행하세요.")
        if version != self.state_version:
            raise ValueError("저장 상태가 달라졌어요. 범위를 다시 확인하세요.")

    def change_storage(self, scope: str, version: int, source=None, *, confirmed_empty: str = "") -> dict:
        # 다른 탭에서 시작한 모델 설치가 복원한 선택을 뒤늦게 덮지 않게 한다.
        # 실행 폴더 교체는 서버가 직렬화한다. 압축을 푸는 동안에도 상태 조회는 열어 둔다.
        runtime = "runtime" in archive.groups(scope)
        with self._condition:
            self.verify_storage(version)
            if runtime and self.installing:
                raise ValueError("브라우저나 모델 준비가 끝나면 몸 상태와 모델 선택을 바꿀 수 있어요.")
            self._changing_runtime = runtime
        try:
            notice = archive.change(scope, source, confirmed_empty=confirmed_empty)
            with self._condition:
                if runtime:
                    self.model_pending = False
                    self.model_plan = None
                    self.install_note = ""
                self.reload_saved_state()
                return dict(self.snapshot(0), storage_notice=notice)
        except archive.EmptyRestore as warning:
            return {"confirm_empty": warning.sections}
        finally:
            with self._condition:
                self._changing_runtime = False

    def trend_snapshot(self):
        with self._condition:
            return {"points": list(self.trend), "total": self.trend_count}

    def plan_models(self) -> list[str]:
        with self._condition:
            self._check_model_change()
            choices = self.model_choices
        # 직접 고른 모델이 있는 쪽의 기본 모델은 받지 않는다.
        plan = model_profiles.missing_models([slot for slot in model_profiles.SLOTS if not choices[slot]])
        with self._condition:
            self._check_model_change()
            if choices != self.model_choices:
                raise ValueError("모델 선택이 바뀌었어요. 모델 준비에서 다시 확인하세요.")
            self.model_plan = plan
        return plan[1]

    def _check_model_change(self) -> None:
        if self._changing_runtime:
            raise ValueError("복원이나 초기화가 끝나면 모델을 바꿀 수 있어요.")
        if self.installing or self.phase not in ("ready", "running") or (self.phase == "running" and self.model_pending):
            raise ValueError("설치나 모델 전환이 끝난 뒤 다시 시도하세요.")

    def _schedule_model(self, note: str, slot: str = "", name: str = "") -> None:
        # slot이 없으면 선택은 그대로 두고 설치 목록만 다시 읽게 한다.
        if slot:
            self.model_choices = {**self.model_choices, slot: name}
            if self.phase == "ready":
                self.state_version += 1  # 다른 탭에도 시작할 때 적용할 조건을 다시 보낸다.
        self.model_plan = None
        self.install_note = note
        self.model_pending = True
        self._condition.notify_all()

    def requested_model(self) -> dict[str, str] | None:
        with self._condition:
            # 종료 요청 전에 접수한 선택도 다음 대화나 마지막 저장에 반영한다.
            return dict(self.model_choices) if self.model_pending else None

    def _device(self) -> model_profiles.Profile:
        if self.profile is None:
            self.profile = model_profiles.detect()
        return self.profile

    def model_catalog(self) -> dict:
        server = gguf.local_url()
        rows = gguf.inventory(server)
        local = {name: gguf.local_model(row) for name, row in rows.items()}
        catalog = model_profiles.catalog(self._device(), local)
        names = {model_profiles.installed_name(name): name for name in rows if local[name]}
        for group in catalog["slots"].values():
            for item in group["recommended"] + group["installed"]:
                tag = names.get(model_profiles.installed_name(item["tag"]))
                if tag:
                    row = rows[tag]
                    details = row["details"]
                    item.update(tag=tag, digest=row.get("digest"), parameters=details.get("parameter_size"),
                                quantization=details.get("quantization_level"))
        catalog["support_files"] = sorted(gguf.SUPPORT)
        return catalog

    @staticmethod
    def _clear_deleted_choice(key: str) -> None:
        # 시작 전의 미적용 선택은 저장하지 않는다. 디스크에 남은 삭제 대상만 지운다.
        path = Path(archive.STATE)
        data = read_object(path)
        choices = data.get("model_choices")
        if not isinstance(choices, dict):
            return
        changed = False
        for slot in model_profiles.SLOTS:
            tag = choices.get(slot)
            if isinstance(tag, str) and tag and model_profiles.installed_name(tag) == key:
                choices[slot] = ""
                changed = True
        if changed:
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            replace_state_file(temp, path)

    def delete_model(self, name: str, digest: str) -> None:
        server = gguf.local_url()
        if not isinstance(name, str) or not isinstance(digest, str) or not digest:
            raise ValueError("삭제할 모델을 다시 선택하세요.")
        key = model_profiles.installed_name(name)
        with self._condition:
            self._check_model_change()
            slots = [s for s in model_profiles.SLOTS if self.model_choices[s]
                     and model_profiles.installed_name(self.model_choices[s]) == key]
            before_start = self.phase == "ready"
            active = self.state.get("model_info", "").partition("\n")[0]
            if self.phase == "running" and (slots or not active or model_profiles.installed_name(active) == key):
                raise ValueError("사용 중인 모델이에요. 먼저 다른 모델로 전환하세요.")
            self.installing = True
            self.model_plan = None
            self.install_note = "모델 삭제 중"
        try:
            # 확인창을 연 뒤 다른 탭이나 Ollama에서 같은 이름을 다시 등록했을 수 있다.
            row = gguf.inventory(server).get(name)
            if not row or not gguf.local_model(row) or row.get("digest") != digest:
                raise ValueError("설치 목록이 바뀌었어요. 삭제할 모델을 다시 확인하세요.")
            gguf.request(server, "DELETE", "/api/delete", {"model": name}, timeout=30)
            with self._condition:
                if slots:
                    self.model_choices = {**self.model_choices, **dict.fromkeys(slots, "")}
                    self.state_version += 1
                    self._schedule_model("")
                self.model_revision += 1
            if before_start:
                try:
                    self._clear_deleted_choice(key)
                except (OSError, ValueError) as error:
                    raise ValueError("모델은 삭제했지만 저장된 선택을 지우지 못했어요. 저장 폴더를 확인하세요.") from error
        finally:
            with self._condition:
                self.installing = False
                self.install_note = ""

    def _prepare_file(self, kind, label):
        # 별도 프로세스에서만 다운로드를 허용한다. 앱의 오프라인 설정은 그대로 둔다.
        script = Path(__file__).resolve().parents[1] / "prepare_models.py"
        note = f"{label} 준비 완료"
        try:
            if kind == "browser":
                prepare_browser(self._download)
                note = "브라우저 준비 완료 · 놀이방 기본 페이지를 열어 확인했어요."
            else:
                self._download([sys.executable, str(script), kind])
        except BrowserUnavailable as error:
            note = error.hint
        except ModuleNotFoundError:
            log.exception("%s 준비 실패", label)
            note = f"{label} 준비에 필요한 패키지가 없어요. 앱을 종료한 뒤 README의 ‘구동 환경 세팅’에서 업데이트 절차를 따르세요."
        except InterruptedError:
            note = f"{label} 준비 중단"
        except Exception:
            log.exception("%s 준비 실패", label)
            note = f"{label} 준비 실패 · 연결과 저장 공간을 확인하세요. 자세한 내용은 technical_logs/baby.log에 있어요."
        finally:
            with self._condition:
                self.installing = False
                self.install_note = note

    def _download(self, command: list[str]) -> None:
        if self.exit_requested.is_set():
            raise InterruptedError
        with TemporaryFile() as errors, subprocess.Popen(
            command, stderr=errors, stdout=subprocess.DEVNULL,
        ) as process:
            while process.poll() is None:
                if self.exit_requested.wait(0.3):
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise InterruptedError
            if process.returncode:
                errors.seek(max(0, errors.tell() - 8192))
                detail = errors.read().decode(errors="replace")
                if "ModuleNotFoundError:" in detail or "No module named" in detail:
                    raise ModuleNotFoundError(detail)
                raise RuntimeError(detail)

    def _progress(self, note: str) -> None:
        with self._condition:
            self.install_note = note

    def choose_model(
        self, slot: str | None, name: str = "", *, download: bool = False, stream=None, length: int = 0,
    ) -> None:
        """시각 모델을 켤 때(on)나 끌 때(off) 쓸 모델을 정한다. 빈 이름은 장비 기준 선택이다."""
        # 여러 모델을 등록할 때는 적용할 슬롯을 지정하지 않는다.
        if slot not in model_profiles.SLOTS and not (slot is None and stream is not None):
            raise ValueError("시각 모델을 켤 때와 끌 때 중 어느 쪽에 쓸지 골라 주세요.")
        # 목록 조회와 파일 전송 동안에도 다른 탭의 대화·상태 확인은 계속된다.
        server = gguf.local_url()
        with self._condition:
            self._check_model_change()
            self.installing = True
            self.model_plan = None
            self.install_note = "모델 확인 중"
        downloading = False
        try:
            if stream is not None:
                name = gguf.register(server, stream, length, self._progress, self.exit_requested.is_set)
            elif name:
                tag, recommended = model_profiles.choice_target(self._device(), name)
                tags = gguf.models(server)
                listed = {model_profiles.installed_name(item): item for item in tags}
                found = listed.get(model_profiles.installed_name(tag))
                if found is None and recommended:
                    # 받을 수 있는 태그는 추천 목록으로 한정하고, 화면에서 용량을 확인한 요청만 받는다.
                    if not download:
                        raise ValueError("설치되지 않은 모델이에요. 목록을 다시 확인한 뒤 다운로드해 주세요.")
                    threading.Thread(target=self._install_models, args=(server, [tag], slot, tag), daemon=True).start()
                    downloading = True
                    return
                # 설치 목록의 표기를 그대로 요청해야 대소문자가 다른 태그도 같은 모델로 고른다.
                name = found or name
                gguf.verify_model(server, name, tags)
            with self._condition:
                if not self.exit_requested.is_set():
                    if slot is None:
                        self.install_note = f"등록 완료 · {name}"
                    else:
                        self._schedule_model("", slot, name)
        except Exception as error:
            # 긴 파일 전송은 창을 닫아도 결과를 볼 수 있게 남긴다. 바로 끝나는 선택은 요청한 화면이 알린다.
            self._progress(str(error) if stream is not None else "")
            raise
        finally:
            if not downloading:
                with self._condition:
                    self.installing = False
                    if stream is not None:
                        self.model_revision += 1

    def _install_models(self, server: str, names: list[str], slot: str = "", choice: str = "") -> None:
        installed = []
        failure = ""
        try:
            for name in names:
                if self.exit_requested.is_set():
                    return
                self._progress(f"{model_profiles.short_name(name)} 다운로드 준비 중")
                model_profiles.pull_model(server, name, self._progress, self.exit_requested.is_set)
                installed.append(model_profiles.short_name(name))
            if choice and not self.exit_requested.is_set():
                gguf.verify_model(server, choice)
        except Exception as error:
            retry = "다시 적용해 보세요." if slot else "모델 준비에서 다시 시도하세요."
            log.exception("모델 설치 실패 · %s", name)
            failure = f"{model_profiles.short_name(name)} 설치 실패 · {error} · {retry}"
        finally:
            with self._condition:
                self.installing = False
                self.model_revision += 1
                self.model_plan = None
                if not self.exit_requested.is_set():
                    # 고른 모델을 받지 못했다면 선택을 바꾸지 않는다.
                    if installed and not (slot and failure):
                        note = ("설치 완료 · " + ", ".join(installed) + "\n" + failure).strip()
                        self._schedule_model(note, slot, choice)
                    else:
                        self.install_note = failure

    def action(self, data: dict) -> None:
        action, request_id = data.get("action"), data.get("id")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
            raise ValueError("요청 번호를 확인할 수 없어요. 화면을 새로 열어 주세요.")
        with self._condition:
            if request_id in self.requests:
                return
            if action == "quit":
                self.phase = "closing"
                self.exit_requested.set()
                self.start_requested.set()
                self.close()
            elif action == "vision" and type(data.get("ocr")) is bool:
                self._check_model_change()
                self.model_choices = dict(self.model_choices)
                if data["ocr"]:
                    self.model_choices["vision"] = "ocr"
                else:
                    self.model_choices.pop("vision", None)
                self.state_version += 1
                self._schedule_model("")
            elif action == "prepare_file":
                self._check_model_change()
                kind = data.get("kind")
                labels = {"embedding": "임베딩 모델", "vision": "시각 모델", "browser": "브라우저"}
                if not isinstance(kind, str) or kind not in labels:
                    raise ValueError("준비할 항목을 확인하세요.")
                if kind != "browser" and self.phase != "ready":
                    raise ValueError("모델 파일은 앱을 다시 열고 Baby를 시작하기 전에 준비하세요.")
                label = labels[kind]
                self.installing = True
                self.install_note = f"{label} 준비 중"
                threading.Thread(target=self._prepare_file, args=(kind, label), daemon=True).start()
            elif action == "prepare_models" and self.phase in ("ready", "running"):
                self._check_model_change()
                if not self.model_plan or not self.model_plan[1] or data.get("names") != self.model_plan[1]:
                    raise ValueError("설치 대상이 바뀌었어요. 모델 준비에서 다시 확인하세요.")
                self.installing = True
                self.install_note = "다운로드 준비 중"
                threading.Thread(target=self._install_models, args=self.model_plan, daemon=True).start()
                self.model_plan = None
            elif action == "start" and self.phase == "ready" and type(data.get("observe")) is bool:
                if self.installing:
                    raise ValueError("설치가 끝난 뒤 시작하세요.")
                omitted = data.get("omit_recent", [])
                first = max(1, len(self.recent) - self.recent_limit + 1)
                if (not isinstance(omitted, list)
                        or any(type(n) is not int or not first <= n <= len(self.recent) for n in omitted)
                        or len(set(omitted)) != len(omitted)):
                    raise ValueError("첫 질문에서 제외할 최근 대화를 다시 선택하세요.")
                if omitted:
                    if self.recent != load_recent_context():
                        self.reload_saved_state()
                        raise ValueError("최근 대화가 바뀌었어요. 제외할 대화를 다시 선택하세요.")
                limit = data.get("send_limit", self.CHAT_LIMIT)
                if type(limit) is not int or limit < 0:
                    raise ValueError("자동 전송 한도는 0 이상의 정수로 정해 주세요.")
                room = data.get("room", "")
                if data.get("lan") is True:
                    if room:
                        raise ValueError("기기 간 연결과 같은 기기 대화방 중 하나만 선택하세요.")
                    self.room = LanRoom(data.get("name", ""), self._enqueue_peer)
                    room = "기기 간 직접 연결"
                else:
                    self.room = ChatRoom.join(room, data.get("name", ""))
                if self.room:
                    try:
                        peers = self.room.peers()
                    except OSError:
                        self.room.close()
                        raise
                    self.chat = dict(room=room.strip(), name=self.room.name, peers=peers, paused=False, used=0, limit=limit)
                self.recent_selection = RecentSelection(self.recent, tuple(sorted(omitted))) if omitted else None
                self.observe = data["observe"]
                # 웹 권한은 백업에서 가져오지 않고 이번 실행에만 적용한다.
                self.public_web = self.public_web and data.get("public_web", True) is True
                self.phase = "loading"
                self.start_requested.set()
            elif self.phase != "running" or self._closed:
                raise ValueError("실행 상태가 바뀌었어요. 화면에서 다시 확인해 주세요.")
            elif action == "pause_chat" and self.chat and type(data.get("paused")) is bool:
                if isinstance(self.room, LanRoom):
                    self.room.pause(data["paused"])
                self.chat["paused"] = data["paused"]
                self._condition.notify_all()
            elif action in ("lan_cancel", "lan_approve", "lan_drop", "lan_connect") and isinstance(self.room, LanRoom):
                if action == "lan_connect":
                    self.room.connect(data.get("code"))
                else:
                    self.room.decide(action, data.get("link"))
                self._condition.notify_all()
            elif action == "settings":
                if self.settings_request is not None or data.get("base") != self.state.get("settings", {}):
                    raise ValueError("다른 변경이 있습니다. 적용된 값을 확인하고 다시 시도해 주세요.")
                self.settings_request = checked(data.get("values"), self.specs)
                self.settings_error = ""
                self._condition.notify_all()
            elif isinstance(action, str) and action in Control.__members__:
                if action == "stop_playroom" and (self.activity or self._messages or data.get("turn") != self.turn):
                    raise ValueError("다음 작업이 시작됐어요. 지금 진행 중인 작업을 확인해 주세요.")
                if action == "screen_off":
                    # 권한 회수는 대기 중인 대화보다 앞선다. 앞서 접수한 켜기가 뒤늦게 적용되지 않게 한다.
                    self._messages = [item for item in self._messages
                                      if item[0] not in (Control.screen_on, Control.screen_off)]
                    self._messages.insert(0, (Control.screen_off, "", ""))
                elif action == "screen_on" and any(m is Control.screen_off for m, _, _ in self._messages):
                    raise ValueError("화면 관찰 권한을 끄는 중이에요. 꺼진 뒤 다시 켜세요.")
                elif len(self._messages) >= 32:
                    raise ValueError("기다리는 작업이 많아요. 잠시 뒤 다시 시도해 주세요.")
                else:
                    self._messages.append((Control[action], "", ""))
                self._condition.notify_all()
            elif action == "send":
                message = data.get("text")
                if not isinstance(message, str) or not message.strip():
                    raise ValueError("보낼 내용을 입력해 주세요.")
                message = message.strip()
                message.encode("utf-8")
                speaker = speaker_name(data.get("speaker", ""))
                if len(self._messages) >= 32:
                    raise ValueError("기다리는 메시지가 많아요. 잠시 뒤 다시 보내 주세요.")
                if data.get("typed") is True:
                    # 전송을 마친 글을 다음 메시지를 작성 중이라는 단서로 쓰지 않는다.
                    self._presence = ("focused", time.monotonic())
                self._messages.append((message, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), speaker))
                self._condition.notify_all()
            elif action == "cancel" and self.activity and data.get("turn") == self.turn:
                self.cancel = True
            else:
                raise ValueError("지금은 이 작업을 할 수 없어요.")
            self.requests.append(request_id)

    def invite(self, ip: str) -> dict:
        with self._condition:
            if self.phase != "running" or self._closed or not isinstance(self.room, LanRoom):
                raise ValueError("기기 간 직접 연결을 선택하고 Baby를 시작하세요.")
            return self.room.invite(ip)

    def close(self) -> None:
        with self._condition:
            super().close()
            if isinstance(self.room, LanRoom):
                self.room.close()

    def _enqueue_peer(self, name: str, text: str, route: str = "") -> bool:
        with self._condition:
            if self._closed or self.chat["paused"] or len(self._messages) >= 32:
                return False
            if route and self.room.routes().get(name) != route:
                return False
            item = (text, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name)
            # 같은 이름·시각·본문을 사람이 입력해도 해당 대화방으로 답하지 않는다.
            self._peer_sources[id(item)] = route
            self._messages.append(item)
            self._condition.notify_all()
            return True

    @staticmethod
    def _channel(source: str | None) -> str:
        return "app" if source is None else "direct" if source else "room"

    def _pending_text(self, item: tuple[str | Control, str, str]) -> str:
        message, _, speaker = item
        if isinstance(message, Control):
            return message.value
        if not speaker:
            return message
        # 직접 옮긴 말과 실제 수신한 말이 같아도 대기·실패 화면에서 출처를 구분한다.
        channel = self._channel(self._peer_sources.get(id(item)))
        label = {"app": "직접 입력", "room": "같은 기기", "direct": "기기 간 연결"}[channel]
        return f"{speaker} · {label} · {message}"

    def _take_message(self) -> str | Control:
        source = self._peer_sources.pop(id(self._messages[0]), None)
        self.input_channel = self._channel(source)
        message = super()._take_message()
        self._lan_routes = {self.input_speaker: source} if source else {}
        self.activity = "" if isinstance(message, Control) else "user"
        self.turn += 1
        return message

    def _listen(self) -> None:
        # 메인 루프는 이미 기다리는 입력을 우선한다. 다음 말은 차례가 올 때까지 수신함에 둔다.
        with self._condition:
            while not self._closed:
                if not self.chat["paused"]:
                    try:
                        if not self._messages and (item := self.room.receive()):
                            self._enqueue_peer(*item)
                        # 막 가입한 상대가 보낸 첫 말에도 바로 답할 수 있게 수신 뒤에 명단을 읽는다.
                        self.chat["peers"] = self.room.peers()
                    except OSError as error:
                        self.chat["paused"] = True
                        self.report("error", f"대화방 연결을 멈췄어요. {error}")
                self._condition.wait(0.5)

    def chat_options(self) -> dict:
        with self._condition:
            if not self.chat:
                return {}
            # 앱에서 같은 이름을 직접 적은 것만으로는 다른 실행에 답을 보내지 않는다.
            info = {k: v for k, v in self.chat.items() if k != "room"}
            if self._closed:
                info["paused"] = True
            if isinstance(self.room, LanRoom):
                # 추론 중 연결이 끊기고 같은 이름이 새로 등록돼도 이전 상대에게 쓴 말을 넘기지 않는다.
                routes = self.room.routes()
                if not self.activity:
                    self._lan_routes.clear()
                for name, link in routes.items():
                    self._lan_routes.setdefault(name, link)
                info["peers"] = sorted(name for name, link in routes.items() if self._lan_routes[name] == link)
            replying = (self.input_channel != "app" and self.activity == "user"
                        and self.input_speaker in info["peers"])
            info["reply_to"] = self.input_speaker if replying else ""
            return info

    def deliver(self, recipient: str, text: str) -> bool:
        with self._condition:
            if not self.chat:
                return False
            if self.chat["paused"] or self._closed:
                raise ValueError("대화방 연결이 멈춰 있어요.")
            if self.chat["limit"] and self.chat["used"] >= self.chat["limit"]:
                raise ValueError("이번 실행의 대화방 전송 한도를 다 썼어요.")
            room = self.room
            if not isinstance(room, LanRoom):
                if recipient not in self.chat["peers"]:
                    return False
                room.send(recipient, text)
                self.chat["used"] += 1
                return True
            route = self._lan_routes.get(recipient)
            if not route:
                return False
            self.chat["used"] += 1
        # 상대 수신함의 응답을 기다리는 동안에도 중단과 연결 해제가 가능해야 한다.
        try:
            room.send(recipient, text, route)
        except DeliveryUnknown:
            raise  # 이미 도착했을 수 있는 말은 한도에 포함한다.
        except (ValueError, OSError):
            with self._condition:
                self.chat["used"] -= 1
            raise
        return True

    def cancellation_requested(self) -> bool:
        with self._condition:
            return self.cancel

    def requested_settings(self) -> dict | None:
        with self._condition:
            return self.settings_request

    def wait(self, timeout: float) -> bool:
        with self._condition:
            self.activity = ""
            self.reasoning = None
            # 마지막 중단 확인과 상태 저장 사이에 받은 요청도 다음 대화 전에 처리한다.
            room = self.state.get("playroom", {})
            if self.cancel and (room.get("tab_open") or room.get("repeat_seconds")):
                self._messages.insert(0, (Control.stop_playroom, "", ""))
            self.cancel = False
            # 설정 변경은 쉬는 중에는 즉시 받고, 진행 중인 추론이나 쓰기는 중단하지 않는다.
            return self._condition.wait_for(
                lambda: self.model_pending or self.settings_request is not None or self.should_interrupt_idle(), timeout
            )

    def report(self, kind: str, value: object) -> None:
        with self._condition:
            if kind == "state":
                if self.phase == "running":
                    old_body = self.state.get("body_state", {})
                    body = value["body_state"]
                    if value.get("wake"):
                        self.report("wake", {**value["wake"], "body": body})
                    elif (body["asleep"], body["sleep_source"]) != (old_body.get("asleep"), old_body.get("sleep_source")):
                        self.report("notice", "잠들었어요." if body["asleep"] else "깨어났어요.")
                    if self.state.get("eyes_enabled") != value["eyes_enabled"]:
                        self.report("notice", "화면 관찰 권한을 켰어요." if value["eyes_enabled"] else "화면 관찰 권한을 껐어요.")
                # 다음 추론에서 미독 여부 등을 갱신해도 이미 보낸 시점의 기록은 유지한다.
                if all(isinstance(value.get(key), (int, float)) for key in ("valence", "mood")):
                    # 쉬는 동안에도 상태는 변한다. 직전 작업이 계속된 것처럼 연결하지 않는다.
                    self.trend_count += 1
                    turn = self.turn if self.activity and not value.get("wake") else None
                    self.trend.append((datetime.now().isoformat(timespec="seconds"), turn,
                                       value["valence"], value["mood"], value.get("inference_index") if turn else None,
                                       value.get("after_inference") if turn else None))
                self.state = deepcopy(value)
                self.state_version += 1
                if self.phase == "loading":
                    self.problem = ""
                    self.phase = "running"
                    if isinstance(self.room, ChatRoom):
                        threading.Thread(target=self._listen, daemon=True).start()
            elif kind == "controls":
                self.specs = value
            elif kind == "model_done":
                # 시작할 때 읽은 선택보다 나중에 다른 탭의 등록이 끝날 수 있다.
                if self.model_choices == value:
                    self.model_pending = False
            elif kind == "settings_done":
                self.settings_error = value
                self.settings_request = None
            elif kind == "reasoning":
                # 진행 중인 호출은 다시 접속해도 보이되, 끝난 호출과 중복해 기록하지 않는다.
                self.reasoning = (int(value), time.monotonic())
            elif kind == "activity":
                self.activity = value if value in ("digest", "thought", "cold_review", "observation") else ""
                if self.activity:
                    self._lan_routes.clear()
                    self.turn += 1
            elif kind == "history":
                if value:
                    self.report("history_label", "지난 대화 일부")
                for turn in value:
                    for field, role in (("dad", "user"), ("baby", "baby"), ("notice", "notice")):
                        if turn.get(field):
                            stamp = turn.get("reply_time") if role == "baby" else None
                            end_time = turn.get("reply_end") if role == "baby" else None
                            self._append(role, turn[field], stamp or turn["time"], end_time, turn.get("speaker"))
            else:
                if kind in ("inference", "finish"):
                    self.reasoning = None
                stamp = self.input_time if kind == "user" else ""
                self._append(kind, value, stamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             speaker=self.input_speaker, channel=self.input_channel)

    def _append(self, kind, value, stamp, end_time=None, speaker=None, channel=None):
        self.serial += 1
        event = dict(id=self.serial, turn=self.turn, kind=kind, value=deepcopy(value), time=stamp)
        if kind == "user" and speaker:
            event["speaker"] = speaker
            if channel:
                event["channel"] = channel
        if end_time and end_time != stamp:
            event["end_time"] = end_time
        self.events.append(event)

    def chat_presence(self) -> str:
        with self._condition:
            signal, received = self._presence
            return signal if time.monotonic() - received < self.PRESENCE_TTL else ""

    def snapshot(
        self, since: int, version: int = -1, request_id: str | None = None, *, presence: str | None = None,
    ) -> dict:
        with self._condition:
            if self.phase == "running" and presence in ("focused", "typing"):
                self._presence = (presence, time.monotonic())
            # 대화와 별개로 상태가 갱신된다. 이미 받은 긴 기억·화면 요약은 다시 보내지 않는다.
            snapshot = dict(
                phase=self.phase, installing=self.installing, install_note=self.install_note,
                model_choices=dict(self.model_choices), model_pending=self.model_pending,
                local_models=self.local_models, model_revision=self.model_revision,
                model_files=dict(embedding=model_loading.EMBEDDING_MODEL_NAME,
                                 vision=model_loading.VLM_MODEL_PATH),
                activity=self.activity,
                settings_pending=self.settings_request is not None,
                settings_error=self.settings_error,
                reasoning=(
                    dict(index=self.reasoning[0], seconds=int(time.monotonic() - self.reasoning[1]))
                    if self.reasoning else None
                ),
                turn=self.turn,
                problem=self.problem,
                version=self.state_version,
                accepted=request_id if request_id in self.requests else None,
                observe=self.observe,
                remote=self.remote, public_web=self.public_web,
                chat_limit_default=self.CHAT_LIMIT, chat=deepcopy(self.chat),
                lan=self.room.snapshot() if isinstance(self.room, LanRoom) else None,
                pending=[self._pending_text(item) for item in self._messages],
                pending_control=next((m.value for m, _, _ in self._messages if isinstance(m, Control)), ""),
                screen_pending=next((m.name for m, _, _ in self._messages
                                     if m in (Control.screen_on, Control.screen_off)), ""),
                cancel=self.cancel,
                events=[e for e in self.events if e["id"] > since],
            )
            if self.settings_request is not None:
                snapshot["pending_settings"] = self.settings_request
            if snapshot["lan"]:
                snapshot["chat"]["peers"] = sorted(p["name"] for p in snapshot["lan"]["links"] if p["active"])
            if version != self.state_version:
                snapshot["state"] = self.state
                snapshot["controls"] = self.specs
                if self.phase == "ready":
                    snapshot["saved_conditions"] = saved_conditions(self.state.get("settings", {})) + [
                        f"시각 모델 {state} {model_profiles.short_name(self.model_choices[slot])}"
                        for slot, state in (("on", "켤 때"), ("off", "끌 때")) if self.model_choices[slot]
                    ]
                    if self.model_choices.get("vision") == "ocr":
                        snapshot["saved_conditions"].append("글자 인식(OCR)만 사용")
                    snapshot["recent"] = self.recent
                    snapshot["recent_limit"] = self.recent_limit
            return snapshot

    def run(self) -> None:
        # 모델·화면 처리는 원래와 같은 메인 스레드에서만 실행한다.
        self.start_requested.wait()
        if not self.exit_requested.is_set():
            try:
                from main import main_loop

                main_loop(ui=self, eyes_enabled=self.observe, recent_selection=self.recent_selection)
            except Exception as error:
                with self._condition:
                    log.exception("Baby 시작·실행 실패")
                    self.problem = f"{type(error).__name__} · {error}"
                    # 종료 중 저장 실패도 화면에서 확인할 때까지 남긴다.
                    self.exit_requested.clear()
                    self.phase = "failed"
                    self.close()
                self.exit_requested.wait()
        with self._condition:
            if self.room:
                self.room.close()
            self.phase = "closed"
        self.seen_exit.wait(4)
