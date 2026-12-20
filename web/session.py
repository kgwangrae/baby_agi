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
from experiment import checked, saved_conditions, saved_settings
from interaction import InputQueue, RecentSelection, load_recent_context
from tools import parse_emotion_prediction, replace_state_file
from web import archive, gguf
from web.records import read_object


class Session(InputQueue):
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
            try:
                self.state = read_object("runtime_state.json")
                if "settings" in self.state:
                    self.state["settings"] = saved_settings(self.state["settings"])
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

    def change_storage(self, scope: str, version: int, source=None) -> dict:
        # 다른 탭에서 시작한 모델 설치가 복원한 선택을 뒤늦게 덮지 않게 한다.
        # 실행 폴더 교체는 서버가 직렬화한다. 압축을 푸는 동안에도 상태 조회는 열어 둔다.
        runtime = "runtime" in archive.groups(scope)
        with self._condition:
            self.verify_storage(version)
            if runtime and self.installing:
                raise ValueError("모델 준비가 끝나면 몸 상태와 모델 선택을 바꿀 수 있어요.")
            self._changing_runtime = runtime
        try:
            notice = archive.change(scope, source)
            with self._condition:
                if runtime:
                    self.model_pending = False
                    self.model_plan = None
                    self.install_note = ""
                self.reload_saved_state()
                return dict(self.snapshot(0), storage_notice=notice)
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
            raise ValueError("모델 준비나 전환이 끝난 뒤 다시 시도하세요.")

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
            with TemporaryFile() as errors, subprocess.Popen(
                [sys.executable, str(script), kind], stderr=errors, stdout=subprocess.DEVNULL,
            ) as process:
                while process.poll() is None:
                    if self.exit_requested.wait(0.3):
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                        return
                if process.returncode:
                    errors.seek(max(0, errors.tell() - 8192))
                    raise RuntimeError(errors.read().decode(errors="replace"))
        except Exception:
            log.exception("%s 준비 실패", label)
            note = f"{label} 준비 실패 · 연결과 저장 공간을 확인하세요. 자세한 내용은 technical_logs/baby.log에 있어요."
        finally:
            with self._condition:
                self.installing = False
                self.install_note = note

    def _progress(self, note: str) -> None:
        with self._condition:
            self.install_note = note

    def choose_model(
        self, slot: str | None, name: str = "", *, download: bool = False, stream=None, length: int = 0,
    ) -> None:
        """화면 관찰을 켤 때(on)나 끌 때(off) 쓸 모델을 정한다. 빈 이름은 장비 기준 선택이다."""
        # 여러 모델을 등록할 때는 적용할 슬롯을 지정하지 않는다.
        if slot not in model_profiles.SLOTS and not (slot is None and stream is not None):
            raise ValueError("화면 관찰을 켤 때와 끌 때 중 어느 쪽에 쓸지 골라 주세요.")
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
            elif action == "prepare_file" and self.phase == "ready":
                self._check_model_change()
                kind = data.get("kind")
                if kind not in ("embedding", "vision"):
                    raise ValueError("준비할 모델을 확인하세요.")
                label = "임베딩 모델" if kind == "embedding" else "시각 모델"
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
                    raise ValueError("모델 준비가 끝난 뒤 시작하세요.")
                omitted = data.get("omit_recent", [])
                if (not isinstance(omitted, list)
                        or any(type(n) is not int or not 1 <= n <= len(self.recent) for n in omitted)
                        or len(set(omitted)) != len(omitted)):
                    raise ValueError("첫 질문에서 제외할 최근 대화를 다시 선택하세요.")
                if omitted:
                    if self.recent != load_recent_context():
                        self.reload_saved_state()
                        raise ValueError("최근 대화가 바뀌었어요. 제외할 대화를 다시 선택하세요.")
                    self.recent_selection = RecentSelection(self.recent, tuple(sorted(omitted)))
                self.observe = data["observe"]
                self.phase = "loading"
                self.start_requested.set()
            elif self.phase != "running" or self._closed:
                raise ValueError("실행 상태가 바뀌었어요. 화면에서 다시 확인해 주세요.")
            elif action == "settings":
                if self.settings_request is not None or data.get("base") != self.state.get("settings", {}):
                    raise ValueError("다른 변경이 있습니다. 적용된 값을 확인하고 다시 시도해 주세요.")
                self.settings_request = checked(data.get("values"), self.specs)
                self.settings_error = ""
                self._condition.notify_all()
            elif action == "send":
                message = data.get("text")
                if not isinstance(message, str) or not message.strip():
                    raise ValueError("보낼 내용을 입력해 주세요.")
                message = message.strip()
                message.encode("utf-8")
                if len(self._messages) >= 32:
                    raise ValueError("기다리는 메시지가 많아요. 잠시 뒤 다시 보내 주세요.")
                if data.get("typed") is True:
                    # 전송을 마친 글을 다음 메시지를 작성 중이라는 단서로 쓰지 않는다.
                    self._presence = ("focused", time.monotonic())
                self._messages.append((message, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                self._condition.notify_all()
            elif action == "cancel" and self.activity and data.get("turn") == self.turn:
                self.cancel = True
            else:
                raise ValueError("지금은 이 작업을 할 수 없어요.")
            self.requests.append(request_id)

    def _take_message(self) -> str:
        # 버튼 명령이 앞뒤 대화에 합쳐지지 않도록 전송 단위로 처리한다.
        message = super()._take_message()
        self.activity = "user"
        self.turn += 1
        return message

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
                    if (body["asleep"], body["sleep_source"]) != (old_body.get("asleep"), old_body.get("sleep_source")):
                        self.report("notice", "잠들었어요." if body["asleep"] else "깨어났어요.")
                    if self.state.get("eyes_enabled") != value["eyes_enabled"]:
                        self.report("notice", "화면 관찰을 켰어요." if value["eyes_enabled"] else "화면 관찰을 껐어요.")
                # 다음 추론에서 미독 여부 등을 갱신해도 이미 보낸 시점의 기록은 유지한다.
                if all(isinstance(value.get(key), (int, float)) for key in ("valence", "mood")):
                    # 쉬는 동안에도 상태는 변한다. 직전 작업이 계속된 것처럼 연결하지 않는다.
                    self.trend_count += 1
                    turn = self.turn if self.activity else None
                    self.trend.append((datetime.now().isoformat(timespec="seconds"), turn,
                                       value["valence"], value["mood"]))
                self.state = deepcopy(value)
                self.state_version += 1
                if self.phase == "loading":
                    self.problem = ""
                    self.phase = "running"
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
                self.activity = value if value in ("digest", "thought", "cold_review") else ""
                if self.activity:
                    self.turn += 1
            elif kind == "history":
                if value:
                    self.report("history_label", "지난 대화 일부")
                for turn in value:
                    for field, role in (("dad", "user"), ("baby", "baby"), ("notice", "notice")):
                        if turn.get(field):
                            stamp = turn.get("reply_time") if role == "baby" else None
                            end_time = turn.get("reply_end") if role == "baby" else None
                            self._append(role, turn[field], stamp or turn["time"], end_time)
            else:
                if kind in ("inference", "finish"):
                    self.reasoning = None
                stamp = self.input_time if kind == "user" else ""
                self._append(kind, value, stamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def _append(self, kind, value, stamp, end_time=None):
        self.serial += 1
        event = dict(id=self.serial, turn=self.turn, kind=kind, value=deepcopy(value), time=stamp)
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
                remote=self.remote,
                pending=[message for message, _ in self._messages],
                cancel=self.cancel,
                events=[e for e in self.events if e["id"] > since],
            )
            if version != self.state_version:
                snapshot["state"] = self.state
                snapshot["controls"] = self.specs
                if self.phase == "ready":
                    snapshot["saved_conditions"] = saved_conditions(self.state.get("settings", {})) + [
                        f"화면 관찰 {state} {model_profiles.short_name(self.model_choices[slot])}"
                        for slot, state in (("on", "켤 때"), ("off", "끌 때")) if self.model_choices[slot]
                    ]
                    snapshot["recent"] = self.recent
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
            self.phase = "closed"
        self.seen_exit.wait(4)
