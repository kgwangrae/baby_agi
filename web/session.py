"""한 번 실행한 Baby를 여러 탭에서 본다. 화면을 새로 열어도 입력과 추론은 반복하지 않는다."""

from collections import deque
from copy import deepcopy
from datetime import datetime
import os
import threading
import time
from urllib.parse import urlsplit

import model_profiles
from experiment import checked, saved_conditions
from interaction import InputQueue, RecentSelection, load_recent_context
from tools import parse_emotion_prediction
from web import gguf
from web.records import read_object


class Session(InputQueue):
    def __init__(self) -> None:
        super().__init__()
        self.start_requested = threading.Event()
        self.exit_requested = threading.Event()
        self.seen_exit = threading.Event()
        self.phase = "ready"
        self.activity = ""
        self.state_version = -1
        self.recent_selection: RecentSelection | None = None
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
        self.installing = False
        self.install_note = ""
        self.model_choice = ""
        self.model_pending = False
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
                if "previous_expected_emotions" in self.state:
                    self.state["previous_expected_emotions"] = parse_emotion_prediction(self.state["previous_expected_emotions"])
                self.recent = load_recent_context()
            except (OSError, ValueError, RuntimeError) as error:
                self.problem = str(error)
            self.observe = self.state.get("eyes_enabled") is True
            self.state_version += 1

    def trend_snapshot(self):
        with self._condition:
            return {"points": list(self.trend), "total": self.trend_count}

    def plan_models(self) -> list[str]:
        with self._condition:
            if self.installing or self.phase not in ("ready", "running"):
                raise ValueError("현재는 설치 목록을 확인할 수 없어요.")
        plan = model_profiles.missing_models()
        with self._condition:
            if self.installing or self.phase not in ("ready", "running"):
                raise ValueError("실행 상태가 바뀌었어요. 모델 준비에서 다시 확인하세요.")
            self.model_plan = plan
        return plan[1]

    def _check_model_change(self) -> None:
        if self.installing or self.phase not in ("ready", "running") or (self.phase == "running" and self.model_pending):
            raise ValueError("모델 준비나 전환이 끝난 뒤 다시 시도하세요.")

    def _schedule_model(self, name: str, note: str) -> None:
        self.model_choice = name
        self.model_plan = None
        self.install_note = note
        self.model_pending = True
        self._condition.notify_all()

    def requested_model(self) -> str | None:
        with self._condition:
            return self.model_choice if self.model_pending and not self._closed else None

    def _progress(self, note: str) -> None:
        with self._condition:
            self.install_note = note

    def use_gguf(self, name: str = "", *, stream=None, length: int = 0) -> None:
        # 목록 조회와 파일 전송 동안에도 다른 탭의 대화·상태 확인은 계속된다.
        server = gguf.local_url()
        with self._condition:
            self._check_model_change()
            self.installing = True
            self.model_plan = None
            self.install_note = "모델 확인 중"
        try:
            if stream is not None:
                name = gguf.register(server, stream, length, self._progress, self.exit_requested.is_set)
            elif name:
                gguf.verify_model(server, name)
            with self._condition:
                if not self.exit_requested.is_set():
                    self._schedule_model(name, "")
        except Exception as error:
            self._progress(f"모델을 바꾸지 못했어요. {error}")
            raise
        finally:
            with self._condition:
                self.installing = False

    def _install_models(self, server: str, names: list[str]) -> None:
        installed = []
        failure = ""
        try:
            for name in names:
                if self.exit_requested.is_set():
                    return
                self._progress(f"{model_profiles.short_name(name)} 다운로드 준비 중")
                model_profiles.pull_model(server, name, self._progress, self.exit_requested.is_set)
                installed.append(model_profiles.short_name(name))
        except Exception as error:
            failure = f"{model_profiles.short_name(name)} 설치 실패 · {error} · 모델 준비에서 다시 시도하세요."
        finally:
            with self._condition:
                self.installing = False
                self.model_plan = None
                if not self.exit_requested.is_set():
                    if installed:
                        self._schedule_model("", ("설치 완료 · " + ", ".join(installed) + "\n" + failure).strip())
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
            elif action == "prepare_models" and self.phase in ("ready", "running"):
                self._check_model_change()
                if self.model_choice:
                    raise ValueError("GGUF 모델에서 기본 설정으로 돌아간 뒤 다운로드하세요.")
                if not self.model_plan or not self.model_plan[1] or data.get("names") != self.model_plan[1]:
                    raise ValueError("설치 대상이 바뀌었어요. 모델 준비에서 다시 확인하세요.")
                self.installing = True
                self.install_note = "다운로드 준비 중"
                threading.Thread(target=self._install_models, args=self.model_plan, daemon=True).start()
                self.model_plan = None
            elif action == "start" and self.phase == "ready" and type(data.get("observe")) is bool:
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
                self._messages.append(message)
                self._condition.notify_all()
            elif action == "cancel" and self.activity and data.get("turn") == self.turn:
                self.cancel = True
            else:
                raise ValueError("지금은 이 작업을 할 수 없어요.")
            self.requests.append(request_id)

    def _take_message(self) -> str:
        # 버튼 명령이 앞뒤 대화에 합쳐지지 않도록 전송 단위로 처리한다.
        message = self._messages.pop(0)
        self.activity = "user"
        self.turn += 1
        return message

    def cancellation_requested(self) -> bool:
        with self._condition:
            return self.cancel

    def has_pending_input(self) -> bool:
        with self._condition:
            return self.cancel or super().has_pending_input()

    def should_interrupt_idle(self) -> bool:
        with self._condition:
            return self.cancel or super().should_interrupt_idle()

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
                if self.model_choice == value:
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
                            self._append(role, turn[field], turn["time"])
            else:
                if kind in ("inference", "finish"):
                    self.reasoning = None
                self._append(kind, value, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def _append(self, kind, value, stamp):
        self.serial += 1
        self.events.append(dict(id=self.serial, turn=self.turn, kind=kind, value=deepcopy(value), time=stamp))

    def snapshot(self, since: int, version: int = -1, request_id: str | None = None) -> dict:
        with self._condition:
            # 대화와 별개로 상태가 갱신된다. 이미 받은 긴 기억·화면 요약은 다시 보내지 않는다.
            snapshot = dict(
                phase=self.phase, installing=self.installing, install_note=self.install_note,
                model_choice=self.model_choice, model_pending=self.model_pending,
                local_models=self.local_models,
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
                pending=list(self._messages),
                cancel=self.cancel,
                events=[e for e in self.events if e["id"] > since],
            )
            if version != self.state_version:
                snapshot["state"] = self.state
                snapshot["controls"] = self.specs
                if self.phase == "ready":
                    snapshot["saved_conditions"] = saved_conditions(self.state.get("settings", {}))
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
                    self.problem = f"{type(error).__name__} · {error}"
                    # 종료 중 저장 실패도 화면에서 확인할 때까지 남긴다.
                    self.exit_requested.clear()
                    self.phase = "failed"
                    self.close()
                self.exit_requested.wait()
        with self._condition:
            self.phase = "closed"
        self.seen_exit.wait(4)
