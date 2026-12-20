from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from itertools import groupby
from pathlib import Path
from typing import Any

import custom_tools
import experiment
from technical_log import log
import config
import model_loading
import model_profiles
import play_files
import play_python
from activity_log import ActivityLog, source_identity
from embedding_input import embedding_mode
from body import BodyState
from drawer import SELF_RECORD_KEYS, TOOLS, drawer_exposure, lookup_hint, tool_id
from play_browser import BrowserUnavailable
from playroom import Playroom
from emotion import EmotionEngine
from interaction import (
    Control, DeliveryUnknown, InputQueue, RecentSelection, RECENT_CONTEXT_FIELD_CHARS,
    RECENT_CONTEXT_MAX_TURNS, RECENT_CONTEXT_PATH,
    load_recent_context as _load_recent_context, recent_field, spoken_by,
)
from memory import FactNotepad, MemoryManager, MemoryRetrieval, RetrievedMemory
from notes import NOTE_WRITES, change_note, note_changes, note_edit_matches, read_note, retained_search, search_notes
from perception import VisualObserver
from reasoning import ReasoningEngine, Stimulus
from rest import ActivityClock, RestScheduler, SleepRecord
from tools import (
    SELF_RECORD_READS,
    calculate_math, clean_record_text, emotion_scores, excerpt, format_emotion_score, has_forbidden_han,
    parse_complete_json_object, parse_emotion_prediction,
    replace_state_file, runtime_fields, write_fact,
)

MAIN_LOOP_INTERVAL = 15
MEMORY_STORE_AROUSAL_THRESHOLD = 0.2
MEMORY_STORE_SURPRISE_THRESHOLD = 0.3
RUNTIME_STATE_PATH = Path("runtime_state.json")
INNER_EVENT_LIFETIME = 300.0  # 꿈과 최근 내부 활동의 짧은 표시 흔적(초).
DREAM_RETENTION_SURPRISE = 0.55

# 쓰기는 요청과 결과를 기록해 중단 후에도 같은 변경을 반복하지 않는다.
WRITE_TOOLS = NOTE_WRITES | {"write_file", "write_fact", "edit_tool", "write_diary_file"}
SELF_RECORD_TOOLS = SELF_RECORD_READS | frozenset(SELF_RECORD_KEYS)
MAX_DAILY_DIARY_BYTES = 1_000_000
MAX_DIARY_ENTRY_CHARS = 2_000
MAX_DIARY_READ_CHARS = 3_000
DIARY_LIST_PAGE_SIZE = 10

STEP_THOUGHT_CHARS = 500


@dataclass
class ToolResult:
    name: str
    args: Any
    status: str  # success / error / blocked (미실행) / unknown (일부 반영 가능)
    result: str

    def result_summary(self) -> str:
        # 읽은 기록의 출처만 남기고 과거의 자기 서술을 새 사건에 복사하지 않는다.
        if self.name in SELF_RECORD_READS and self.status == "success":
            return self.result.partition("\n")[0]
        if self.name == "python" and self.status == "error":
            # 오류를 고치기 위한 코드는 정서 평가와 사건 기억에 다시 넣지 않는다.
            return self.result.partition(play_python.SOURCE_LINE)[0]
        return self.result


@dataclass
class RuntimeState:
    previous_expected_emotions: dict[str, float] | None = None
    previous_inner_monologue: str = ""
    last_response: str = ""
    last_notice: str = ""
    last_user_message: str = ""
    eyes_enabled: bool = True
    automatic_model: bool = False
    model_label: str = ""
    model_info: str = ""  # 실행할 장비에서 다시 결정한다.
    # 시각 모델을 켤 때·끌 때 직접 고른 로컬 모델. 빈 값은 장비 기준 선택이다.
    model_choices: dict[str, str] = field(default_factory=lambda: model_profiles.slot_choices(None))
    # 실행 중에는 실험에서 정한 수만큼 문답을 참고한다. 파일에는 재시작용으로 최근 8건만 남긴다.
    recent_turns: list[dict[str, str]] | None = field(default=None, repr=False)
    # 대화·자율 활동의 중간 과정은 같은 실행에서만 짧게 잇는다. 복구 파일이나 사건 DB에는 쓰지 않는다.
    recent_activity: deque[tuple[float, dict]] = field(default_factory=deque)
    clock: ActivityClock = field(default_factory=ActivityClock)
    # 원문을 요청했다면 그 번호도 결과와 함께 첫 정상 판단까지 보관한다.
    unread_recall: tuple[str, list[RetrievedMemory]] | None = None
    last_inner_event: dict[str, Any] = field(default_factory=dict)
    inner_event_expires_at: float = 0.0
    recall_cue: str = ""  # 현재 생각의 검색 단서. 지속되는 대화 기록과 분리한다.
    recall_cue_from_dream: bool = False
    recall_cue_expires_at: float | None = None  # 잠결의 단서만 시간에 따라 사라진다.
    last_activity: str = "rest"
    emotion_token: str = ""
    surprise: float = 0.0
    last_visual_summary: str = ""
    last_visual_time: str = ""
    arousal: float = 0.0
    valence: float = 0.0
    mood: float = 0.0
    playroom: Playroom = field(default_factory=Playroom)
    body_state: BodyState = field(default_factory=BodyState)
    burden: float | None = None
    # 실제 도구 반환값은 정상 추론이 읽을 때까지 보존합니다. 꿈의 해석과는 별개입니다.
    last_experience: dict[str, Any] = field(default_factory=dict)
    # 도중에 다른 도구를 써도 끝내지 못한 작업의 쓰기 결과를 잊지 않는다.
    pending_writes: dict[str, str] = field(default_factory=dict)
    settings: dict[str, float] = field(default_factory=dict)
    setting_log: list[dict] = field(default_factory=list)

    def record_visual_input(self, summary: str) -> None:
        # 상태 화면을 새로 그리거나 캡처에 실패해도 이전 요약의 시각은 바뀌지 않는다.
        self.last_visual_summary = summary
        self.last_visual_time = time.strftime("%Y-%m-%d %H:%M:%S")
        if self.playroom.target:
            self.playroom.last_forwarded = summary

    @classmethod
    def load(cls, file_path: Path = RUNTIME_STATE_PATH) -> "RuntimeState":
        try:
            with file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read state file {file_path}: {error}") from error

        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {file_path}.")

        burden = data.get("burden")
        if isinstance(burden, bool) or not isinstance(burden, (int, float)) or not 0.0 <= burden <= 1.0:
            burden = None
        last_experience, setting_log, pending_writes = runtime_fields(data, file_path)

        arousal = max(0.0, min(1.0, BodyState.coerce_float(data.get("arousal", 0.0))))
        valence = max(-1.0, min(1.0, BodyState.coerce_float(data.get("valence", 0.0))))
        mood = max(-1.0, min(1.0, BodyState.coerce_float(data.get("mood", 0.0))))
        surprise = BodyState.coerce_float(data.get("surprise", 0.0))

        eyes_enabled = BodyState.coerce_bool(data.get("eyes_enabled", True), True)
        # 화면을 끈 것만으로 수동 수면을 새로 만들지 않는다. 몸 상태가 수면의 기준이다.
        body_state = BodyState.from_dict(data.get("body_state"))

        # 지난 꿈의 표시용 흔적은 재시작 뒤 새 자극으로 복원하지 않는다.
        return cls(
            previous_expected_emotions=parse_emotion_prediction(data.get("previous_expected_emotions")),
            previous_inner_monologue=clean_record_text(str(data.get("last_inner_monologue", ""))),
            last_response=clean_record_text(str(data.get("last_response", ""))),
            last_notice=clean_record_text(str(data.get("last_notice", ""))),
            last_user_message=clean_record_text(str(data.get("last_user_message", ""))),
            eyes_enabled=eyes_enabled,
            model_choices=model_profiles.slot_choices(data.get("model_choices")),
            emotion_token=str(data.get("emotion_token", "")),
            surprise=surprise,
            last_visual_summary=clean_record_text(str(data.get("last_visual_summary", ""))),
            last_visual_time=str(data.get("last_visual_time", "")),
            arousal=arousal,
            valence=valence,
            mood=mood,
            body_state=body_state,
            burden=burden,
            last_experience=_saved_experience(last_experience),
            pending_writes=pending_writes,
            playroom=Playroom.load(data.get("playroom", {})),
            settings=experiment.saved_settings(data.get("settings", {})),
            setting_log=setting_log[-50:],
        )


def main_loop(
    interval_sec: int = MAIN_LOOP_INTERVAL, *, ui: InputQueue, eyes_enabled: bool | None = None,
    recent_selection: RecentSelection | None = None,
) -> None:
    # 기존 상태를 읽을 수 있는지 먼저 확인해 잘못된 초기값으로 실행하지 않는다.
    runtime_state = RuntimeState.load()
    runtime_state.recent_turns = _load_recent_context()
    if eyes_enabled is not None:
        runtime_state.eyes_enabled = eyes_enabled
    notepad = FactNotepad()
    eye = VisualObserver(enabled=runtime_state.eyes_enabled, body_state=runtime_state.body_state)
    print("[System] 임베딩 모델과 정서 기억을 불러오는 중입니다.", flush=True)
    emotion_net = EmotionEngine()
    emotion_net.load_state(runtime_state.arousal, runtime_state.valence, runtime_state.mood)
    print("[System] 사건 기억을 연결하는 중입니다.", flush=True)
    hippocampus = MemoryManager(body_state=runtime_state.body_state, encoder=emotion_net.encoder)
    cortex = ReasoningEngine(body_state=runtime_state.body_state)
    room = runtime_state.playroom

    def refresh_model(choices: dict[str, str] | None = None) -> None:
        if choices is not None:
            runtime_state.model_choices = model_profiles.slot_choices(choices)
        ocr_only = runtime_state.model_choices.get("vision") == "ocr"
        if room.set_ocr_only(eye, ocr_only):
            ui.report("notice", "글자 인식만 쓰도록 바꿔 시각 모델을 지정한 관찰 예약을 멈췄어요.")
        runtime_state.model_info = cortex.select_model(not ocr_only, choices=runtime_state.model_choices)
        runtime_state.model_label = cortex.model_label
        runtime_state.automatic_model = cortex.automatic_model
        print(f"[System] 추론 모델 · {runtime_state.model_info}", flush=True)

    initial_choices = ui.requested_model()
    refresh_model(initial_choices)
    scheduler = RestScheduler()
    # ZIP을 복원해도 외부 전송은 이번 실행의 선택만 따른다.
    room.browser.public_web = getattr(ui, "public_web", room.browser.public_web)
    owners, specs = experiment.controls(runtime_state.body_state, emotion_net, hippocampus, scheduler, cortex, room)
    experiment.apply(owners, specs, runtime_state.settings)
    room.configure(runtime_state.settings)
    if runtime_state.settings:
        print("[System] 저장된 실험 설정 · " + " · ".join(experiment.saved_conditions(runtime_state.settings)))

    print(
        "\n[System] 시작 상태: "
        f"State={'sleeping' if runtime_state.body_state.asleep else 'awake'}, "
        f"screen={'on' if eye.enabled else 'off'}, "
        f"fatigue={runtime_state.body_state.fatigue:.2f}, "
        f"arousal={runtime_state.body_state.arousal:.2f}."
    )

    journal = ActivityLog({
        **source_identity(), "model": cortex.model_name, "model_choices": runtime_state.model_choices,
        "embedding_model": model_loading.EMBEDDING_MODEL_NAME,
        "embedding_revision": model_loading.LOADED_EMBEDDING_REVISION,
        "requested_embedding_revision": config.EMBEDDING_MODEL_REVISION,
        "embedding_view": embedding_mode(),
        "emotion_embedding_view": embedding_mode(emotion=True),
        "embedding_max_tokens": getattr(emotion_net.encoder, "max_seq_length", None),
        "settings": {key: runtime_state.settings.get(key, spec["default"]) for key, spec in specs.items()},
        "limits": _reasoning_limits(cortex),
        "playroom": room.snapshot(),
        "body": runtime_state.body_state.to_dict(),
    })
    trace = journal.event if journal.mode != "off" and not journal.failed else None
    cortex.trace = hippocampus.trace = emotion_net.trace = eye.trace = trace
    eye.capture_notice = lambda text: ui.report("notice", text)

    log_failure_reported = False
    body = runtime_state.body_state
    clock = runtime_state.clock
    sleep = None

    def report(kind: str, value: object) -> None:
        nonlocal log_failure_reported
        if kind == "state" and isinstance(value, dict):
            # 이 기기에서의 실패는 화면과 활동 기록에만 남긴다. 다음 실행으로 복원하지 않는다.
            value = dict(value, capture_failed=eye.capture_failed, vision_unavailable=not eye.available)
            if sleep and body.asleep:
                value["sleep"] = sleep.snapshot(body)
        journal.event(kind, value)
        if journal.failed and not log_failure_reported:
            log_failure_reported = True
            ui.report("notice", "활동 기록을 저장하지 못했습니다. 저장 폴더를 확인해 주세요. 대화는 계속합니다.")
        # 상세 원문은 파일에만 남기고 화면의 활동 큐는 기존 형식을 유지합니다.
        if kind not in {"cycle_start", "cycle_end"}:
            ui.report(kind, value)

    def publish_model(choices: dict[str, str] | None) -> None:
        if choices is None:
            report("state", _runtime_payload(eye, emotion_net, runtime_state))
            return
        # 다음 대화가 길어져도 재시작할 때 같은 선택으로 돌아오도록 먼저 저장한다.
        report("state", _write_runtime_state(eye, emotion_net, runtime_state))
        ui.report("model_done", choices)

    try:
        hippocampus.finish_archives_if_hot_empty()
    except Exception as error:
        message = f"장기 보관 완료 상태를 갱신하지 못했습니다. {error}"
        report("error", message)
        log.exception(message)

    if journal.mode != "off" and not journal.failed:
        message = f"활동 기록 저장 위치: {journal.directory}"
        print(f"[System] {message}")
        ui.report("notice", message)
    report("controls", specs)
    report("history", runtime_state.recent_turns)
    if recent_selection:
        numbers = ", ".join(map(str, recent_selection.omitted))
        ui.report("notice", f"지금부터 첫 질문을 마칠 때까지 최근 대화 {numbers}번을 제외해요.")
    try:
        publish_model(initial_choices)
        # 재시작 전 공백은 회복으로 소급하지 않는다. 작업이 끝난 시각부터 다음 루프까지가
        # 실제 휴식이다. 모델·기억·화면·도구 처리에 걸린 시간은 여기에 들어가지 않는다.
        rest_started = time.monotonic()
        next_save = rest_started
        if body.asleep:
            sleep = SleepRecord(body.fatigue, body.arousal, rest_started, resumed=True)
        while True:
            now = time.monotonic()
            had_tab = room.browser.has_tab
            rest_seconds = _advance_rest(runtime_state, emotion_net, scheduler, now - rest_started, now, sleep)
            activity_time = clock.now(now)
            # 모델 설치는 대화 입력이 아니다. 진행 중인 도구 호출과 후속 판단은 같은 모델로 마친다.
            choices = ui.requested_model()
            if choices is not None:
                refresh_model(choices)
                publish_model(choices)
            requested = ui.requested_settings()
            if requested is not None:
                _change_settings(ui, runtime_state, eye, emotion_net, owners, specs, requested, report=report)
            room.sync_browser()
            user_message = ui.get_and_clear()
            if user_message is None:
                room.close()
                report("state", _write_runtime_state(eye, emotion_net, runtime_state))
                print("\n[System] 입력이 닫혀 대화를 종료합니다.")
                break
            idle_rest = False
            if isinstance(user_message, Control):
                journal.event("control", user_message.name)
            was_asleep = body.asleep
            pressure = body.sleep_pressure_momentum
            # 같은 시점의 수동 조작과 자동 판정을 두 번 적용하지 않는다.
            manual = user_message in (Control.sleep, Control.wake)
            if manual:
                _set_sleep_state(runtime_state, asleep=user_message is Control.sleep, source="manual")
            else:
                _apply_autonomous_sleep_state(runtime_state)
            if was_asleep != body.asleep:
                next_save = now
                # 직전 구간은 이전 상태에서 쉬었다. 막 깨어난 순간에 수면 시간을 각성 중 대기로 다시 쓰지 않는다.
                rest_seconds = 0.0
                # 꿈을 기억으로 남기거나 새 입력을 읽으면 피로와 각성이 이미 바뀐다.
                transition = _runtime_payload(eye, emotion_net, runtime_state)
                if body.asleep:
                    sleep = SleepRecord(body.fatigue, body.arousal, time.monotonic())
                elif sleep:
                    transition["wake"] = {
                        **sleep.snapshot(body), "source": "manual" if manual else "auto",
                        "pressure_before_waking": pressure,
                    }
                    sleep = None
                report("state", transition)
                if not body.asleep:
                    _retain_dream_on_waking(runtime_state, hippocampus)

            decide = watch_only = False
            if isinstance(user_message, Control):
                # 화면 권한을 먼저 회수해도 대기 중인 말과 함께 읽을 파일·탭 장면은 남긴다.
                # 해당 대상의 예약 자체가 끝나면 stop_watch에서 장면도 비운다.
                if room.interrupted_view and ui.interruption(autonomous=True) != "input":
                    room.interrupted_view = ""
                if user_message is Control.stop_playroom:
                    room.close()
                elif user_message in (Control.screen_on, Control.screen_off):
                    if user_message is Control.screen_on:
                        eye.enable()
                    else:
                        eye.disable()
                        if room.watch in ("screen", "auto"):
                            room.stop_watch()
                    runtime_state.eyes_enabled = eye.enabled
                elif user_message is Control.refresh_model:
                    refresh_model()
            elif user_message:
                runtime_state.last_activity = "user"
                # 같은 이름으로 옮겨 적은 말과 실제 수신을 연구 기록에서만 구별한다.
                journal.event("input", dict(channel=ui.input_channel, speaker=ui.input_speaker, text=user_message))
                ui.report("user", user_message)
                if recent_selection and recent_selection.turns[-RECENT_CONTEXT_MAX_TURNS:] != _load_recent_context():
                    report("error", "최근 대화가 바뀌어 이 질문을 처리하지 않았어요. 제외 실험을 취소했어요.")
                    recent_selection = None
                    runtime_state.recent_turns = None
                    runtime_state.recent_activity.clear()
                else:
                    decide = True
            elif not ui.should_interrupt_idle():
                activity = scheduler.choose_activity(
                    body, hippocampus.pending_memory_count(), rest_seconds, activity_time,
                    thought_seconds=room.thought_seconds,
                    pending_cold=(
                        hippocampus.pending_cold_count()
                        if scheduler.COLD_REVIEW_INTERVAL > 0 and activity_time >= scheduler.cold_retry_at else 0
                    ),
                )
                if activity == "rest" and room.due() and runtime_state.body_state.can_think:
                    activity = "observation"
                idle_rest = activity == "rest"
                runtime_state.last_activity = activity
                report("activity", activity)
                if activity == "cold_review":
                    review = {"status": "interrupted"}
                    try:
                        if not ui.should_interrupt_idle():
                            review = hippocampus.review_cold_memory(
                                cortex, emotion_net.to_prompt_token(), should_interrupt=ui.should_interrupt_idle,
                            )
                    except Exception as error:
                        review = {"status": "failed"}
                        report("error", f"장기기억 재정리 실패: {error}")
                        log.exception("장기기억 재정리 실패")
                    if review["status"] != "interrupted":
                        scheduler.record_cold_review(int(review["status"] == "changed"), clock.now())
                    report("cold_review_done", {**review, "body": runtime_state.body_state.to_dict()})
                elif activity == "digest" and not ui.should_interrupt_idle():
                    changed_count = 0
                    digest = {}
                    try:
                        changed_count = hippocampus.restructure_hierarchical_memory(
                            cortex, should_interrupt=ui.should_interrupt_idle, digest=digest,
                        )
                        if changed_count:
                            print(f"[System] Memory restructured: {changed_count} item(s) changed.")
                    except Exception as error:
                        digest["failed"] = True
                        changed_count = digest.get("deleted", 0)
                        report("error", f"기억 정리 중 오류가 발생했습니다. {error}")
                        log.exception("기억 정리 실패")
                    if changed_count or not ui.should_interrupt_idle():
                        scheduler.record_digest(changed_count, clock.now())
                    report("digest_result", {**digest, "changed": changed_count, "body": runtime_state.body_state.to_dict()})
                # 시간이 된 관찰은 사고 추첨을 기다리지 않는다. 같은 장면만으로 새 추론을 강제하지 않는다.
                watch_only = activity == "observation"
                decide = activity == "thought" or watch_only

            if decide:
                try:
                    stimulus = _collect_input(
                        eye, hippocampus, runtime_state, ui, user_message, watch_only=watch_only, trace=trace,
                    )
                    if stimulus:
                        arousal_before = body.arousal
                        _run_reasoning_cycle(
                            eye, emotion_net, hippocampus, notepad, cortex, runtime_state, stimulus,
                            interruption=lambda: ui.interruption(autonomous=not user_message),
                            report=report, recent_selection=recent_selection, chat_presence=ui.chat_presence,
                            conversation=ui,
                        )
                        if sleep:
                            sleep.last_activity = (stimulus.origin, arousal_before, body.arousal, sleep.recovery)
                        if user_message:
                            recent_selection = None
                except Exception as error:
                    if user_message:
                        raise
                    # 선택적 회상 실패가 다음 입력과 상태 저장까지 끊지 않게 한다.
                    report("error", f"자율 활동을 건너뛰었습니다. {error}")
                    log.exception("자율 사고 실패")

            # 대화가 끼어들면 보던 장면을 유지하되, 사람이 직접 중단하면 백그라운드 재생과 예약도 끝낸다.
            if ui.cancellation_requested():
                room.close()
            room.sync_browser()
            # 짧은 사고 간격이나 수면 배속으로 자주 깨어나도 쉬는 동안 파일은 평소 간격으로 저장한다.
            # 한도가 끝나 탭이 닫혔거나 설정 적용으로 예약이 풀렸다면 즉시 저장한다.
            if idle_rest and now < next_save and had_tab == room.browser.has_tab and requested is None:
                report("state", _runtime_payload(eye, emotion_net, runtime_state))
            else:
                report("state", _write_runtime_state(eye, emotion_net, runtime_state))
                next_save = time.monotonic() + interval_sec
            rest_started = time.monotonic()
            try:
                # 배속만큼 자주 판정해 한 번의 긴 점프로 꿈·정리 기회를 건너뛰지 않는다.
                wait_seconds = sleep.wait_seconds(interval_sec, scheduler.SLEEP_SPEED) if sleep else interval_sec
                wait_seconds = min(wait_seconds, room.browser.seconds_to_limit)
                if not sleep:
                    # 10초 기준을 선택해도 기본 대기 15초가 지나야 처음 추첨하는 일을 피한다.
                    wait_seconds = min(wait_seconds, (room.thought_seconds or scheduler.THOUGHT_INTERVAL) / 2)
                if room.repeat and runtime_state.body_state.can_think:
                    wait_seconds = min(wait_seconds, max(0, room.next_check - time.monotonic()))
                ui.wait(wait_seconds)
            except KeyboardInterrupt:
                # 대기 중 종료된 경우에만 지금까지 쉰 시간을 반영한다.
                now = time.monotonic()
                _advance_rest(runtime_state, emotion_net, scheduler, now - rest_started, now, sleep)
                raise
    except KeyboardInterrupt:
        room.close()
        _write_runtime_state(eye, emotion_net, runtime_state)
        print("\n[System] Baby stopped.")
    finally:
        room.close()
        # 모델을 내리며 기다린 시간은 수면 경과 시간에 포함하지 않는다.
        journal.event("session_end", {"body": body.to_dict(), "playroom": room.snapshot(),
                                      **({"sleep": sleep.snapshot(body)} if sleep else {})})
        warning = cortex.release_model(exiting=True)
        if warning:
            print(f"[System] {warning}")
        ui.close()


def _change_settings(
    ui: InputQueue, state: RuntimeState, eye: VisualObserver, emotion: EmotionEngine,
    owners: dict, specs: dict, requested: dict, *, report: Callable[[str, object], None] | None = None,
) -> None:
    report = report or ui.report
    previous, history = state.settings, state.setting_log
    try:
        values = experiment.checked(requested, specs)
        changes = {}
        for key, spec in specs.items():
            old = previous.get(key, spec["default"])
            new = values.get(key, spec["default"])
            if old != new:
                changes[key] = [old, new]
        if not changes:
            report("settings_done", "")
            return
        state.settings = {k: v for k, v in values.items() if v != specs[k]["default"]}
        entry = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), changes=changes)
        state.setting_log = (history + [entry])[-50:]
        # 수면 압력과 사고 여력도 새 설정으로 계산해 함께 저장한다.
        experiment.apply(owners, specs, state.settings)
        saved = _write_runtime_state(eye, emotion, state)
    except (ValueError, OSError) as error:
        state.settings, state.setting_log = previous, history
        experiment.apply(owners, specs, previous)
        report("settings_done", f"설정을 적용하지 못했습니다. {error}")
        return
    # 저장에 성공했을 때만 탭과 예약을 정리한다. 화면에는 적용 후 상태를 보낸다.
    owners["DIGEST_INTERVAL"].shorten_waits(changes, state.clock.now())
    state.playroom.configure(state.settings)
    saved["playroom"] = state.playroom.snapshot()
    report("state", saved)
    report("settings_changed", entry)
    report("settings_done", "")


def _advance_rest(
    state: RuntimeState, emotion: EmotionEngine, scheduler: RestScheduler, elapsed: float, now: float,
    sleep: SleepRecord | None = None,
) -> float:
    elapsed = max(0.0, elapsed)
    speed = scheduler.SLEEP_SPEED if state.body_state.asleep else 1.0
    before = state.body_state.fatigue
    rest_seconds = state.clock.rest(elapsed, speed)
    _recover_during_rest(state, emotion, rest_seconds, state.clock.now(now))
    if sleep:
        sleep.idle += elapsed
        sleep.recovery += rest_seconds
        sleep.recovered += before - state.body_state.fatigue
    return rest_seconds


def _recover_during_rest(
    state: RuntimeState, emotion_net: EmotionEngine, rest_seconds: float, now: float
) -> None:
    state.body_state.recover(rest_seconds)
    emotion_net.recover(rest_seconds)
    state.body_state.update_sleep_pressure_momentum(rest_seconds)
    state.arousal, state.valence, state.mood = emotion_net.arousal, emotion_net.valence, emotion_net.mood
    state.surprise = 0.0  # 놀람은 지난 사건의 신호이지, 쉬는 매 순간 새로 발생한 자극이 아니다.
    state.emotion_token = emotion_net.to_prompt_token()
    if now >= state.inner_event_expires_at:
        state.last_inner_event = {}
    if state.recall_cue_expires_at is not None and now >= state.recall_cue_expires_at:
        _remember_thought_cue(state, "")


def _remember_thought_cue(state: RuntimeState, thought: str, *, from_dream: bool = False) -> None:
    state.recall_cue = excerpt(clean_record_text(thought), 600)
    state.recall_cue_from_dream = bool(state.recall_cue) and from_dream
    state.recall_cue_expires_at = (
        state.clock.now() + INNER_EVENT_LIFETIME if state.recall_cue and state.body_state.asleep else None
    )


def _peek_thought_cue(state: RuntimeState) -> str:
    if state.recall_cue_expires_at is not None and state.clock.now() >= state.recall_cue_expires_at:
        return ""
    return state.recall_cue


def _sample_watch(
    eye: VisualObserver, room: Playroom, report: Callable[[str, object], None] | None,
    trace: Callable[[str, object], None] | None,
) -> str:
    screen = ""
    start = time.monotonic()
    prior_summary, prior_frame = room.last_sample
    sample = dict(target=room.watch, method=room.target["method"], interval=room.repeat or "auto",
                  delay=round(start - room.next_check, 3) if room.repeat else 0)
    before_browser = room.browser.used_seconds if room.watch == "browser" else None
    try:
        screen, frame = room.sample(eye)
        sample["status"] = "same_summary" if screen == prior_summary else "new_summary"
        if frame is not None and prior_frame is not None:
            sample["same_frame"] = frame == prior_frame
    except Exception as error:
        sample.update(status="stopped", reason=str(error))
        if report:
            report("notice", f"예약한 관찰을 멈췄어요. {error}")
    if trace:
        # 같은 요약이라 후속 추론을 생략한 경우도 관찰 비용은 들었다.
        if before_browser is not None:
            total = room.browser.used_seconds
            sample.update(browser_seconds=round(total - before_browser, 4), browser_total=round(total, 4))
        trace("scheduled_observation", dict(sample, seconds=round(time.monotonic() - start, 4)))
    return screen


def _collect_input(
    eye: VisualObserver, hippocampus: MemoryManager, state: RuntimeState, ui: InputQueue, user_message: str,
    *, watch_only: bool = False, trace: Callable[[str, object], None] | None = None,
) -> Stimulus | None:
    """정해진 사고 기회에는 관찰이나 기억 단서가 없어도 스스로 판단할 수 있다."""
    if not user_message and (not state.body_state.can_think or ui.should_interrupt_idle()):
        return None
    room = state.playroom
    screen = ""
    last_summary = room.last_forwarded if room.target else state.last_visual_summary
    watching = not state.body_state.asleep and (bool(room.target) or (room.watch == "auto" and eye.enabled))
    if watching and room.watch in ("screen", "auto") and ui.screen_off_pending():
        watching = False
    interrupted_view, room.interrupted_view = room.interrupted_view, ""
    if watching and user_message and interrupted_view and not room.due():
        # 다음 예약 시각 전에는 말이 들어올 때 이미 읽은 장면을 한 번만 넘긴다.
        screen = interrupted_view
    elif watching and room.watch == "auto":
        # 이미 여러 말이 도착했으면 기본 화면은 마지막 말에서 한 번만 읽는다.
        # 직접 고른 관찰은 아래에서 정해 둔 주기를 따른다.
        if not user_message or ui.interruption(autonomous=False) != "input":
            screen = eye.summarize_display()
    elif watching and (not room.repeat or room.due()):
        screen = _sample_watch(eye, room, ui.report, trace)
    if user_message:
        return Stimulus("user", user_message, screen, speaker=ui.input_speaker,
                        input_time=ui.input_time or time.strftime("%Y-%m-%d %H:%M:%S"))
    if ui.should_interrupt_idle():
        room.interrupted_view = screen
        return None
    if screen and screen not in VisualObserver.UNAVAILABLE_SUMMARIES and screen != last_summary:
        return Stimulus("observation", screen=screen)
    if watch_only:
        return None
    # 예약만으로는 같은 요약이 새 판단을 부르지 않는다. 스스로 볼 대상을 정했다면
    # 이미 찾아온 사고 기회에는 방금 읽은 내용도 함께 준다.
    view = screen if room.target else ""
    cue = _peek_thought_cue(state)
    seed, sources = hippocampus.sample_recall_seed(thought_cue=cue)
    if ui.should_interrupt_idle():
        room.interrupted_view = screen
        return None
    if state.body_state.asleep and not (seed or cue):
        return None
    if seed:
        if not state.body_state.asleep and not hippocampus.AWAKE_RECALL_IN_PROMPT:
            return Stimulus("thought", screen=view, recall_withheld=True)
        origin = "dream" if state.body_state.asleep else "recall"
        return Stimulus(origin, f"[{origin.capitalize()}] {seed}", screen=view, source_ids=sources)
    return Stimulus("dream" if state.body_state.asleep else "thought", screen=view)


def _reasoning_limits(cortex: ReasoningEngine) -> dict[str, int | float]:
    return {
        "calls": cortex.MAX_REASONING_CALLS,
        "seconds": cortex.MAX_TURN_SECONDS,
        "call_tokens": cortex.MAX_CALL_TOKENS,
    }


def _run_reasoning_cycle(
    eye: VisualObserver,
    emotion_net: EmotionEngine,
    hippocampus: MemoryManager,
    notepad: FactNotepad,
    cortex: ReasoningEngine,
    runtime_state: RuntimeState,
    stimulus: Stimulus,
    *,
    interruption: Callable[[], str] | None = None,
    report: Callable[[str, object], None] | None = None,
    recent_selection: RecentSelection | None = None,
    chat_presence: Callable[[], str] | None = None,
    conversation: InputQueue | None = None,
) -> RuntimeState:
    # 대기 중인 다음 메시지와 직접 중단을 구별한다. 입력 평가까지 진행했다면
    # 그 입력과 중단 사실도 남겨, 다음 대화에서 어느 입력에 예측을 썼는지 혼동하지 않게 한다.
    origin = stimulus.origin
    user_message = stimulus.message
    is_dream = origin == "dream"
    source_ids = stimulus.source_ids or []
    cancel_notice = "답변을 만들기 전에 작업을 멈췄어요."

    interrupted_by = waiting = ""

    def interrupted(*, starting: bool = False) -> bool:
        nonlocal interrupted_by, waiting
        reason = interruption() if interruption else ""
        # 연달아 보낸 질문도 순서대로 한 번은 처리한다. 새 입력은 자율 사고와 추가 판단에 우선한다.
        if starting and user_message:
            waiting = reason
            if waiting in {"input", "control"}:
                return False
        interrupted_by = reason
        return bool(reason)

    body = runtime_state.body_state
    started_at = time.monotonic()
    # 한 작업을 시작할 때의 한도를 기록합니다. 마지막 호출은 관찰한 결과를 정리할 수 있게 남겨 둡니다.
    max_calls, call_tokens = cortex.MAX_REASONING_CALLS, cortex.MAX_CALL_TOKENS
    deadline = started_at + cortex.MAX_TURN_SECONDS
    # 직전 활동과 방금 마친 한 단계는 수명이 다르다. 새 판단이 첫 단서를 덮지 않게 한다.
    before_activity = runtime_state.last_experience
    previous_experience = _saved_experience(before_activity)
    last_experience = runtime_state.last_experience
    current_cue = _peek_thought_cue(runtime_state)
    episode_body_before = _body_snapshot(body)
    if report:
        report("cycle_start", {"origin": origin, "input": user_message, "body": episode_body_before,
                               "source_ids": source_ids, "cue": current_cue, "limits": _reasoning_limits(cortex)})

    def trace_end(reason: str, **details: object) -> None:
        if report:
            report("cycle_end", {"origin": origin, "body": _body_snapshot(body),
                                 "arousal": emotion_net.arousal, "valence": emotion_net.valence,
                                 "mood": emotion_net.mood, "reason": reason, **details})

    def stop_before_evaluation(stage: str) -> bool:
        if not interrupted(starting=True):
            return False
        if interrupted_by == "input":
            runtime_state.playroom.interrupted_view = stimulus.screen
        if report:
            report("finish", {"origin": origin, "reason": "interrupted", "interruption": interrupted_by,
                              "calls": 0, "seconds": round(time.monotonic() - started_at, 2)})
            if user_message:
                report("notice", cancel_notice)
        trace_end("interrupted", stage=stage, interruption=interrupted_by)
        return True

    if stop_before_evaluation("before_retrieval"):
        return runtime_state

    # 화면을 읽지 못한 사실은 질문에 답할 때만 알려 주고, 관찰·기억으로 쓰지 않는다.
    screen_context = stimulus.screen
    # 자율 사고에 곁들인 같은 장면으로 다시 기억을 찾거나 정서를 학습하지 않는다.
    valid_view = "" if screen_context in VisualObserver.UNAVAILABLE_SUMMARIES else screen_context
    visual_summary = valid_view if origin in {"user", "observation"} else ""
    memory_query = user_message or visual_summary
    # 이미 꺼낸 기억은 그것을 다시 검색해 증폭하지 않는다. 이후에는 누구나 새 질문으로 조회할 수 있다.
    initial_retrieval = hippocampus.retrieve_memory(
        memory_query, current_arousal=emotion_net.arousal, current_mood=emotion_net.mood,
    ) if memory_query else MemoryRetrieval([], [])
    if report:
        if screen_context:
            report("screen", screen_context)
        if initial_retrieval.errors:
            report("retrieval_error", initial_retrieval.errors)
    if stop_before_evaluation("initial_retrieval"):
        return runtime_state
    # 스스로 다시 본 같은 장면도 실제로 판단에 쓰면 마지막 관찰 시각은 갱신한다.
    room = runtime_state.playroom
    if valid_view:
        runtime_state.record_visual_input(valid_view)
    memory_context = initial_retrieval.memories
    past_memories = [item.text for item in memory_context]
    used_source_ids = list(dict.fromkeys(source_ids))
    # 검색 순위는 질문뿐 아니라 당시 기분·각성에도 의존합니다. 세 입력이 같을 때만
    # 결과를 재사용해, 새 해석으로 상태가 바뀐 뒤에는 다른 기억을 찾을 여지를 둡니다.
    # 추가 조회는 후보 선택과 건수가 달라 초기 검색 결과를 재사용하지 않습니다.
    recall_results: dict[tuple[str, float, float], MemoryRetrieval] = {}
    recall_feedback = None
    if initial_retrieval.errors:
        recall_feedback = _memory_lookup_feedback(memory_query, initial_retrieval, time.monotonic() - started_at)
    if recent_selection:
        recent_turns, omit_recent = recent_selection.turns, recent_selection.omitted
    else:
        recent_turns = runtime_state.recent_turns
        if recent_turns is None:
            recent_turns = _load_recent_context()
        omit_recent = ()
    retrieved_memory_context = "\n".join(past_memories)
    # 관찰은 입력을 모을 때 같은 대상과 비교해 달라진 요약만 넘긴다.
    has_external_observation = bool(user_message or (origin == "observation" and visual_summary))
    # 꿈/회상은 해석 직전 감정과 얼마나 달라졌는지만 봅니다. 외부 대화의 예측을 소비하거나
    # 그 차이를 새 외부 증거로 학습하지 않습니다. 기상 때 남길 드문 꿈의 단서로만 씁니다.
    prior_expectation = (
        runtime_state.previous_expected_emotions if user_message
        else _current_emotion_distribution(emotion_net) if stimulus.recollection else None
    )

    def report_emotion_error(stage: str, error: Exception) -> None:
        message = f"{stage} 정서 평가를 마치지 못했습니다. {error}"
        log.exception(message)
        if report:
            report("error", message)

    if user_message and prior_expectation is not None:
        # 정서 DB가 먼저 바뀐 뒤 중단되더라도 다음 입력에 같은 예측을 다시 쓰지 않는다.
        runtime_state.previous_expected_emotions = None
        try:
            _write_runtime_state(eye, emotion_net, runtime_state)
        except OSError as error:
            runtime_state.previous_expected_emotions = prior_expectation
            message = f"예측 사용 여부를 저장할 수 없어 입력 처리를 멈췄습니다. 저장 폴더를 확인해 주세요. {error}"
            log.exception(message)
            if report:
                report("error", message)
            trace_end("state_error", stage="prediction_consumption")
            return runtime_state

    input_assessment = {}
    memory_has_observation = has_external_observation
    if not (memory_query or stimulus.recollection):
        # 이미 평가한 생각은 문맥으로만 잇고, 새로 떠오른 해석을 아래에서 한 번 평가합니다.
        emotion_token, current_arousal, surprise = emotion_net.to_prompt_token(), emotion_net.arousal, 0.0
    else:
        try:
            emotion_token, current_arousal, surprise = emotion_net.evaluate(
                visual_summary=visual_summary,
                user_message=user_message,
                internal_thought="",
                expected_emotions=prior_expectation,
                recollection=stimulus.recollection,
                retrieved_memory_context=retrieved_memory_context,
                allow_learning=has_external_observation, assessment=input_assessment if report else None,
            )
        except Exception as error:
            report_emotion_error("입력", error)
            memory_has_observation = False
            emotion_token, current_arousal, surprise = emotion_net.to_prompt_token(), emotion_net.arousal, 0.0
        else:
            body.absorb_emotional_state(valence=emotion_net.valence, surprise=surprise, arousal_hint=current_arousal)

    # 예측은 해당 관찰 한 번에만 씁니다. 도구 결과를 본 뒤 다음 출력의 예측으로 소급 채점하지 않습니다.
    next_user_prediction = None
    memory_emotion = (emotion_token, current_arousal, surprise, emotion_net.valence, prior_expectation)
    inner_event_emotion = (emotion_token, current_arousal, surprise, emotion_net.valence)
    dream_thought = ""
    dream_sources: list[str] = []
    memory_target = "user input" if user_message else "screen observation"
    salient_tool_index = None
    salient_tool_priority = (False, -1.0)
    tool_results: list[ToolResult] = []
    writes = runtime_state.pending_writes
    pending_tool = last_experience.get("tool_result", {}) if last_experience.get("model_read") is False else {}
    if pending_tool and screen_context:
        _project_observation(previous_experience, screen_context)
    # 조회 직후 중단된 경우, 첫 정상 판단까지 결과를 건넨다. 이전 조회를 새 자극으로 평가하지 않는다.
    carried_detail = ""
    if runtime_state.unread_recall:
        # 같은 사건이 자동 검색에도 나오면 직접 열어 둔 원문과 현재 해석을 함께 보낸다.
        carried_detail, unread = runtime_state.unread_recall
        memory_context = _merge_recalled_memories(unread, memory_context)
    pending_memory = _record_memory(pending_tool)
    if pending_memory is not None:
        # 중단 전에 읽은 파일을 다시 열거나 과금하지 않고, 아직 못 읽은 본문을 판단에 전달합니다.
        memory_context = _merge_recalled_memories([pending_memory], memory_context)
    past_memories = [item.text for item in memory_context]
    if not writes and pending_tool.get("name") in WRITE_TOOLS and pending_tool.get("status") in {"success", "unknown"}:
        # 별도 쓰기 기록이 없을 때만 복구한다. from_step은 이미 실제 소스로 등록돼 있다.
        try:
            args = _coerce_tool_args(pending_tool.get("args"))
            key = _write_request_key(pending_tool["name"], args, notepad)
            writes.setdefault(key, f"{_write_summary(pending_tool['name'], args)}: {pending_tool['status']}")
        except ValueError:
            pass
    inherited_writes = dict(writes)
    remaining_tokens = max_calls * call_tokens
    generated_tokens = prompt_tokens = reasoning_calls = 0
    tokens_known = prompt_tokens_known = True
    finish_only_reason = last_decision_limit = ""
    response_text = inner_monologue = notice = unspoken = ""
    speeches: list[tuple[str, str, str]] = []
    # 새 활동은 이번 발신자부터 시작한다. 같은 활동에서는 실제로 말을 건넨 곳을 이어 간다.
    reply_to: str | None = None
    # 입력에 보이는 범위와 실제 실행 내역을 구분한다. 중복 저장 검사와 from_step에는 원래 번호가 필요하다.
    step_limit = cortex.RECENT_STEP_LIMIT
    steps: list[tuple[int, dict]] = []
    runtime_state.recent_activity = deque(runtime_state.recent_activity, maxlen=step_limit)
    cue_text = f"[Dream thought] {current_cue}" if current_cue and runtime_state.recall_cue_from_dream else current_cue
    previous_thought = cue_text or runtime_state.previous_inner_monologue
    if isinstance(failure := previous_experience.get("followup_failure"), dict):
        # 오류 당시의 질문과 몸 상태는 진단 원본에 둔다. 가린 문답이 오류 안에서 되살아날 수 있다.
        previous_experience["followup_failure"] = {k: failure[k] for k in ("time", "status") if k in failure}
        if recent_turns:
            previous_experience.pop("goal", None)
            previous_experience.pop("thought", None)
    # 문답에 이미 있는 질문은 이전 목표로 한 번 더 보내지 않는다. 미확인 결과의 맥락은 보존한다.
    if previous_thought and excerpt(previous_thought, STEP_THOUGHT_CHARS) == previous_experience.get("thought"):
        del previous_experience["thought"]
    context_turns = recent_turns
    last_input = next((i for i in range(len(recent_turns) - 1, -1, -1) if recent_turns[i].get("dad")), None)
    if last_input is None and recent_turns and not pending_tool:
        # 먼저 건넨 말로 창이 다 찼을 때, 밀려난 질문을 다시 목표로 삼지 않는다.
        previous_experience.pop("goal", None)
        previous_experience.pop("thought", None)
        previous_thought = cue_text
    if last_input is not None:
        latest = recent_turns[last_input]
        # 마지막 문답을 가린 경우에도 그 지시와 속생각의 복사본을 다시 끌어오지 않는다.
        # 별도로 떠오른 기억과 아직 읽지 못한 도구 결과는 그대로 둔다.
        # 목표·속생각·최근 문답의 발췌 길이가 다르므로 저장 전 원문을 같은 기준으로 줄여 대조한다.
        speaker = latest.get("speaker", "")
        message = runtime_state.last_user_message.removeprefix(spoken_by(speaker, ""))
        if (previous_experience.get("goal") == spoken_by(speaker, latest.get("dad", ""))
                or (message and recent_field(message) == latest.get("dad"))):
            previous_experience.pop("goal", None)
    if recent_turns:
        # 수신자를 여러 번 바꿔 첫 질문이 밀려나도 마지막 속생각은 남을 수 있다.
        for index in range(len(recent_turns) - 1, (last_input or 0) - 1, -1):
            if not (thought := recent_turns[index].get("thought")):
                continue
            omitted = index + 1 in omit_recent
            same_thought = recent_field(runtime_state.previous_inner_monologue) == thought
            if previous_experience.get("thought") == thought or (omitted and same_thought):
                previous_experience.pop("thought", None)
            # 새 입력이 오면 첫 판단에만 쓰는 단서 대신 문답에 남겨 도구 실행 뒤에도 읽게 한다.
            # 새로 들어온 내용 없이 마지막 생각 자체를 이어 갈 때는 그 자리를 유지한다.
            continuing = index == len(recent_turns) - 1 and not (omitted or stimulus.text or stimulus.screen)
            if same_thought and not continuing and recent_field(previous_thought) == thought:
                # 같은 실행에서 더 긴 단서가 남아 있으면 입력 사본에만 그 내용을 쓴다.
                if current_cue and cue_text != thought and not omitted:
                    context_turns = recent_turns.copy()
                    context_turns[index] = dict(recent_turns[index], thought=cue_text)
                previous_thought = ""
            break
    # 문답은 저장본을 유지하고, 이번 작업에서 참고할 수 있는 범위만 줄인다.
    initial_offset = recent_selection.offset if recent_selection else 0
    recent = RecentSelection(context_turns, omit_recent, initial_offset)
    first_recent = ""
    last_facts = ""
    stop_reason = "budget"
    format_issue = ""
    seen_watch_failure = ""
    completed = False

    def save_progress(*, publish: bool = True, after: str = "") -> bool:
        if user_message or (response_text and not is_dream):
            # 먼저 말을 건 경우도 다음에 실제로 들어오는 말에서 예측을 한 번만 평가한다.
            runtime_state.previous_expected_emotions = next_user_prediction
        if user_message:
            runtime_state.previous_inner_monologue = inner_monologue
            runtime_state.last_response = response_text
            runtime_state.last_notice = notice
            runtime_state.last_user_message = user_message
            runtime_state.last_experience = last_experience
        elif inner_monologue or response_text or tool_results or dream_thought:
            # 자율 사고는 대화를 덮지 않는 휘발성 흔적입니다. 실제 도구 관찰은 별도로 보존합니다.
            token, arousal, peak_surprise, valence = inner_event_emotion
            runtime_state.last_inner_event = {
                "kind": origin, "thought": dream_thought if is_dream else inner_monologue, "response": response_text,
                "source_ids": dream_sources if is_dream else used_source_ids,
                "source_excerpt": stimulus.recollection[:600],
                "surprise": peak_surprise, "valence": valence, "arousal": arousal,
                "emotion_token": token, "tool_result": _tool_results_for_memory(tool_results, salient_tool_index),
                "experience": last_experience,
            }
            runtime_state.inner_event_expires_at = runtime_state.clock.now() + INNER_EVENT_LIFETIME
        runtime_state.emotion_token, runtime_state.surprise = emotion_token, surprise
        runtime_state.arousal = emotion_net.arousal
        runtime_state.valence = emotion_net.valence
        runtime_state.mood = emotion_net.mood
        try:
            saved = _write_runtime_state(eye, emotion_net, runtime_state)
            if publish and report:
                # 실행 중 그래프에서만 쓴다. 다음 실행의 활동 번호와 섞이지 않게 파일에는 저장하지 않는다.
                if after:
                    saved.update(inference_index=reasoning_calls, after_inference=after)
                report("state", saved)
        except OSError as error:
            message = f"진행 상황을 저장할 수 없습니다. {error}"
            log.exception(message)
            if report:
                report("error", message)
            return False
        return True

    def save_recent() -> bool:
        try:
            # 수신자와 전달 결과가 같을 때만 묶는다. 첫 말이 도착해도 다음 말은 실패할 수 있다.
            turns = _append_recent_context(
                dad_message=stimulus.text if user_message else "", speaker=stimulus.speaker, speeches=speeches,
                inner_monologue=inner_monologue if user_message else "", notice=notice,
                previous_turns=recent_turns, input_time=stimulus.input_time,
            )
            keep = max(step_limit, RECENT_CONTEXT_MAX_TURNS)
            runtime_state.recent_turns = turns[-keep:]
            if recent_selection and not user_message:
                # 매번 작업 시작 때의 문답에 이어 쓰므로 중간 저장 때마다 같은 발언을 또 세지 않는다.
                recent_selection.turns = turns
                recent_selection.omitted = omit_recent
                recent_selection.offset = initial_offset
                recent_selection.drop_first(len(turns) - keep)
            return True
        except (OSError, ValueError, RuntimeError) as error:
            message = f"최근 대화를 저장하지 못했습니다. 저장 폴더를 확인해 주세요. {error}"
            log.exception(message)
            if report:
                report("error", message)
            return False

    def execute_tool(
        name: str, args: Any, token: str, write_key: str,
    ) -> tuple[ToolResult, str]:
        """쓰기 직전 상태와 실제 결과를 구분한다. 두 번째 반환값은 즉시 중단할 사유다."""
        if write_key:
            summary = _write_summary(name, args)
            # 파일 반영 직후 종료될 수 있어, 먼저 미확인 상태를 저장할 수 있어야 쓴다.
            unknown = ToolResult(name, args, "unknown", "Write may have been applied. Check before retrying.")
            writes[write_key] = f"{summary}: unknown"
            last_experience["tool_result"] = asdict(unknown)
            runtime_state.last_experience = last_experience
            if not save_progress(publish=False):
                del writes[write_key]
                return ToolResult(name, args, "blocked", "Could not save progress before writing."), "state_error"

        # 정서 평가나 상태 저장을 기다리던 중에도 중단 요청이 올 수 있다.
        stop = ""
        if interrupted():
            stop = "interrupted"
            outcome = ToolResult(name, args, "blocked", "Not executed: task interrupted.")
        elif time.monotonic() >= deadline:
            stop = "time_limit"
            outcome = ToolResult(name, args, "blocked", "Not executed: task time limit reached.")
        else:
            _, previous_total = room.usage_snapshot(name, args)
            requests_before = room.browser.request_attempts
            prior_fatigue = body.fatigue
            before = time.monotonic()
            # 코드 한 번이 웹에서 기다렸다가 파일을 쓸 수도 있다. 그 사이에 들어온 중단을 확인한다.
            outcome = _execute_requested_tool(
                name, args, notepad, token, body_state=body, room=room, eye=eye,
                should_stop=lambda: interrupted() or time.monotonic() >= deadline,
                usage=usage,
            )
            if report:
                unit, total = room.usage_snapshot(name, args)
                usage.update(unit=unit, seconds=round(time.monotonic() - before, 4),
                             fatigue_delta=round(body.fatigue - prior_fatigue, 6))
                if name == "browser" or (name == "python" and any(io["name"] == "web_read" for io in room.python_io)):
                    usage["web_requests"] = room.browser.request_attempts - requests_before
                if name == "python" and room.python_io:
                    usage["python_io"] = room.python_io
                if total is not None and previous_total is not None:
                    usage.update(amount=round(total - previous_total, 4), total=round(total, 4))
        if write_key:
            if outcome.status in {"success", "unknown"}:
                writes[write_key] = f"{summary}: {outcome.status}"
            else:
                del writes[write_key]
        return outcome, stop

    retry_at = None
    retry_cause = ""
    pending_view = ""
    for call_index in range(max_calls):
        if interrupted(starting=call_index == 0):
            stop_reason = "interrupted"
            if call_index == 0 and user_message:
                notice = cancel_notice
            break
        if remaining_tokens <= 0:
            stop_reason = "budget"
            break
        # 첫 입력은 이미 관찰했다. 그 뒤에는 실패 여부와 관계없이 예약한 때에만 다시 본다.
        # 정상 판단까지 새 요약이 여럿이면 가장 최근 것만 남긴다. 시도별 입력은 활동 기록에 보존한다.
        screen = ""
        if (call_index and not (is_dream or body.asleep)
                and body.can_think and room.due() and time.monotonic() < deadline):
            screen = _sample_watch(eye, room, report, eye.trace)
            if interrupted():
                if interrupted_by == "input":
                    room.interrupted_view = screen
                stop_reason = "interrupted"
                break
        if not body.can_think and not user_message:
            stop_reason = "rest"
            break

        # 마지막 판단만 요청한 이유를 그대로 남긴다. 모델이 그래도 행동을
        # 제안했을 때 피로나 앞선 도구 제한을 호출 한도 초과로 기록하지 않는다.
        if not finish_only_reason:
            if waiting:
                finish_only_reason = waiting
            elif call_index == max_calls - 1 or remaining_tokens <= call_tokens:
                finish_only_reason = "budget"
            elif not body.can_think:
                finish_only_reason = "rest"
        allow_continuation = not finish_only_reason
        call_token_limit = min(call_tokens, remaining_tokens)
        previous_burden = runtime_state.burden
        facts_context = notepad.get_all()
        context_time = time.monotonic()
        if context_time >= deadline:
            stop_reason = "time_limit"
            break
        # 어떤 계기로 시작했든 직전 활동의 단서는 첫 판단에만 보탠다. 재시도는 새 판단이 아니다.
        cue = previous_thought if not steps else ""
        history = _recent_context_for_prompt(
            runtime_state, recent, steps, recall_feedback,
            limit=step_limit, seconds=cortex.RECENT_ACTIVITY_SECONDS, now=runtime_state.clock.now(context_time),
            cue=current_cue if cue else "", previous=before_activity if previous_experience else {},
            view=screen or pending_view or screen_context,
            exclude=(cue, previous_experience.get("thought", "")),
        )
        # 실제로 다시 읽었다면 같은 장면이라도 이전 요약이 최근 기록에서 밀려났을 수 있다.
        # 이미 진행 중인 판단에서만 보완한다. 관찰 자체가 추가 추론을 만들지는 않는다.
        new_sample = screen and screen != pending_view and (
            screen != room.last_forwarded or (screen != screen_context and not history.shows_view(screen))
        )
        if not call_index:
            first_recent = history.conversation
        if user_message and not call_index and inherited_writes:
            # 재시작 등으로 중간 단계가 사라진 경우에만 첫 판단에서 쓰기 결과를 보충한다.
            receipts = _missing_write_receipts(inherited_writes, pending_tool, history.activity, max_calls)
            if receipts:
                previous_experience["writes_before_interruption"] = receipts
        body_before_reasoning = _body_snapshot(body)
        # 창 상태는 판단 직전에만 살핀다. 새 메시지나 교류, 기억 검색의 근거로 세지 않는다.
        presence = ""
        if chat_presence and cortex.CHAT_PRESENCE_IN_PROMPT and not (body.asleep or is_dream):
            presence = chat_presence()
        awake = not (body.asleep or is_dream)
        ongoing = room.activity_status(eye) if awake else ""
        show_manuals = cortex.DRAWER_GUIDE == 2 and awake and allow_continuation
        conditions = ""
        if show_manuals:
            conditions = room.conditions(eye)
        elif awake and allow_continuation:
            conditions = room.changed_conditions(eye, [previous_experience, *history.activity, *history.steps])
        tool_conditions = "\n".join(filter(None, (ongoing, conditions)))
        feedback = steps[-1][1].get("tool_result", {}) if steps else pending_tool
        exposure = _decision_feedback(
            steps, history.steps, feedback, guide=cortex.DRAWER_GUIDE, awake=awake,
            can_act=allow_continuation, last_action=max_calls - call_index == 2,
            new_view=bool(new_sample or pending_view),
        )
        if not awake and allow_continuation:
            # 추론 비용을 반영하면 여력이 달라질 수 있다. 모델을 부르기 직전의 안내를 남긴다.
            exposure["sleep_tools"] = cortex.sleep_tools()
        if retry_at == call_index:
            exposure["retry_of"] = call_index
            if retry_cause == "token_repeat":
                exposure["decision_hint"] = "\n".join(filter(None, (
                    exposure.get("decision_hint"),
                    "Generation stopped on repeated text. Return one compact JSON object. "
                    "Keep strings short, skip padding and close the object.",
                )))
        chat = conversation.chat_options() if conversation and not is_dream else {}
        if chat and reply_to is not None:
            chat = dict(chat, reply_to=reply_to if reply_to in chat.get("peers", ()) else "")
        # 대화방 상태나 도구 권한을 읽는 시간도 작업 한도에 포함한다.
        call_started = time.monotonic()
        remaining_seconds = deadline - call_started
        if remaining_seconds <= 0:
            stop_reason = "time_limit"
            break
        if new_sample:
            runtime_state.record_visual_input(screen)
            pending_view = screen
            if report:
                report("screen", screen)
        if report:
            report("reasoning", call_index + 1)
        result = cortex.process(
            emotion_token=emotion_token, stimulus=stimulus, past_memories=past_memories,
            previous_thought=cue, current_mood=emotion_net.mood,
            recent_context=history.conversation, activity_context=history.activity, chat_presence=presence, chat=chat,
            tool_conditions=tool_conditions, decision_hint=exposure.get("decision_hint", ""),
            facts_context=facts_context, observation=pending_view,
            body_state_context=body.to_prompt_context(),
            previous_experience=previous_experience or None,
            preceding_step=last_experience if steps else None, recent_steps=history.steps,
            finish_only_reason=finish_only_reason, recall_feedback=recall_feedback,
            has_unread_recall=bool(runtime_state.unread_recall), carried_detail=carried_detail,
            max_tokens=call_token_limit, remaining_seconds=remaining_seconds,
            remaining_calls=max_calls - call_index,
        )
        error_notice = result.error_notice or result.error
        call_finished = time.monotonic()
        # 다음 사용자 반응은 마지막으로 전한 말에서 예측한다. 끝까지 말하지 않으면 침묵을 고른 때다.
        if result.status != "ok":
            target = None
        elif finish_only_reason == "input":
            target = "intermediate"
        elif result.tool_requested:
            target = "tool"
        elif result.recall_query or result.recall_error or (
            not result.response_text and (result.continue_thinking or response_text)
        ):
            target = "intermediate"
        else:
            target = "user" if user_message or (result.response_text and not is_dream) else "internal"
        if report:
            call_seconds = call_finished - call_started
            # 꿈·회상의 시작 단서와 재시작 뒤 넘겨받은 결과는 이번 검색 목록 밖에 있다.
            if call_index == 0 and (stimulus.recollection or current_cue) and not memory_query:
                report("seed", {
                    "origin": origin, "source_ids": source_ids,
                    "excerpt": stimulus.recollection, "cue": current_cue,
                })
            if call_index == 0 and pending_tool:
                report("previous_tool", {
                    "name": pending_tool.get("name"), "status": pending_tool.get("status"),
                    "args": ReasoningEngine.experience_for_prompt(pending_tool).get("args"),
                    "result": pending_tool.get("result"),
                })
            inference = {
                "index": call_index + 1, "origin": origin, "status": result.status, "error": error_notice or None,
                "model": cortex.model_name, "finish_only_reason": finish_only_reason,
                "input_time": stimulus.input_time,
                **({"observed": pending_view} if pending_view else {}),
                "contact_preference_in_prompt": bool(cortex.CONTACT_PREFERENCE_IN_PROMPT),
                **({"chat_presence": presence} if presence else {}),
                **({"chat": chat} if chat else {}),
                **({"ongoing": tool_conditions} if tool_conditions else {}),
                "contact_preference": cortex.CONTACT_PREFERENCE,
                "recent_count": history.exchanges, "recent_limit": step_limit, "recent_used": history.used,
                **({"recent": history.conversation} if history.conversation != first_recent and history.exchanges else {}),
                "recent_steps": history.steps,
                **({"earlier_steps_omitted": len(steps) - step_limit} if len(steps) > step_limit > 0 else {}),
                "seconds": round(call_seconds, 2),
                "prompt_tokens": result.prompt_tokens, "generated_tokens": result.generated_tokens,
                "cached_tokens": result.cached_tokens, "prompt_ns": result.prompt_ns,
                "generation_ns": result.generation_ns,
                "done_reason": result.done_reason,
                "body_before": body_before_reasoning, "body_after": _body_snapshot(body),
                "remaining_calls_before": max_calls - call_index,
                "remaining_tokens_before": remaining_tokens,
                "remaining_seconds_before": round(remaining_seconds, 2),
                # 수첩 원문은 처음 보낼 때와 내용이 바뀐 때에만 남긴다.
                "context_sources": [
                    key for key, data in (("recent", history.exchanges),
                                          ("activity", history.activity), ("facts", facts_context)) if data
                ],
                "memories": [
                    {**asdict(item), "text": text,
                     **({"original_text": item.text} if text != item.text else {})}
                    for item, text in zip(
                        memory_context, ReasoningEngine.memories_for_prompt(past_memories, recall_feedback, carried_detail),
                        strict=True,
                    )
                ],
            }
            if awake and allow_continuation:
                inference["drawer_guide"] = cortex.DRAWER_GUIDE
                if show_manuals:
                    inference["guide_reversed"] = bool(cortex.DRAWER_REVERSED)
            if not steps and origin in {"thought", "recall"}:
                inference["recall_seed"] = "provided" if origin == "recall" else (
                    "withheld" if stimulus.recall_withheld else "none"
                )
            inference.update(exposure)
            if result.status == "ok":
                inference.update(
                    thought=result.inner_monologue, continue_thinking=result.continue_thinking,
                    burden=result.burden, prediction=result.expected_emotions,
                    prediction_issue=result.prediction_issue, prediction_target=target,
                )
            if recent.omitted:
                inference["omitted_recent"] = [i + recent.offset for i in recent.omitted]
            if call_index and history.activity:
                inference["earlier_activity"] = history.activity
            if call_index and previous_experience:
                inference["earlier_experience"] = ReasoningEngine.experience_for_prompt(previous_experience)
            if call_index == 0:
                if input_assessment:
                    inference["assessment"] = input_assessment
                if user_message and prior_expectation is not None and memory_has_observation:
                    inference.update(previous_prediction=prior_expectation, input_surprise=surprise)
                # 이후 수첩과 최근 대화가 달라져도 시작 시점에 읽은 내용은 확인할 수 있게 한다.
                inference["initial_context"] = {
                    "recent": history.conversation, "facts": facts_context, "cue": previous_thought,
                    "activity": history.activity,
                    "experience": ReasoningEngine.experience_for_prompt(previous_experience),
                }
            elif facts_context != last_facts:
                inference["facts"] = facts_context
            last_facts = facts_context
            report("inference", inference)
        reasoning_calls += 1
        last_decision_limit = finish_only_reason
        if result.prompt_tokens is None:
            prompt_tokens_known = False
        else:
            prompt_tokens += result.prompt_tokens
        if result.generated_tokens is None:
            tokens_known = False
            remaining_tokens -= call_token_limit
        else:
            generated_tokens += result.generated_tokens
            remaining_tokens -= result.generated_tokens

        # 실패도 한 번으로 센다. 도구 실행·기억 조회를 반복하지 않고 결과를 보존한다.
        if result.retryable and retry_at is None and allow_continuation and body.can_think:
            delay = 1.0 if result.status == "overloaded" else 0.0
            if time.monotonic() + delay < deadline:
                retry_at = call_index + 1
                retry_cause = result.status
                if delay:
                    if interrupted():
                        stop_reason = "interrupted"
                        break
                    time.sleep(delay)
                continue

        step = {
            **({"goal": excerpt(user_message, 400)} if user_message else {}),
            "kind": "thinking", "origin": origin, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thought": excerpt(result.inner_monologue, STEP_THOUGHT_CHARS) if result.status == "ok" else "",
            "burden_before": previous_burden,
            "burden": result.burden,
            "body_before_reasoning": body_before_reasoning,
            "body_after_reasoning": _body_snapshot(body),
            "model_read": True,
        }
        if result.status != "ok":
            stop_reason = result.status
            step.update(kind="reasoning_error", status=result.status, error=result.error[:300])
            if last_experience.get("model_read") is False:
                # 읽지 못한 실제 결과를 새 오류로 덮지 않습니다. 다음 정상 호출이 함께 읽습니다.
                last_experience["followup_failure"] = step
            else:
                last_experience = step
            if result.status == "invalid":
                format_issue = error_notice
            if result.status in ("invalid", "truncated"):
                log.warning("추론 중단 · %s · %d번째 추론 · %s", cortex.model_name, call_index + 1, error_notice)
            break

        if awake and not result.display_only:
            seen_watch_failure = room.watch_failure
        if pending_view:
            step["observed"] = pending_view
            pending_view = ""
        inner_monologue = result.inner_monologue
        runtime_state.burden = result.burden
        # 정상 판단에 실제로 전달한 기억만 새 생각의 출처로 잇습니다. 조회 뒤 중단됐거나
        # 모델 응답이 실패한 경우 아직 읽지 못한 기록을 생각의 근거로 붙이지 않습니다.
        used_source_ids = list(dict.fromkeys(used_source_ids + [item.memory_id for item in memory_context]))
        thought_text = result.inner_monologue
        # 판단 기록과 실행은 같은 해석을 사용한다. 잘린 응답과 표시용 복구에는 실행 요청이 없다.
        tool_name, tool_args, tool_error = result.tool_request
        recall_query, recall_error = result.recall_query, result.recall_error
        if not result.display_only:
            runtime_state.unread_recall = None
            # 첫 정상 판단이 단서를 한 번 소비한다. 새 생각이 없으면 예전 생각을 되살리지 않는다.
            if not steps or thought_text:
                _remember_thought_cue(runtime_state, thought_text, from_dream=is_dream)
            steps.append((call_index + 1, step))
        if last_experience.get("model_read") is False:
            # 성공한 판단이 실제 결과를 읽은 뒤에만 미확인 표시를 지운다.
            last_experience["model_read"] = True
            if not user_message:
                if last_experience is before_activity:
                    before_activity = {}
                runtime_state.last_experience = before_activity
        # 미확인 결과를 처음 읽은 뒤에는 이전 활동과 같은 범위를 쓴다.
        previous_experience = {}
        pending_tool = {}
        last_experience = step

        thought_assessment = {}
        if thought_text:
            # 답변·침묵으로 끝나는 새 해석도 한 번 반영합니다. 원래 사건을 다시 섞거나
            # 외부 경험으로 학습하지 않으며, 복구용 표시 문구는 새 생각으로 쓰지 않습니다.
            try:
                emotion_token, current_arousal, surprise = emotion_net.evaluate(
                    visual_summary="", user_message="", internal_thought=thought_text,
                    expected_emotions=_current_emotion_distribution(emotion_net), allow_learning=False,
                    assessment=thought_assessment if report else None,
                )
                body.absorb_emotional_state(
                    valence=emotion_net.valence, surprise=surprise, arousal_hint=current_arousal,
                )
                # 꿈의 단서·도구 거절에 대한 놀람을 생각에 붙이지 않는다. 마지막 생각은 회상 단서로 이어간다.
                if (is_dream and not dream_thought) or surprise > inner_event_emotion[2]:
                    inner_event_emotion = (emotion_token, current_arousal, surprise, emotion_net.valence)
                    if is_dream:
                        dream_thought = thought_text
                        dream_sources = used_source_ids.copy()
                step["body_after_thinking"] = _body_snapshot(body)
            except Exception as error:
                # 선택적인 정서 갱신 실패가 이미 완성된 판단·답변을 버리게 하지는 않습니다.
                step["emotion_error"] = str(error)[:300]
                thought_assessment = {"kind": "internal", "learning_reason": "failed", "failure": str(error)[:300]}
                report_emotion_error("생각", error)

        if report:
            report("thought_assessment", {
                "index": call_index + 1, "assessment": thought_assessment,
                "body_before": body_before_reasoning, "body_after": _body_snapshot(body),
                "burden_before": previous_burden, "burden": result.burden,
                "skipped": None if thought_text else "no_thought",
            })
            # 추가 사고도 현재 수치를 바로 보여 준다. 화면 갱신 때문에 저장·평가를 다시 하지 않는다.
            live_state = _runtime_payload(eye, emotion_net, runtime_state)
            live_state.update(emotion_token=emotion_token, surprise=surprise, inference_index=call_index + 1)
            report("state", live_state)

        if not (tool_name or recall_query or recall_error):
            # 새 말은 다음 판단의 입력이다. 아직 보내지 않은 말은 다른 생각처럼 잠시 남긴다.
            # 앱 조작만 기다린다면 이미 완성한 대화 답변은 그대로 전한다.
            recipient = chat.get("reply_to", "") if result.recipient is None else result.recipient
            if is_dream or result.display_only or result.unclear_address:
                recipient = ""
            if interrupted() and not (interrupted_by == "control" and user_message and result.response_text):
                if interrupted_by == "input" and result.response_text and not (is_dream or result.display_only):
                    unspoken = (f"→ {recipient} · " if recipient else "") + result.response_text
                stop_reason = "interrupted"
                break
            # 말은 지금 전한다. 같은 작업에서 이어지는 판단은 남은 시간과 횟수를 그대로 쓴다.
            if target == "user":
                next_user_prediction = result.expected_emotions
            if result.response_text:
                step["kind"] = "reply"
                address = ""
                queued = False
                failure_reason = ""
                if recipient and recipient != "here":
                    # 전달할 본문과 내 쪽에서 볼 수신자·전송 결과를 분리한다.
                    try:
                        if conversation and not chat.get("paused") and recipient in chat.get("peers", ()):
                            queued = conversation.deliver(recipient, result.response_text)
                    except DeliveryUnknown:
                        queued = None
                    except (OSError, ValueError) as error:
                        failure_reason = f" {error}"
                    status = "전송 결과 미확인" if queued is None else ("수신함에 보냄" if queued else "이 앱에서만")
                    address = f"→ {recipient} ({status}){failure_reason} · "
                elif result.unclear_address and chat:
                    address = "→ 이 앱 (수신자 확인 불가) · "
                elif result.recipient == "" and not is_dream:
                    address = "→ 이 앱 (수신자 형식 오류) · "
                elif chat:
                    label = "이 앱 (응답 복구)" if result.display_only else "이 앱"
                    address = f"→ {label} · "
                words = address + result.response_text
                if not (is_dream or result.display_only):
                    # 전송 실패 뒤 생략한 말이 직전 상대에게 새어 나가지 않게 한다.
                    reply_to = recipient if queued else ""
                    if report:
                        explicit = None if result.unclear_address else result.recipient is not None
                        report("delivery", {"to": recipient, "queued": queued, "explicit": explicit})
                step["dream_response" if is_dream else "spoken"] = excerpt(
                    words, RECENT_CONTEXT_FIELD_CHARS,
                )
                step["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if not is_dream:
                    speeches.append((address, step["time"], words))
                response_text = "\n".join(filter(None, (response_text, words)))
                if report and not is_dream:
                    report("baby", words)
            if not result.continue_thinking:
                if not result.response_text:
                    step["kind"] = "rest"
                # 도중에 한 말과 마지막 판단을 구분한다. 말을 건넨 뒤 조용히 멈출 수도 있다.
                stop_reason = "answered" if result.response_text else "quiet"
                if not response_text and not thought_text:
                    _remember_thought_cue(runtime_state, "")
                completed = True
                break
            if not allow_continuation:
                stop_reason = finish_only_reason
                break
            if result.response_text and not is_dream:
                save_recent()
                if not save_progress(after="speech"):
                    stop_reason = "state_error"
                    break
            continue

        # 조회와 도구 모두 결과를 읽을 다음 판단이 있어야 시작한다.
        block_reason = ""
        if interrupted():
            stop_reason, block_reason = "interrupted", "Task interrupted."
        elif time.monotonic() >= deadline:
            stop_reason, block_reason = "time_limit", "Task time limit reached."
        elif finish_only_reason:
            stop_reason, block_reason = finish_only_reason, "Only a final response or silence was allowed."
        elif remaining_tokens < call_tokens:
            stop_reason, block_reason = "budget", "No follow-up decision is available in this turn."

        if recall_query or recall_error:
            # 기억 조회는 도구의 실행 권한이나 외부 관찰 학습을 거치지 않는다.
            if not block_reason and not body.can_think:
                stop_reason, block_reason = "rest", "The body needs rest before further retrieval."
            if block_reason or recall_error:
                recall_feedback = {
                    "query": recall_query, "status": "blocked" if block_reason else "invalid",
                    "message": f"Not executed: {block_reason or recall_error}",
                    "source_ids": [], "elapsed_seconds": 0.0, "requested_at_call": call_index + 1,
                }
                step.update(kind="recall", recall_result=recall_feedback)
                if report:
                    report("recall", recall_feedback)
                if block_reason:
                    if stop_reason == "rest" and user_message and allow_continuation:
                        # 추가 읽기는 쉬되, 기존 근거로 답하거나 보류할 마지막 판단은 허용합니다.
                        finish_only_reason = "rest"
                    else:
                        break
                if not save_progress(after="recall"):
                    stop_reason = "state_error"
                    break
                continue
            recall_started = time.monotonic()
            # 기억 ID는 대소문자를 구별한다. 철자를 고쳐 다시 찾을 때 앞선 빈 결과를 쓰지 않는다.
            query_key = (recall_query, emotion_net.arousal, emotion_net.mood)
            cached = query_key in recall_results
            if cached:
                retrieval = recall_results[query_key]
            else:
                retrieval = hippocampus.retrieve_memory(
                    recall_query, current_arousal=emotion_net.arousal, current_mood=emotion_net.mood,
                    detail=True,
                )
                # 일시적인 조회 실패는 같은 질문으로 다시 시도할 수 있습니다.
                if not retrieval.errors:
                    recall_results[query_key] = retrieval
            recalled = retrieval.memories
            if retrieval.current_interpretation:
                # 번호로 연 원문과 현재 해석은 함께 남고 함께 밀려나야 합니다.
                # 다음 검색이 조회 상태를 바꾸더라도 앞선 정정만 사라지지 않게 합니다.
                original, = recalled
                text = original.text + "\nCurrent interpretation of this record: " + retrieval.current_interpretation
                recalled = [replace(original, text=text)]
            memory_context = _merge_recalled_memories(recalled, memory_context)
            past_memories = [item.text for item in memory_context]
            recall_finished = time.monotonic()
            recall_feedback = _memory_lookup_feedback(
                recall_query, retrieval, recall_finished - recall_started, cached=cached,
            )
            carried_detail = ""
            if recalled:
                runtime_state.unread_recall = (ReasoningEngine.detail_id(recall_feedback), recalled)
            # 같은 조회 결과가 여러 추론에 남는다. 언제 찾았고 이번 작업에서 처음 본
            # 사건이 몇 건인지 구별한다. 같은 사건의 새 해석도 있으므로 가치 판단은 하지 않는다.
            recall_feedback.update(
                requested_at_call=call_index + 1,
                new_source_count=len(set(recall_feedback["source_ids"]).difference(used_source_ids)),
            )
            step.update(
                kind="recall", recall_result=recall_feedback, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                body_after_recall=_body_snapshot(body),
            )
            if report:
                report("recall", {
                    **recall_feedback, "storage": [item.storage for item in recalled],
                    "matches": [asdict(item) for item in retrieval.memories], "cached": cached,
                    **({"current_interpretation": retrieval.current_interpretation} if retrieval.current_interpretation else {}),
                })
            if not save_progress(after="recall"):
                stop_reason = "state_error"
                break
            continue

        usage = {}
        previous_observation = runtime_state.last_experience
        body_before_action = _body_snapshot(body)
        step.update(
            kind="tool", expected_emotions=result.expected_emotions,
            body_before_action=body_before_action, model_read=False,
        )
        stop_after_result = False
        repeated_write = None
        body_block = body.tool_block_reason(tool_name, is_dream=is_dream)
        if block_reason:
            if stop_reason == "rest" and body_block:
                block_reason = body_block
            tool_result = ToolResult(tool_name, tool_args, "blocked", f"Not executed: {block_reason}")
            stop_after_result = True
        elif tool_error:
            tool_result = ToolResult(tool_name, tool_args, "blocked", f"Not executed: {tool_error}")
        elif body_block:
            # 수면 중 실행 권한과 다음 판단을 할 여력은 다르다. 남은 여력은 매 판단 직전에 확인한다.
            tool_result = ToolResult(tool_name, tool_args, "blocked", body_block)
        else:
            try:
                tool_args = _coerce_tool_args(tool_args, tool_name)
                # 중복 검사와 예산은 실제로 저장할 코드에 적용한다. 기록은 요청한 단계 번호를 남긴다.
                request_args = tool_args
                if tool_name == "edit_tool" and isinstance(tool_args, dict):
                    tool_args = _edit_request(tool_args, steps)
                is_write = tool_name in WRITE_TOOLS
                request_key = _write_request_key(tool_name, tool_args, notepad) if is_write else ""
                if request_key in writes:
                    receipt = writes[request_key]
                    if not receipt.endswith(": success") or not _edit_changes_value(tool_name, tool_args, notepad):
                        repeated_write = receipt
            except OSError as error:
                tool_result = ToolResult(tool_name, tool_args, "error", f"Could not verify the saved value. Not saved: {error}")
            except ValueError as error:
                tool_result = ToolResult(tool_name, tool_args, "blocked", f"Not executed: {error}")
            else:
                if repeated_write is not None:
                    tool_result = ToolResult(
                        tool_name, tool_args, "blocked",
                        f"Same write skipped. Earlier result: {repeated_write}. Check it before retrying.",
                    )
                    if not repeated_write.endswith(": success"):
                        finish_only_reason = "after_tool"
                else:
                    tool_result, stop = execute_tool(tool_name, tool_args, emotion_token, request_key)
                    if stop:
                        stop_reason, stop_after_result = stop, True
                    if tool_result.status == "unknown":
                        finish_only_reason = "after_tool"

            if tool_name == "edit_tool" and isinstance(tool_args, dict):
                tool_result.args = request_args

        step.update(tool_result=asdict(tool_result), body_after_action=_body_snapshot(body),
                    time=time.strftime("%Y-%m-%d %H:%M:%S"))
        control_stop = tool_result.status == "blocked" and stop_after_result
        # 실행하지 않은 제안에는 복구할 결과가 없다. 다음 자율 활동을 막거나 꿈을 복구하지 않는다.
        if tool_result.status == "blocked":
            step.pop("model_read")
            runtime_state.last_experience = previous_observation
        else:
            runtime_state.last_experience = step
        tool_results.append(tool_result)
        if report:
            report("tool", {**asdict(tool_result), "draft": result.response_text, "usage": usage,
                            "requested_at_call": call_index + 1})
        record_memory = _record_memory(step["tool_result"])
        writing_changed = (tool_name in NOTE_WRITES or tool_name == "write_diary_file") and tool_result.status == "success"
        if record_memory is not None or writing_changed:
            if writing_changed:
                # 쓰기 전의 빈 목록과 검색 위치를 버리되 이미 찾은 날짜와 다른 글은 남긴다.
                changed_id = tool_args.get("id") if tool_name in NOTE_WRITES else None
                retained = []
                for item in memory_context:
                    if tool_name == "write_diary_file" and item.storage == "diary_index":
                        dates = item.text.partition("\n")[2]
                        if dates[:1].isdigit():
                            retained.append(replace(item, text="[Diary dates listed before writing]\n" + dates))
                        continue
                    if item.storage == "note_search":
                        page = retained_search(item.text, changed_id)
                        if page:
                            retained.append(replace(item, text=page))
                    elif item.memory_id != f"note:{changed_id}":
                        retained.append(item)
                memory_context = retained
            else:
                memory_context = _merge_recalled_memories([record_memory], memory_context)
            past_memories = [item.text for item in memory_context]
        # 긴 인자보다 실제 결과를 먼저 평가합니다. 실행·기록의 원래 ToolResult는 그대로입니다.
        observed_result = {"name": tool_result.name, "status": tool_result.status,
                           "result": tool_result.result_summary(), "args": tool_result.args}
        record_tool = tool_name in SELF_RECORD_TOOLS
        # 자기 서술이나 실행되지 않은 꿈속 제안이 도구에서 확인한 사실처럼 남지 않게 한다.
        if record_tool or tool_result.status == "blocked":
            observed_result.pop("args")
        observation_background = f"Goal (background): {step['goal']}\n" if user_message and not record_tool else ""
        observation = (
            "Actual tool observation: " + json.dumps(observed_result, ensure_ascii=False)
            + "\n" + observation_background
            + f"Fatigue during this action: {body_before_action['fatigue']:.3f} -> {body.fatigue:.3f}. "
            f"Reported burden before acting: {result.burden}."
        )
        # 이전에 쓴 기록을 읽는 일은 새 외부 사건이 아닙니다. 읽은 내용에 대한
        # 새로운 해석은 다음 추론의 thought에서 평가하고, 같은 기록을 다시 학습하지 않습니다.
        # 중복 방지·중단·마지막 판단 제한으로 실행하지 않은 제안을 새 외부 사건으로 학습하지 않는다.
        # 실제 도구 오류와 실행 과정에서 받은 제약 피드백은 계속 평가합니다.
        if (record_memory is None and repeated_write is None
                and not control_stop and stop_reason != "state_error"):
            try:
                tool_assessment = {}
                emotion_token, current_arousal, surprise = emotion_net.evaluate(
                    visual_summary="", user_message="", internal_thought="",
                    expected_emotions=result.expected_emotions, observation=observation,
                    assessment=tool_assessment if report else None,
                )
                if report and tool_assessment:
                    report("tool_assessment", tool_assessment)
                body.absorb_emotional_state(
                    valence=emotion_net.valence, surprise=surprise, arousal_hint=current_arousal,
                )
                if not is_dream and surprise > inner_event_emotion[2]:
                    inner_event_emotion = (emotion_token, current_arousal, surprise, emotion_net.valence)
                priority = _memory_priority(current_arousal, surprise)
                if not memory_has_observation or priority > _memory_priority(memory_emotion[1], memory_emotion[2]):
                    memory_target = f"tool result #{len(tool_results)}"
                    memory_emotion = (
                        emotion_token, current_arousal, surprise, emotion_net.valence, result.expected_emotions,
                    )
                if priority > salient_tool_priority:
                    salient_tool_index, salient_tool_priority = len(tool_results) - 1, priority
                memory_has_observation = True
            except Exception as error:
                # 정서 평가 오류가 이미 완료된 도구의 성공/실패를 바꾸지는 않습니다.
                step["emotion_error"] = str(error)[:300]
                report_emotion_error("도구 결과", error)
                finish_only_reason = "after_tool"
        if not save_progress(after="tool"):
            stop_reason = "state_error"
            break
        if stop_after_result:
            break

    if pending_view and interrupted_by == "input" and not room.interrupted_view:
        room.interrupted_view = pending_view
    if seen_watch_failure and seen_watch_failure == room.watch_failure:
        room.watch_failure = ""
    if completed:
        # 다른 작업에서 같은 내용을 다시 쓰는 것은 허용한다. 쉬는 동안의 생각으로
        # 중단된 사용자 작업의 기록이 사라지지는 않게 한다.
        runtime_state.pending_writes = {} if user_message else inherited_writes

    # 중단 안내를 발화로 저장하면 다음 대화에서 모델이 스스로 실패를 파악했다고 오인한다.
    if not completed and not notice and (user_message or tool_results):
        notice = _stopped_task_notice(stimulus.text if user_message else "", interrupted_by or stop_reason, tool_results)
    stop_info = {"interruption": interrupted_by} if stop_reason == "interrupted" else {}
    if report:
        report("finish", {
            **stop_info,
            "origin": origin, "reason": stop_reason, "calls": reasoning_calls,
            "spoke": bool(response_text) and not is_dream,
            "finish_only_reason": last_decision_limit or None,
            "prompt_tokens": prompt_tokens if prompt_tokens_known else None,
            "generated_tokens": generated_tokens if tokens_known else None,
            "tool_results": len(tool_results),
            **({"dream_response": response_text} if is_dream and response_text else {}),
            "seconds": round(time.monotonic() - started_at, 2),
            "remaining_calls": max(0, max_calls - reasoning_calls),
            "remaining_tokens": remaining_tokens,
            "remaining_seconds": round(max(0.0, deadline - time.monotonic()), 2),
        })
        if not completed and not is_dream and (
            user_message or response_text or tool_results or stop_reason in {"error", "timeout", "token_repeat", "overloaded"}
        ):
            report("stopped", {
                "reason": stop_reason, **stop_info,
                **({"detail": format_issue} if format_issue else {}),
                "tools": [{"name": item.name, "status": item.status} for item in tool_results],
            })
        elif user_message and completed and not response_text:
            report("quiet", "이번에는 답하지 않았어요.")

    memory_token, memory_arousal, memory_surprise, memory_valence, memory_expectation = memory_emotion
    # 실제 관찰이 있으면 발화 여부와 무관하게 같은 저장 기준을 적용한다.
    if not is_dream and memory_has_observation and _memory_priority(memory_arousal, memory_surprise)[0]:
        try:
            # 답의 근거가 도중에 바뀌었을 수 있다. 처음 평가한 사건과 마지막으로 본 장면을 구별한다.
            later_view = next((f" Before step {i} saw: {step['observed']}"
                               for i, step in reversed(steps) if step.get("observed")), "")
            burden = steps[-1][1]["burden"] if steps else None
            _store_interaction_memory(
                hippocampus=hippocampus, emotion_token=memory_token,
                current_arousal=memory_arousal, valence=memory_valence, surprise=memory_surprise,
                memory_kind=_classify_memory_kind(memory_valence, memory_arousal, memory_surprise),
                visual_summary=visual_summary, user_message=user_message,
                response_text=response_text, speeches=speeches, tool_results=tool_results,
                salient_tool_index=salient_tool_index,
                inner_monologue=inner_monologue, before_prediction=memory_expectation,
                memory_target=memory_target,
                next_prediction=next_user_prediction,
                self_directed_cue=cue_text,
                experience_text=(
                    (f"Emotion refers to {memory_target}. " if tool_results or later_view else "")
                    + (f"Reported burden: {burden}; " if burden is not None else "")
                    + f"Fatigue before this event / before memory storage: "
                    f"{episode_body_before['fatigue']:.3f} -> {body.fatigue:.3f}; "
                    f"Reasoning calls: {reasoning_calls}."
                    + (f" System stop: {interrupted_by or stop_reason}." if not completed else "")
                    + later_view
                ),
            )
        except Exception as error:
            message = f"사건 기억을 저장하지 못했습니다. {error}"
            log.exception(message)
            if report:
                report("error", message)
    recent_saved = save_recent() if user_message or (response_text and not is_dream) else None
    state_saved = save_progress()
    _remember_activity(
        runtime_state, steps, ended_by="" if completed else interrupted_by or stop_reason,
        unspoken=unspoken, view=visual_summary if steps else pending_view or visual_summary,
        origin=origin, speeches=speeches, saved=bool(recent_saved),
        failed_view=(reasoning_calls, pending_view) if steps and pending_view and not interrupted_by else None,
    )
    trace_end(stop_reason, **stop_info, state_saved=state_saved, recent_saved=recent_saved)
    return runtime_state


def _decision_feedback(
    steps: list[tuple[int, dict]], context: list[dict], feedback: dict, *,
    guide: int, awake: bool, can_act: bool, last_action: bool, new_view: bool = False,
) -> dict:
    """같은 생각과 같은 실행 결과를 구분한다. 반복됐다는 이유로 다음 선택을 막지 않는다."""
    info = {}
    hints = []
    if feedback.get("status") == "success" and feedback.get("name") in ("drawer", "calculate_math"):
        repeats = 0
        for _, earlier in reversed(steps):
            if new_view or earlier.get("tool_result") != feedback:
                break
            repeats += 1
            if earlier.get("observed"):
                break
        if repeats > 1:
            kind = "drawer" if feedback["name"] == "drawer" else "calculation"
            info[kind + "_repeats"] = repeats
            # 진단에는 실제 횟수, 모델에는 이번 입력에서 확인할 수 있는 횟수만 남긴다.
            visible = min(repeats, _step_count(context))
            if visible > 1:
                hints.append(f"Same {kind} request and result {visible} times in a row.")
        if feedback["name"] == "drawer":
            info.update(drawer_exposure(ReasoningEngine.experience_for_prompt(feedback)))
            if steps and info.get("drawer_input") and awake and can_act:
                hints.append(lookup_hint(info, feedback, context, guide=guide, last_action=last_action))
                if ("python" in info["drawer_items"] and info["drawer_input"] != "list"
                        and "No match. All tools:" not in feedback["result"]):
                    available = play_python.runtime_available()
                    info["python_importable"] = available
                    hints.append("Python module loaded. No code ran." if available
                                 else "Python module missing or incompatible.")
    elif context and steps and not new_view:
        last = context[-1]
        if (last.get("end_index") == steps[-1][0] and 0 < len(last.get("thought", "")) < STEP_THOUGHT_CHARS
                and not last.keys() & {"tool_result", "lookup", "observed", "spoken", "dream_response"}):
            # 설정에 따라 보이는 생각만 비교한다. 발췌한 문장의 생략 부분이 같다고 추정하지 않는다.
            info["thought_repeats"] = last["end_index"] - last["index"] + 1
            hints.append(f"The last {info['thought_repeats']} thoughts were identical. No new result arrived.")
    if can_act and hints:
        info["decision_hint"] = " ".join(hints)
    return info


def _step_for_prompt(step: dict, *, show_thought: bool, include_lookup_details: bool = False) -> dict:
    """판단과 그 결과를 함께 읽는다. 과거의 조회를 방금 다시 찾은 기록처럼 보이지 않게 한다."""
    entry = {}
    if step.get("spoken"):
        entry["spoken"] = step["spoken"]
    if show_thought and step.get("observed"):
        entry["observed"] = step["observed"]
    if show_thought and step.get("thought"):
        entry["thought"] = step["thought"]
    if "tool_result" in step:
        entry["tool_result"] = ReasoningEngine.experience_for_prompt(step["tool_result"])
    if lookup := step.get("recall_result"):
        if include_lookup_details:
            entry["lookup"] = ReasoningEngine.experience_for_prompt(lookup)
        elif show_thought:
            entry["lookup"] = {k: lookup[k] for k in ("query", "status") if k in lookup}
    return entry


def _step_count(rows: list[dict]) -> int:
    """같은 내용을 접어 표시한 경우에도 실제 판단 횟수를 센다."""
    return sum(row.get("end_index", row["index"]) - row["index"] + 1 for row in rows)


@dataclass(frozen=True)
class RecentContext:
    """모델 요청과 활동 기록이 같은 내용과 건수를 쓴다."""
    conversation: str
    exchanges: int
    activity: list[dict]
    steps: list[dict]
    used: int

    def shows_view(self, view: str) -> bool:
        return any(row.get("observed") == view or _observation_result(row) == view for row in self.steps)


def _recent_context_for_prompt(
    state: RuntimeState, recent: RecentSelection, steps: list[tuple[int, dict]], lookup: dict | None,
    *, limit: int, seconds: int, now: float, cue: str, previous: dict, view: str, exclude: tuple[str, ...],
) -> RecentContext:
    """한 번의 판단과 그 결과가 한 자리를 쓴다. 보관한 문답을 줄이거나 일부러 가린 자리를 채우지 않는다."""
    current = _steps_for_prompt(steps, limit, lookup)
    room = max(0, limit - len(steps))
    earlier = _recent_activity_context(
        state, now, cue, limit=room, seconds=seconds, previous=previous, current_view=view,
    )
    # 화면을 보며 답한 경우에도, 먼저 말을 건넨 경우에도 그 판단과 문답은 한 자리다.
    rows = state.recent_activity
    linked = [row for _, row in rows if row.get("_exchange")]
    non_chat = len(rows) - len(linked)
    # 이전 활동이 만료돼도 이번 작업에서 이미 밀려난 문답은 다시 끌어오지 않는다.
    recent.drop_first(len(recent.turns) - (room - non_chat))
    turns = recent.turns.copy()
    # 저장한 문답은 여러 판단을 묶을 수 있다. 이번에 남은 판단만 반영하고 저장본은 바꾸지 않는다.
    for i, row in enumerate(reversed(linked), 1):
        if i > len(turns):
            break
        if row.get("_separate_thought"):
            turns[-i] = dict(turns[-i], thought="")
    if 0 < len(linked) <= len(turns):
        first = next(row for _, row in rows if "_exchange" in row)
        if tail := first.get("_speech_tail"):
            i = len(linked)
            turns[-i] = dict(turns[-i], reply_time=tail[0], baby=tail[1])
    text = _format_recent_context(turns, omit=recent.omitted, exclude_thoughts=exclude)
    count = len(turns) - len(recent.omitted)
    return RecentContext(text, count, earlier, current, limit - room + non_chat + count)


def _steps_for_prompt(steps: list[tuple[int, dict]], limit: int, latest_lookup: dict | None) -> list[dict]:
    # 0으로 비교할 때도 방금 한 말과 새로 도착한 결과는 다음 판단에서 한 번 읽는다.
    rows = []
    lookup_index = (latest_lookup or {}).get("requested_at_call")
    # 응답 실패로 번호가 건너뛰어도 실제 판단만 센다. 반복을 묶기 전에 범위를 정한다.
    for index, step in steps[-max(1, limit):]:
        show_thought = limit > 0
        entry = _step_for_prompt(
            step, show_thought=show_thought, include_lookup_details=index == lookup_index,
        )
        # 꿈에서만 한 말은 같은 꿈 안에서만 이어진다.
        if show_thought and step.get("dream_response"):
            entry["dream_response"] = step["dream_response"]
        if entry:
            rows.append({"index": index, "time": step["time"], **entry})
    rows = _group_steps(rows)
    # 목록과 설명서를 번갈아 열어도 같은 본문은 마지막 한 곳에만 둔다. 원래 요청과 결과는 기록에 남긴다.
    latest = {}
    for row in reversed(rows):
        tool = row.get("tool_result", {})
        if tool.get("name") == "drawer" and tool.get("status") == "completed":
            result = tool["result"]
            if result in latest:
                row["tool_result"] = {**tool, "result": f"Same as Step {latest[result]}.", "same_as_step": latest[result]}
            else:
                latest[result] = row["index"]
    return rows


def _group_steps(rows: list[dict]) -> list[dict]:
    """먼저 기억 범위를 적용한 뒤 연달아 똑같이 보이는 단계만 묶는다. 원본은 건드리지 않는다."""
    grouped = []
    previous = None
    last = 0
    for row in rows:
        index = row["index"]
        content = {k: v for k, v in row.items() if k not in {"index", "time"}}
        if index == last + 1 and content == previous:
            grouped[-1]["end_index"] = index
            grouped[-1]["end_time"] = row["time"]
        else:
            grouped.append(row.copy())
        previous, last = content, index
    return grouped


def _speech_groups(speeches: list[tuple[str, str, str]]):
    """같은 상대에게 같은 방식으로 전달된 연속 발화를 같은 문답에 둔다."""
    for _, group in groupby(speeches, key=lambda line: line[0]):
        yield list(group)


def _exchange_links(steps: list[tuple[int, dict]], speeches: list[tuple[str, str, str]]) -> dict[int, dict]:
    """문답을 함께 저장한 판단에 표시한다. 다른 작업과 번호나 시각이 같아도 혼동하지 않는다."""
    spoken = [index for index, step in steps if "spoken" in step]
    if not spoken or len(spoken) != len(speeches):
        # 침묵·중단 안내·표시만 복구한 답은 마지막 판단과 함께 남는다.
        return {steps[-1][0]: {"_exchange": True}}
    links = {}
    start = 0
    for group in _speech_groups(speeches):
        for i, (_, stamp, _) in enumerate(group):
            link = {"_exchange": i == len(group) - 1}
            if i:
                link["_speech_tail"] = (stamp, recent_field("\n".join(text for _, _, text in group[i:])))
            links[spoken[start + i]] = link
        start += len(group)
    if steps[-1][0] != spoken[-1] and steps[-1][1]["origin"] == "user":
        # 마지막 말 뒤에 더 생각했다면 속생각은 그 판단과 함께 밀려나야 한다.
        links[spoken[-1]]["_separate_thought"] = True
    return links


def _remember_activity(
    state: RuntimeState, steps: list[tuple[int, dict]], *, ended_by: str, unspoken: str, view: str, origin: str,
    speeches: list[tuple[str, str, str]], saved: bool,
    failed_view: tuple[int, str] | None = None,
) -> None:
    """중간 과정과 끝난 사정을 함께 남긴다. 중단한 일을 별도 목표로 등록하지 않는다."""
    ended = state.clock.now()
    # 판단을 시작할 때 본 장면은 그 판단과 함께 남기고 새 자극으로 다시 평가하지 않는다.
    # 관찰기가 이미 길이를 제한한다. 여기서 다시 발췌하면 표 가운데 바뀐 숫자만 빠질 수 있다.
    if not state.recent_activity.maxlen:
        return
    if not steps and (saved or view and ended_by in {
        "input", "rest", "timeout", "time_limit", "invalid", "truncated", "error", "token_repeat", "overloaded",
    }):
        # 새 말이 끼어들거나 첫 호출이 실패해도, 한 번 본 장면을 다시 읽어 과금하지 않는다.
        entry = dict(index=0, origin=origin, time=time.strftime("%Y-%m-%d %H:%M:%S"), ended_by=ended_by) if view else {}
        if view:
            entry["observed"] = view
        if saved:
            entry["_exchange"] = True
        state.recent_activity.append((ended, entry))
        return
    links = _exchange_links(steps, speeches) if saved and steps else {}
    for index, step in steps[-state.recent_activity.maxlen:]:
        entry = _step_for_prompt(step, show_thought=True)
        if saved:
            entry.pop("spoken", None)
        if step is steps[0][1] and view:
            entry.setdefault("observed", view)
        if step is steps[-1][1]:
            # 후속 호출이 실패해도 문답에는 마지막 정상 판단의 생각이 남는다.
            # 말한 뒤 더 생각했다면 그 생각은 문답과 따로 이 단계에 남긴다.
            if origin == "user" and index in links and state.previous_inner_monologue:
                entry.pop("thought", None)
            if ended_by and not failed_view:
                entry["ended_by"] = ended_by
            if unspoken:
                entry["unsent_draft"] = excerpt(unspoken, STEP_THOUGHT_CHARS)
        if entry:
            entry.update(time=step["time"], origin=step["origin"], index=index)
        entry.update(links.get(index, {}))
        state.recent_activity.append((ended, entry))
    if failed_view:
        # 후속 호출에 전달한 장면은 응답이 실패해도 남긴다. 앞선 판단에 소급해 붙이지 않는다.
        index, observed = failed_view
        state.recent_activity.append((ended, dict(
            time=state.last_visual_time, origin=origin, index=index, observed=observed, ended_by=ended_by,
        )))


def _observation_result(row: dict) -> str:
    tool = row.get("tool_result", {})
    if tool.get("name") != "observe" or tool.get("status") not in {"success", "completed"}:
        return ""
    result = tool.get("result", "")
    if not isinstance(result, str):
        return ""
    # 반복 관찰의 첫 결과에는 본문 앞에 예약 간격이 붙는다.
    return result.partition(") ")[2] if result.startswith("(") else result


def _project_observation(row: dict, newer: str) -> str:
    """관찰을 시작한 도구와 이후 장면도 같은 순서로 비교한다. 추론용 사본만 줄인다."""
    view = _observation_result(row)
    if view and view == newer:
        tool = row["tool_result"]
        prefix = tool["result"].removesuffix(view)
        row["tool_result"] = dict(tool, result=prefix + "Same summary as the next view.")
    return view or newer


def _recent_activity_context(
    state: RuntimeState, now: float, cue: str, *, limit: int, seconds: int, previous: dict, current_view: str = "",
) -> list[dict]:
    """매 호출 직전, 이번 작업의 판단이 차지하고 남은 자리만 이전 활동에 쓴다."""
    earlier = state.recent_activity
    while earlier and (len(earlier) > limit or (seconds and now - earlier[0][0] >= seconds)):
        earlier.popleft()
    if not earlier:
        return []
    rows = [{k: v for k, v in entry.items() if not k.startswith("_")} for _, entry in earlier]
    last = rows[-1]
    if cue and last.get("thought") == excerpt(cue, STEP_THOUGHT_CHARS):
        del last["thought"]
    carried = _step_for_prompt(previous, show_thought=True)
    # 대화할 때마다 같은 곳을 본 경우에는 가장 최근 요약만 보낸다. A→B→A처럼 바뀐 순서는 유지한다.
    newer = current_view
    for row in reversed(rows):
        for key in ("tool_result", "lookup", "observed"):
            if not (value := row.get(key)):
                continue
            if key in {"tool_result", "lookup"}:
                if key == "tool_result":
                    newer = _project_observation(row, newer)
                # 직전 판단으로 결과를 보낼 때만 활동 사본에서 한 번 뺀다. 이후에는 한도까지 남는다.
                if row.get("origin") == previous.get("origin") and value == carried.get(key):
                    del row[key]
                    carried.clear()
            else:
                if value == newer:
                    del row[key]
                newer = value
    return _group_steps([row for row in rows if row.keys() - {"time", "origin", "index"}])


def _merge_recalled_memories(
    new_memories: list[RetrievedMemory], previous_memories: list[RetrievedMemory],
) -> list[RetrievedMemory]:
    # 새 질문의 결과를 먼저 두고, 이미 읽은 기억도 자리가 남으면 유지합니다.
    limit = MemoryManager.RECALL_CONTEXT_LIMIT
    memories: dict[str, RetrievedMemory] = {}
    for item in new_memories + previous_memories:
        memories.setdefault(item.memory_id, item)
        if len(memories) >= limit:
            break
    return list(memories.values())


def _record_memory(tool_result: dict[str, Any]) -> RetrievedMemory | None:
    if tool_result.get("status") != "success":
        return None
    text = tool_result.get("result", "")
    if not isinstance(text, str):
        return None
    if tool_result.get("name") == "read_diary_file":
        source = re.match(r"^\[Diary (\d{4}-\d{2}-\d{2}):", text)
        if source:
            position = re.search(r"; offset=(\d+);", text.partition("\n")[0])
            source_id = f"diary:{source.group(1)}" + (f":{position.group(1)}" if position else "")
            return RetrievedMemory(source_id, text, "diary")
    elif tool_result.get("name") == "list_diary_files":
        source = re.match(r"^\[Diary index: before=(latest|\d{4}-\d{2}-\d{2});", text)
        if source:
            return RetrievedMemory(f"diary:index:{source.group(1)}", text, "diary_index")
    elif tool_result.get("name") == "read_note":
        source = re.match(r"^\[Note (n[0-9a-f]{10}):", text)
        if source:
            return RetrievedMemory(f"note:{source.group(1)}", text, "note")
    elif tool_result.get("name") == "search_notes":
        page = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return RetrievedMemory(f"note:search:{page}", text, "note_search")
    return None


def _memory_lookup_feedback(
    query: str, retrieval: MemoryRetrieval, elapsed_seconds: float, *, cached: bool = False,
) -> dict[str, Any]:
    messages = {
        "ok": "Retrieved earlier memories, not new events.",
        "empty": "No matching memories were returned; this does not prove an event never happened.",
        "partial": "Some memory stores could not be read; the returned memories are incomplete.",
        "error": "Memory lookup failed; this does not mean no memories exist.",
    }
    message = messages[retrieval.status]
    if cached:
        message += " Reused this turn's lookup; no new database read."
    return {
        "query": query[:ReasoningEngine.MAX_RECALL_QUERY_CHARS],
        "status": retrieval.status,
        "message": message,
        "source_ids": [item.memory_id for item in retrieval.memories],
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def _retain_dream_on_waking(state: RuntimeState, hippocampus: MemoryManager) -> None:
    dream = state.last_inner_event
    if (
        dream.get("kind") != "dream" or dream.get("retained")
        or not dream.get("thought") or not dream.get("source_ids")
        or dream.get("surprise", 0.0) < DREAM_RETENTION_SURPRISE
    ):
        return
    # 기상 직전까지 남은 놀라운 생각 한 개만 가설로 보존한다. 새로운 외부 증거가 아니다.
    try:
        hippocampus.store_memory(
            content=f"Remembered source excerpt: {dream.get('source_excerpt', '')}\nThought: {dream['thought']}",
            emotion_token=dream.get("emotion_token", state.emotion_token),
            arousal_score=dream["arousal"], valence_score=dream["valence"],
            surprise_score=dream["surprise"], memory_kind="hypothesis",
            source="dream", source_ids=dream["source_ids"],
        )
    except Exception as error:
        # 기상 때 이미 큐에서 꺼낸 질문이 있을 수 있다. 꿈 보존 실패로 그 질문을 잃지 않는다.
        log.exception("꿈 기록 실패")
        return
    dream["retained"] = True


def _prefers_english_text(text: str) -> bool:
    hangul_count = len(re.findall(r"[가-힣]", text))
    latin_count = len(re.findall(r"[A-Za-z]", text))

    if hangul_count == 0 and latin_count > 0:
        return True
    if latin_count >= max(8, hangul_count * 2):
        return True
    return False

def _apply_autonomous_sleep_state(runtime_state: RuntimeState) -> bool:
    # 직전 휴식 구간의 수면 압력으로 먼저 판정한다. 깨어서 쉴 때부터 다시 활동 기회가 생긴다.
    if runtime_state.body_state.should_auto_wake():
        return _set_sleep_state(runtime_state, asleep=False, source="auto")
    if runtime_state.body_state.should_auto_sleep():
        return _set_sleep_state(runtime_state, asleep=True, source="auto")
    return False


def _set_sleep_state(runtime_state: RuntimeState, *, asleep: bool, source: str) -> bool:
    body = runtime_state.body_state
    if body.asleep == asleep and (not asleep or body.sleep_source == source):
        return False
    if asleep:
        runtime_state.playroom.close()
        body.mark_sleeping(source)
    else:
        body.mark_awake()
    # 예약과 재생은 종료해도 화면을 볼 수 있는 권한 자체는 보존한다.
    return True


# 아래 도구만 인자를 하나씩 꺼낸다. 그 외에는 함수 서명 또는 각 도구가 검사한다.
_NAMED_ARGS = {
    "calculate_math": ("expression",),
    "write_fact": ("key", "value"),
    "read_diary_file": ("date", "offset"),
    "list_diary_files": ("before",),
    "write_diary_file": ("title", "content"),
}


def _coerce_tool_args(tool_args: Any, name: str = "") -> Any:
    if not isinstance(tool_args, (dict, str)):
        raise ValueError("Tool args must be an object or a legacy string.")
    if isinstance(tool_args, str):
        parsed_args = parse_complete_json_object(tool_args)
        if parsed_args is not None:
            tool_args = parsed_args
        elif tool_args.strip().startswith(("{", "[", "```")):
            raise ValueError("Tool args contain incomplete or invalid JSON.")
    if isinstance(tool_args, dict) and name in _NAMED_ARGS:
        keys = [key.strip().lower() for key in tool_args]
        if len(set(keys)) != len(keys) or set(keys).difference(_NAMED_ARGS[name]):
            raise ValueError(f"Use each of these fields at most once: {', '.join(_NAMED_ARGS[name])}.")
        for key, value in zip(keys, tool_args.values()):
            if key in {"date", "before"} and not isinstance(value, str):
                raise ValueError(f"Use a YYYY-MM-DD string for {key} or omit it for the latest entries.")
    return tool_args


def _get_tool_arg(tool_args: Any, key: str) -> str:
    if isinstance(tool_args, dict):
        target_key = key.strip().lower()
        for raw_key, value in tool_args.items():
            if str(raw_key).strip().lower() == target_key:
                if value is None or isinstance(value, (dict, list)):
                    return ""
                return str(value).strip()
        return ""

    return str(tool_args).strip()

def _parse_fact_tool_args(tool_args: str) -> tuple[str, str]:
    if ":" not in tool_args:
        return "", ""
    key, value = tool_args.split(":", 1)
    return key.strip(), value.strip()


def _fit_excerpts(parts: list[str], remaining: int) -> list[str]:
    """짧은 항목을 먼저 담아 남은 자리를 긴 항목에 쓴다."""
    fitted = parts.copy()
    for count, index in enumerate(sorted(range(len(parts)), key=lambda i: len(parts[i]))):
        fitted[index] = excerpt(parts[index], remaining // (len(parts) - count))
        remaining -= len(fitted[index])
    return fitted


def _store_interaction_memory(
    hippocampus: MemoryManager,
    emotion_token: str,
    current_arousal: float,
    valence: float,
    surprise: float,
    memory_kind: str,
    visual_summary: str,
    user_message: str,
    response_text: str,
    tool_results: list[ToolResult],
    inner_monologue: str,
    before_prediction: dict[str, float] | None,
    memory_target: str,
    next_prediction: dict[str, float] | None,
    experience_text: str = "",
    self_directed_cue: str = "",
    salient_tool_index: int | None = None,
    speeches: list[tuple[str, str, str]] | None = None,
) -> None:
    event_tag = "[TRAUMA]" if memory_kind == "threat" else "[EPISODE]"
    context_text = user_message or "Silence"
    if not (user_message or visual_summary):
        # 새 경험은 실제 행동의 결과입니다. 떠올린 과거 사건 전문을 다시 저장하지 않습니다.
        context_text = "Self-directed action; previous thought or recall, not a new message"
        if self_directed_cue:
            context_text += ": " + self_directed_cue

    def scores(prediction: dict[str, float] | None) -> str:
        if prediction is None:
            return "none"
        return ", ".join(f"{key}={format_emotion_score(prediction[key])}" for key in ("JOY", "SAD", "ANG"))

    # 이번에 새로 한 예측과, 대표 사건의 오차를 계산할 때 이미 있던 예측을 함께 남깁니다.
    expected_text = f"next user input = {scores(next_prediction)} | Before {memory_target} = {scores(before_prediction)}"
    # 도구 결과와 예측을 보존하고, 나머지는 사건 전체가 한도를 넘을 때만 줄인다.
    suffix = f" | Experience: {experience_text}" if experience_text else ""
    template = (
        f"{event_tag} Screen observation: {{}} | Context: {{}} | "
        f"Expect: {expected_text} | Thought: {{}} | Spoke: {{}}"
    )
    # 이름과 인용문은 최근 대화와 사건 기억에 같은 표기로 남긴다.
    fields = [
        clean_record_text(text)
        for text in (visual_summary, context_text, inner_monologue, response_text or "(none)")
    ]
    # 중간 관찰을 더 남기느라 원래 들어갈 수 있던 대화와 생각을 줄이지 않는다.
    available = MemoryManager.MAX_MEMORY_CONTENT_CHARS - len(template.format(*fields) + suffix)
    suffix += _tool_results_for_memory(tool_results, salient_tool_index, available=available)
    remaining = MemoryManager.MAX_MEMORY_CONTENT_CHARS - len(template.format("", "", "", "") + suffix)
    fields = _fit_excerpts(fields, remaining)
    if speeches and len(fields[-1]) < len(response_text) and len({address for address, _, _ in speeches}) > 1:
        # 여러 상대에게 보낸 말을 한꺼번에 줄이면 뒤의 약속까지 첫 상대에게 전달한 것처럼 보인다.
        lines = [words for _, _, words in speeches]
        fields[-1] = "\n".join(_fit_excerpts(lines, len(fields[-1]) - len(lines) + 1))
    memory_content = template.format(*fields) + suffix
    hippocampus.store_memory(
        memory_content,
        emotion_token,
        current_arousal,
        valence_score=valence,
        surprise_score=surprise,
        memory_kind=memory_kind,
    )


def _saved_experience(step: dict) -> dict:
    # 대화 밖에서는 실제로 실행했지만 아직 읽지 못한 반환값만 재시작에 필요하다.
    if step.get("model_read") is False and step.get("tool_result", {}).get("status") == "blocked":
        return {}
    if step.get("origin") in {"dream", "recall", "thought", "observation"}:
        if step.get("model_read") is not False:
            return {}
        return {k: step[k] for k in ("origin", "kind", "time", "model_read", "tool_result") if k in step}
    # 사용자에게 전한 말은 최근 문답에서만 다시 읽는다. 제외한 문답이 되살아나지 않게 한다.
    return {k: v for k, v in step.items() if k not in {"spoken", "observed"}}


def _runtime_payload(eye: VisualObserver, emotion_net: EmotionEngine, state: RuntimeState) -> dict[str, Any]:
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "eyes_enabled": eye.enabled,
        "automatic_model": state.automatic_model,
        "model_label": state.model_label,
        "model_info": state.model_info,
        "model_choices": state.model_choices,
        "emotion_token": state.emotion_token,
        "arousal": emotion_net.arousal,
        "valence": emotion_net.valence,
        "mood": emotion_net.mood,
        "surprise": state.surprise,
        "body_state": state.body_state.to_dict(),
        "sleep_source": state.body_state.sleep_source,
        "previous_expected_emotions": state.previous_expected_emotions,
        "last_user_message": clean_record_text(state.last_user_message),
        "last_response": clean_record_text(state.last_response),
        "last_notice": clean_record_text(state.last_notice),
        "last_inner_monologue": clean_record_text(state.previous_inner_monologue),
        "last_visual_summary": clean_record_text(state.last_visual_summary),
        "last_visual_time": state.last_visual_time,
        "last_activity": state.last_activity,
        "last_inner_event": state.last_inner_event,
        "burden": state.burden,
        "last_experience": _saved_experience(state.last_experience),
        "pending_writes": state.pending_writes,
        "playroom": state.playroom.snapshot(),
        "settings": state.settings,
        "setting_log": state.setting_log,
    }


def _write_runtime_state(eye: VisualObserver, emotion_net: EmotionEngine, state: RuntimeState) -> dict[str, Any]:
    payload = _runtime_payload(eye, emotion_net, state)
    temp_path = RUNTIME_STATE_PATH.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        # 직전 꿈·회상은 화면과 기상 시점에만 쓴다. 실행을 넘겨 복구할 결과는 last_experience에 있다.
        json.dump({k: v for k, v in payload.items() if k != "last_inner_event"}, file, ensure_ascii=False, indent=2)
    replace_state_file(temp_path, RUNTIME_STATE_PATH)
    return payload


def _save_recent_context(turns: list[dict[str, str]], file_path: Path = RECENT_CONTEXT_PATH) -> None:
    trimmed_turns = turns[-RECENT_CONTEXT_MAX_TURNS:]
    temp_path = file_path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(trimmed_turns, file, ensure_ascii=False, indent=2)
    replace_state_file(temp_path, file_path)


def _append_recent_context(
    *,
    dad_message: str,
    speaker: str = "",
    baby_response: str = "",
    inner_monologue: str,
    notice: str = "",
    previous_turns: list[dict[str, str]] | None = None,
    input_time: str = "",
    speeches: list[tuple[str, str, str]] | None = None,
) -> list[dict[str, str]]:
    turns = _load_recent_context() if previous_turns is None else previous_turns.copy()
    lines = speeches or [("", "", baby_response)]
    for i, group in enumerate(_speech_groups(lines)):
        stamp = group[0][1]
        turns.append({
            "time": (input_time if not i and dad_message else stamp) or time.strftime("%Y-%m-%d %H:%M:%S"),
            "reply_time": stamp,
            "reply_end": group[-1][1] if len(group) > 1 else "",
            **({"speaker": speaker} if speaker and not i else {}),
            "dad": recent_field(dad_message) if not i else "",
            "baby": recent_field("\n".join(line[2] for line in group)),
            "notice": "",
            "thought": "",
        })
    turns[-1]["thought"] = recent_field(inner_monologue)
    turns[-1]["notice"] = recent_field(notice)
    _save_recent_context(turns)
    return turns


def _format_recent_context(
    turns: list[dict[str, str]], *, exclude_thoughts: tuple[str, ...] = (), omit: tuple[int, ...] = (),
) -> str:
    lines = []
    excluded = {recent_field(text) for text in exclude_thoughts if isinstance(text, str)}
    for index, turn in enumerate(turns):
        # 원래 위치에서 건너뛰어, 마지막 문답을 뺄 때 앞 문답의 속생각까지 달라지지 않게 한다.
        if index + 1 in omit:
            continue
        # 대화에는 중단 사유만 보낸다. 화면용 결과 목록은 실제 단계·미확인 결과와 중복된다.
        notice = turn.get("notice", "").partition("\n")[0]
        reply = f"Baby: {turn['baby']}" if turn.get("baby") else ""
        if reply and (stamp := turn.get("reply_time")):
            if turn.get("reply_end") and turn["reply_end"] != stamp:
                stamp += " – " + turn["reply_end"]
            reply = f"[{stamp}] {reply}"
        if notice:
            reply += (" | " if reply else "") + f"System notice: {notice}"
        thought = turn.get("thought", "").strip()
        # 별개의 과거 사건에서 같은 생각을 했다는 기록까지 지우지 않습니다.
        repeated = index == len(turns) - 1 and thought in excluded
        note = f" | Thought: {thought}" if thought and not repeated and thought != turn.get("baby", "").strip() else ""
        message = spoken_by(turn.get("speaker", ""), turn.get("dad", ""))
        incoming = f"[{turn.get('time', '')}] User: {message}" if turn.get("dad") else ""
        if incoming or reply:
            lines.append("- " + " | ".join(filter(None, (incoming, reply))) + note)
    return "\n".join(lines)


def _classify_memory_kind(valence: float, arousal: float, surprise: float) -> str:
    if valence < -0.35 and arousal > 0.45:
        return "threat"
    if valence > 0.35 and arousal > 0.35:
        return "reward"
    if surprise > MEMORY_STORE_SURPRISE_THRESHOLD:
        return "surprise"
    return "episode"


def _extract_emotion_value(emotion_token: str, key: str) -> float:
    match = re.search(rf"{key}:([-+]?[0-9]*\.?[0-9]+)", emotion_token)
    if not match:
        return 0.0
    return BodyState.coerce_float(match.group(1), 0.0)



def _parse_diary_tool_args(tool_args: str) -> tuple[str, str]:
    if ":" not in tool_args:
        return "", ""
    title, content = tool_args.split(":", 1)
    return title.strip(), content.strip()

def _validated_diary_date(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Diary date must be YYYY-MM-DD or latest.")
    value = value.strip()
    if not value or value.lower() == "latest":
        return ""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Diary date must be YYYY-MM-DD or latest.")
    try:
        time.strptime(value, "%Y-%m-%d")
    except ValueError as error:
        raise ValueError("Diary date is invalid.") from error
    return value


def _diary_files() -> list[Path]:
    diary_dir = Path("diary")
    if diary_dir.is_symlink() or diary_dir.is_junction():
        raise ValueError("Diary directory links cannot be read.")
    if diary_dir.exists() and not diary_dir.is_dir():
        raise ValueError("Diary path is not a directory.")
    files = []
    if not diary_dir.exists():
        return []
    for path in diary_dir.iterdir():
        if (
            not re.fullmatch(r"\d{4}-\d{2}-\d{2}_daily_diary\.md", path.name)
            or path.is_symlink() or not path.is_file()
        ):
            continue
        try:
            _validated_diary_date(path.name[:10])
        except ValueError:
            continue
        files.append(path)
    return sorted(files, reverse=True)


def _list_diary_files(before: str = "") -> str:
    """List dated files without loading their bodies; the cursor excludes its own date."""
    before = _validated_diary_date(before)
    files = [path for path in _diary_files() if not before or path.name[:10] < before]
    page = files[:DIARY_LIST_PAGE_SIZE]
    next_before = page[-1].name[:10] if len(files) > len(page) else "end"
    header = f"[Diary index: before={before or 'latest'}; next_before={next_before}; dates only]"
    return header + "\n" + ("\n".join(path.name[:10] for path in page) or "No diary files found.")


def _read_diary_file(date: str = "", offset: int | None = None) -> str:
    """Read a bounded character range; omitted offset starts at the latest entry."""
    date = _validated_diary_date(date)
    if offset is not None and (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0):
        raise ValueError("Diary offset must be a non-negative integer or null.")
    diary_dir = Path("diary")
    if diary_dir.is_symlink() or diary_dir.is_junction():
        raise ValueError("Diary directory links cannot be read.")
    if date:
        file_path = diary_dir / f"{date}_daily_diary.md"
    else:
        files = _diary_files()
        if not files:
            raise FileNotFoundError("No diary entries found.")
        file_path = files[0]

    if file_path.is_symlink():
        raise ValueError("Diary links cannot be read.")
    text = file_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Diary entry is empty.")
    if offset is None:
        offset = max(0, text.rfind("### 🕒 생각 기록 시각"))
    if offset >= len(text):
        raise ValueError("Diary offset is outside the file. Use an offset returned by an earlier read.")
    end = min(len(text), offset + MAX_DIARY_READ_CHARS)
    next_offset = str(end) if end < len(text) else "end"
    header = (
        f"[Diary {file_path.name[:10]}: prior self-written note, not a new event; "
        f"offset={offset}; next_offset={next_offset}]"
    )
    return header + "\n" + text[offset:end]


def _diary_text(title: str, content: str) -> tuple[str, str]:
    # 일기에는 인용 부호나 줄바꿈도 그대로 남긴다. 한자를 지운 채 성공으로 알리지 않는다.
    if has_forbidden_han(title) or has_forbidden_han(content):
        raise ValueError("Diary not written: use a title and content without Han characters.")
    return title.strip(), content.strip()


def _write_diary_file(title: str, content: str, current_emotion: str) -> str:
    title, content = _diary_text(title, content)
    if not title or not content:
        raise ValueError("write_diary_file expects title/content")
    if len(title) > 120:
        raise ValueError("Diary title exceeds 120 characters")
    if len(content) > MAX_DIARY_ENTRY_CHARS:
        raise ValueError(f"Diary content exceeds {MAX_DIARY_ENTRY_CHARS} characters")

    diary_dir = Path("diary")
    date_prefix = time.strftime("%Y-%m-%d")
    file_path = diary_dir / f"{date_prefix}_daily_diary.md"
    if diary_dir.is_symlink() or diary_dir.is_junction() or file_path.is_symlink():
        raise ValueError("Cannot write a diary through a symbolic link.")

    try:
        file_size = file_path.stat().st_size
    except FileNotFoundError:
        file_size = 0

    full_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = f"# 아기의 일기장 (Baby's diary) ({date_prefix})\n" if file_size == 0 else ""
    entry += (
        f"### 🕒 생각 기록 시각 (Time): {full_timestamp}\n"
        f"- **기록 제목 (Subject):** {title}\n"
        f"- **당시 내면 정서 (Brain State):** `{current_emotion}`\n\n"
        f"#### 👶 내적 사유 내용 (Thoughts) \n{content}\n\n"
        "---\n\n"
    )
    if file_size + len(entry.encode("utf-8")) > MAX_DAILY_DIARY_BYTES:
        raise ValueError(f"Diary limit reached for {file_path}")

    diary_dir.mkdir(exist_ok=True)
    with file_path.open("a", encoding="utf-8", newline="") as diary_file:
        diary_file.write(entry)

    return f"Diary successfully appended to {file_path}"

def _current_emotion_distribution(emotion_net: EmotionEngine) -> dict[str, float]:
    return emotion_scores(emotion_net.valence, emotion_net.arousal)


def _body_snapshot(body: BodyState) -> dict[str, Any]:
    # 마지막 fatigue_delta는 기억 작업 등 한 번의 변동뿐입니다. 단계별 전후값으로 비용을 구분합니다.
    return {
        "fatigue": round(body.fatigue, 4),
        "arousal": round(body.arousal, 4),
        "thought_readiness": round(body.thought_readiness, 4),
        "asleep": body.asleep,
    }


def _write_summary(name: str, args: Any) -> str:
    if name == "write_file":
        label = _get_tool_arg(args, "name")
    elif name in NOTE_WRITES or name == "edit_tool":
        label = _get_tool_arg(args, "id") or "new"
    else:
        label = _fact_args(args)[0] if name == "write_fact" else _diary_args(args)[0]
    return f"{name} ({excerpt(label, 120)})"


def _missing_write_receipts(
    writes: dict[str, str], pending_tool: dict, activity: list[dict], limit: int,
) -> list[str]:
    receipts = list(writes.values())
    for result in [pending_tool, *(row["tool_result"] for row in activity if "tool_result" in row)]:
        if result.get("name") not in WRITE_TOOLS or result.get("status") not in {"success", "completed", "unknown"}:
            continue
        status = "success" if result["status"] == "completed" else result["status"]
        receipt = f"{_write_summary(result['name'], result.get('args'))}: {status}"
        if receipt in receipts:
            receipts.remove(receipt)
    # 중단이 거듭돼도 한 작업 분량까지만 보여 준다. 중복 실행 검사는 전체 기록을 쓴다.
    return [
        item.removesuffix(": success") + ": completed" if item.endswith(": success") else item
        for item in receipts[-limit:]
    ]


def _write_request_key(tool_name: str, tool_args: Any, notepad: FactNotepad) -> str:
    """현재 작업에서 실제로 같은 쓰기가 되는 별칭·정규화까지 비교합니다."""
    canonical_args = tool_args
    if tool_name == "write_fact":
        key, value = _fact_target(tool_args, notepad)
        canonical_args = {"key": key, "value": value}
    elif tool_name == "write_diary_file":
        title, content = _diary_text(*_diary_args(tool_args))
        canonical_args = {"title": title, "content": content}
    elif tool_name in NOTE_WRITES:
        canonical_args = note_changes(tool_name, tool_args)
    canonical = json.dumps([tool_name, canonical_args], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _edit_request(args: dict, steps: list[tuple[int, dict]]) -> dict:
    """이번 작업에서 직접 실행한 소스만 고른다. 입력 자료나 출력은 저장하지 않는다."""
    if "id" in args:
        args = {**args, "id": tool_id(args["id"])}
    if "from_step" not in args:
        return args
    number = args["from_step"]
    if set(args) != {"id", "from_step"} or type(number) is not int:
        raise ValueError("Use only id and an integer from_step.")
    result = next((step.get("tool_result", {}) for index, step in steps if index == number), {})
    if result.get("name") == "python" and result.get("status") == "success":
        code = result["args"].get("code")
        if isinstance(code, str):
            return {"id": args["id"], "code": code}
    raise ValueError("Choose a successful python step with inline code in this activity.")


def _edit_changes_value(name: str, args: Any, notepad: FactNotepad) -> bool:
    """이미 성공한 수정이라도 그 뒤 값이 바뀌었다면 되돌릴 수 있다. 글 추가·폐기는 계속 보호한다."""
    if name == "write_file":
        # 놀이방 파일만 복원하거나 사람이 옮겨 둔 경우 저장 기록과 현재 파일이 다를 수 있다.
        return not play_files.name_in_use(args["name"])
    if name == "write_fact":
        key, value = _fact_target(args, notepad)
        return notepad.facts.get(key) != value
    if name == "edit_tool":
        if "position" in args:
            return True
        return custom_tools.load_custom().get(args["id"]) != args.get("code")
    if name == "write_note" and "id" in args:
        return not note_edit_matches(args)
    return False


def _fact_target(tool_args: Any, notepad: FactNotepad) -> tuple[str, str]:
    key, value = _fact_args(tool_args)
    return notepad.key_for_write(key), FactNotepad._clean_fact_text(value)

def _fact_args(tool_args: Any) -> tuple[str, str]:
    if isinstance(tool_args, dict):
        return _get_tool_arg(tool_args, "key"), _get_tool_arg(tool_args, "value")
    return _parse_fact_tool_args(str(tool_args))

def _diary_args(tool_args: Any) -> tuple[str, str]:
    if isinstance(tool_args, dict):
        return _get_tool_arg(tool_args, "title"), _get_tool_arg(tool_args, "content")
    return _parse_diary_tool_args(str(tool_args))

def _execute_requested_tool(
    tool_name: str, tool_args: Any, notepad: FactNotepad, emotion_token: str = "",
    *, body_state: BodyState | None = None, room: Playroom | None = None, eye: VisualObserver | None = None,
    should_stop: Callable[[], bool] | None = None, usage: dict | None = None,
) -> ToolResult:
    """허용된 도구만 실행하고 실제 성공·실패·미실행·반영 불명을 돌려줍니다."""

    if tool_name == "calculate_math":
        expression = _get_tool_arg(tool_args, "expression")
        try:
            result = calculate_math(expression, raise_errors=True)
            return ToolResult(tool_name, tool_args, "success", result)
        except Exception as error:
            return ToolResult(tool_name, tool_args, "error", str(error))

    if tool_name in SELF_RECORD_READS:
        try:
            if tool_name == "search_notes":
                result = search_notes(tool_args, _diary_files)
            elif tool_name == "read_note":
                result = read_note(tool_args)
            elif tool_name == "list_diary_files":
                result = _list_diary_files(_get_tool_arg(tool_args, "before"))
            else:
                offset = next(
                    (value for key, value in tool_args.items() if str(key).strip().lower() == "offset"), None,
                ) if isinstance(tool_args, dict) else None
                result = _read_diary_file(_get_tool_arg(tool_args, "date"), offset=offset)
            if body_state is not None:
                body_state.on_memory_read(1, effort=MemoryManager.RECENT_MEMORY_READ_EFFORT)
            return ToolResult(tool_name, tool_args, "success", result)
        except (OSError, UnicodeError) as error:
            return ToolResult(tool_name, tool_args, "error", f"Record read failed: {error}")
        except ValueError as error:
            return ToolResult(tool_name, tool_args, "blocked", f"Not read: {error}")

    if tool_name in NOTE_WRITES:
        try:
            result = change_note(tool_name, tool_args)
            if body_state is not None:
                body_state.on_memory_write(memory_kind="diary")
            return ToolResult(tool_name, tool_args, "success", result)
        except ValueError as error:
            return ToolResult(tool_name, tool_args, "blocked", f"Not saved: {error}")
        except OSError as error:
            return ToolResult(tool_name, tool_args, "error", f"Note save failed. Previous notes retained. {error}")

    if tool_name == "write_diary_file":
        diary_title, diary_content = _diary_args(tool_args)
        if not diary_title or not diary_content:
            return ToolResult(tool_name, tool_args, "blocked", "Not executed: write_diary_file expects title/content.")
        try:
            result = _write_diary_file(diary_title, diary_content, emotion_token)
            if body_state is not None:
                body_state.on_memory_write(memory_kind="diary")
            return ToolResult(tool_name, tool_args, "success", result)
        except (OSError, UnicodeError) as error:
            return ToolResult(
                tool_name, tool_args, "unknown",
                f"Diary write failed; part of the entry may exist. Do not retry automatically. {error}",
            )
        except ValueError as error:
            return ToolResult(tool_name, tool_args, "blocked", str(error))

    if tool_name == "write_fact":
        key, value = _fact_args(tool_args)
        try:
            saved_key, saved_value = write_fact(notepad, key, value)
            if body_state is not None:
                body_state.on_memory_write(memory_kind="fact")
            return ToolResult(tool_name, tool_args, "success", f"fact saved: {saved_key} = {saved_value}")
        except ValueError as error:
            return ToolResult(tool_name, tool_args, "blocked", f"Not saved: {error}")
        except OSError as error:
            return ToolResult(tool_name, tool_args, "error", f"Fact save failed; previous facts retained. {error}")

    if room is not None and eye is not None and (tool_name == "drawer" or tool_name in TOOLS):
        try:
            output = room.execute(tool_name, tool_args, eye, should_stop=should_stop)
            return ToolResult(tool_name, tool_args, "success", output)
        except (PermissionError, FileExistsError, TypeError) as error:
            return ToolResult(tool_name, tool_args, "blocked", f"Not executed: {error}")
        except BrowserUnavailable as error:
            if usage is not None:
                usage["setup_hint"] = error.hint
            return ToolResult(tool_name, tool_args, "error", str(error))
        except (ValueError, OSError, RuntimeError, OverflowError) as error:
            return ToolResult(tool_name, tool_args, "error", str(error))
    return ToolResult(tool_name, tool_args, "blocked",
                      f"Not executed: unknown tool {tool_name}. Check its drawer id for a call example.")


def _stopped_task_notice(user_message: str, reason: str, results: list[ToolResult]) -> str:
    """후속 추론이 끝나지 않아도 실행 전 약속 대신 확인된 결과를 남깁니다."""
    english = _prefers_english_text(user_message)
    reasons = {
        "input": ("A new message is waiting.", "새 말이 기다리고 있어요."),
        "cancel": ("Stopped by the user.", "중단 요청으로 작업을 멈췄어요."),
        "control": ("App control requested.", "앱 설정을 적용하기 위해 작업을 멈췄어요."),
        "interrupted": ("Task stopped.", "작업을 멈췄어요."),
        "budget": ("Task limit reached.", "이번 작업의 실행 한도에 도달했어요."),
        "time_limit": ("Task time limit reached.", "이번 작업의 시간 한도에 도달했어요."),
        "timeout": ("Model response timed out.", "모델 응답 대기 시간이 지났어요."),
        "rest": ("Not enough energy to continue.", "더 생각할 여력이 없어 작업을 멈췄어요."),
        "after_tool": (
            "No further actions allowed after the previous tool request.",
            "앞선 도구 요청을 처리한 뒤에는 추가 작업을 할 수 없어 멈췄어요.",
        ),
        "state_error": ("Could not save progress.", "진행 상황을 저장하지 못해 멈췄어요."),
        "error": ("Model response unavailable.", "모델의 응답을 받지 못했어요."),
        "token_repeat": ("Ollama stopped repetitive output.", "응답에 같은 내용이 반복돼 Ollama가 생성을 중단했어요."),
        "overloaded": ("Ollama is temporarily unavailable.", "Ollama가 지금은 요청을 처리할 수 없어요."),
        "invalid": ("Invalid model response.", "모델의 응답을 읽지 못했어요."),
        "truncated": ("Model response cut short.", "모델의 응답이 중간에 끊겼어요."),
    }
    messages = [reasons.get(reason, reasons["error"])[0 if english else 1]]
    status_labels = {"success": "실행 완료", "error": "실행 오류", "blocked": "미실행", "unknown": "저장 여부를 확인할 수 없음"}
    for item, group in groupby(results):
        times = sum(1 for _ in group)
        status = "completed" if item.status == "success" else item.status
        if not english:
            status = status_labels[item.status]
        if times > 1:
            status += f" × {times}" if english else f" {times}회"
        label = item.name
        if item.name == "drawer" and item.status == "success":
            status = status.replace("실행 완료", "조회 완료")
        if item.name == "calculate_math" and item.status != "blocked":
            expression = _get_tool_arg(item.args, "expression")
            if expression:
                label = expression
        messages.append(f"[{status}] {label} → {item.result_summary()}")
    return "\n".join(messages)

def _tool_results_for_memory(
    results: list[ToolResult], salient_index: int | None = None, *, available: int = 0,
) -> str:
    if not results:
        return ""
    # 정서 평가를 대표하는 결과와 마지막 결과는 항상 보존한다.
    indices = sorted({salient_index if salient_index is not None else 0, len(results) - 1})
    parts = []
    for index in indices:
        item = results[index]
        # 메모 본문과 검색어 속 추측은 활동 기록에서만 확인한다.
        omit_args = item.status == "blocked" or item.name == "search_notes" or item.name in SELF_RECORD_KEYS
        args = "" if omit_args else json.dumps(
            item.args, ensure_ascii=False, sort_keys=True,
        )
        request = clean_record_text(item.name)[:80]
        if args:
            request += f"({excerpt(clean_record_text(args), 120)})"
        result = excerpt(clean_record_text(item.result_summary()), 400)
        status = "COMPLETED" if item.status == "success" else item.status.upper()
        parts.append(f" | [TOOL {status} #{index + 1}] {request}: {result}")
    primary = "".join(parts)
    # 예를 들어 서랍과 탭 닫기 사이에 실제로 무엇을 봤는지 남긴다. 나머지가 나눠 쓸
    # 공간은 결과 한 건 이내다. 검색용 발췌(episode_parts)는 기존 두 결과에 계속 배정한다.
    spare = min(400, available - len(primary))
    if spare <= 0 or len(indices) == len(results):
        return primary
    prefix = " | Other tool results:"
    share = (spare - len(prefix)) // (len(results) - len(indices))
    other = []
    for index, item in enumerate(results):
        if index in indices:
            continue
        label = f" #{index + 1} {clean_record_text(item.name)} ({item.status}): "
        if share > len(label) + len(" ... "):
            other.append(label + excerpt(clean_record_text(item.result_summary()), share - len(label)))
    return prefix + "".join(other) + primary if other else primary

def _memory_priority(arousal: float, surprise: float) -> tuple[bool, float]:
    # 각성과 놀람의 저장 문턱은 다릅니다. 단순 최대값 비교로 저장 대상이 탈락하지 않게 합니다.
    eligible = arousal > MEMORY_STORE_AROUSAL_THRESHOLD or surprise > MEMORY_STORE_SURPRISE_THRESHOLD
    return eligible, max(arousal, surprise)
