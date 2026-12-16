from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import experiment
import config
import model_loading
import model_profiles
from activity_log import ActivityLog, source_identity
from embedding_input import embedding_mode
from body import BodyState
from emotion import EmotionEngine
from interaction import (
    InputQueue, RecentSelection, RECENT_CONTEXT_FIELD_CHARS, RECENT_CONTEXT_MAX_TURNS, RECENT_CONTEXT_PATH,
    load_recent_context as _load_recent_context,
)
from memory import FactNotepad, MemoryManager, MemoryRetrieval, RetrievedMemory
from notes import NOTE_WRITES, change_note, note_changes, read_note, retained_search, search_notes
from perception import VisualObserver
from reasoning import ReasoningEngine
from rest import RestScheduler
from tools import (
    SELF_RECORD_READS,
    calculate_math, emotion_scores, excerpt, format_emotion_score, has_forbidden_han,
    parse_complete_json_object, parse_emotion_prediction,
    remove_forbidden_han, replace_state_file, runtime_fields, write_fact,
)

MAIN_LOOP_INTERVAL = 15
MEMORY_STORE_AROUSAL_THRESHOLD = 0.2
MEMORY_STORE_SURPRISE_THRESHOLD = 0.3
RUNTIME_STATE_PATH = Path("runtime_state.json")
INNER_EVENT_LIFETIME = 300.0  # 꿈과 최근 내부 활동의 짧은 표시 흔적(초).
DREAM_RETENTION_SURPRISE = 0.55

SCREEN_COMMANDS = {"/eyes off": False, "/화면 끄기": False, "/eyes on": True, "/화면 켜기": True}
SLEEP_COMMANDS = ("/자자", "/잘자", "/sleep", "/go to sleep", "/close your eyes")
WAKE_COMMANDS = ("/일어나", "/wake", "/wake up", "/open your eyes")

# Explicit whitelist of safe tools, even under traumatic state
SAFE_TOOLS = SELF_RECORD_READS | {"calculate_math", "write_diary_file"}
WRITE_TOOLS = NOTE_WRITES | {"write_fact", "write_diary_file"}
SELF_RECORD_TOOLS = SELF_RECORD_READS | NOTE_WRITES | {"write_diary_file"}
TOOL_NAME_ALIASES = {
    "calculator": "calculate_math",
    "math": "calculate_math",
    "diary": "write_diary_file",
    "list_diary": "list_diary_files",
    "read_diary": "read_diary_file",
    "write_diary": "write_diary_file",
    "fact": "write_fact",
}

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
        return self.result


# 대화창 제어 명령은 모두 슬래시로 시작합니다.
# 자연어 자자/잘자/sleep은 대화로 남긴다. /sleep과 화면 관찰 설정은 별개다.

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
    # 화면 관찰을 켤 때·끌 때 직접 고른 로컬 모델. 빈 값은 장비 기준 선택이다.
    model_choices: dict[str, str] = field(default_factory=lambda: model_profiles.slot_choices(None))
    last_inner_event: dict[str, Any] = field(default_factory=dict)
    inner_event_expires_at: float = 0.0
    recall_cue: str = ""  # 현재 생각의 검색 단서. 지속되는 대화 기록과 분리한다.
    recall_cue_from_dream: bool = False
    recall_cue_expires_at: float | None = None  # 잠결의 단서만 시간에 따라 사라진다.
    last_activity: str = "rest"
    emotion_token: str = ""
    surprise: float = 0.0
    last_visual_summary: str = ""
    arousal: float = 0.0
    valence: float = 0.0
    mood: float = 0.0
    body_state: BodyState = field(default_factory=BodyState)
    burden: float | None = None
    # 실제 도구 반환값은 정상 추론이 읽을 때까지 보존합니다. 꿈의 해석과는 별개입니다.
    last_experience: dict[str, Any] = field(default_factory=dict)
    # 도중에 다른 도구를 써도 끝내지 못한 작업의 쓰기 결과를 잊지 않는다.
    pending_writes: dict[str, str] = field(default_factory=dict)
    settings: dict[str, float] = field(default_factory=dict)
    setting_log: list[dict] = field(default_factory=list)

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
            previous_inner_monologue=remove_forbidden_han(str(data.get("last_inner_monologue", ""))),
            last_response=remove_forbidden_han(str(data.get("last_response", ""))),
            last_notice=remove_forbidden_han(str(data.get("last_notice", ""))),
            last_user_message=remove_forbidden_han(str(data.get("last_user_message", ""))),
            eyes_enabled=eyes_enabled,
            model_choices=model_profiles.slot_choices(data.get("model_choices")),
            emotion_token=str(data.get("emotion_token", "")),
            surprise=surprise,
            last_visual_summary=remove_forbidden_han(str(data.get("last_visual_summary", ""))),
            arousal=arousal,
            valence=valence,
            mood=mood,
            body_state=body_state,
            burden=burden,
            last_experience=last_experience,
            pending_writes=pending_writes,
            settings=data.get("settings", {}),
            setting_log=setting_log[-50:],
        )


def main_loop(
    interval_sec: int = MAIN_LOOP_INTERVAL, *, ui: InputQueue, eyes_enabled: bool | None = None,
    recent_selection: RecentSelection | None = None,
) -> None:
    # 기존 상태를 읽을 수 있는지 먼저 확인해 잘못된 초기값으로 실행하지 않는다.
    runtime_state = RuntimeState.load()
    recent = _load_recent_context()
    if eyes_enabled is not None:
        runtime_state.eyes_enabled = eyes_enabled
    notepad = FactNotepad()
    eye = VisualObserver(enabled=runtime_state.eyes_enabled)
    print("[System] 임베딩 모델과 정서 기억을 불러오는 중입니다.", flush=True)
    emotion_net = EmotionEngine()
    emotion_net.load_state(runtime_state.arousal, runtime_state.valence, runtime_state.mood)
    print("[System] 사건 기억을 연결하는 중입니다.", flush=True)
    hippocampus = MemoryManager(body_state=runtime_state.body_state, encoder=emotion_net.encoder)
    cortex = ReasoningEngine(body_state=runtime_state.body_state)

    def refresh_model(choices: dict[str, str] | None = None) -> None:
        if choices is not None:
            runtime_state.model_choices = model_profiles.slot_choices(choices)
        runtime_state.model_info = cortex.select_model(eye.enabled, choices=runtime_state.model_choices)
        runtime_state.model_label = cortex.model_label
        runtime_state.automatic_model = cortex.automatic_model
        print(f"[System] 추론 모델 · {runtime_state.model_info}", flush=True)

    initial_choices = ui.requested_model()
    refresh_model(initial_choices)
    scheduler = RestScheduler()
    owners, specs = experiment.controls(runtime_state.body_state, emotion_net, hippocampus, scheduler, cortex)
    experiment.apply(owners, specs, runtime_state.settings)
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
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "embedding_revision": model_loading.LOADED_EMBEDDING_REVISION,
        "requested_embedding_revision": config.EMBEDDING_MODEL_REVISION,
        "embedding_view": embedding_mode(),
        "emotion_embedding_view": embedding_mode(emotion=True),
        "embedding_max_tokens": getattr(emotion_net.encoder, "max_seq_length", None),
        "settings": {key: runtime_state.settings.get(key, spec["default"]) for key, spec in specs.items()},
        "limits": _reasoning_limits(cortex),
        "body": runtime_state.body_state.to_dict(),
    })
    trace = journal.event if journal.mode != "off" and not journal.failed else None
    cortex.trace = hippocampus.trace = emotion_net.trace = trace

    log_failure_reported = False

    def report(kind: str, value: object) -> None:
        nonlocal log_failure_reported
        journal.event(kind, value)
        if journal.failed and not log_failure_reported:
            log_failure_reported = True
            ui.report("notice", "활동 기록을 저장하지 못했습니다. 저장 폴더를 확인해 주세요. 대화는 계속합니다.")
        # 상세 원문은 파일에만 남기고 화면의 활동 큐는 기존 형식을 유지합니다.
        if kind not in {"cycle_start", "cycle_end", "digest_result", "command"}:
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
        print(f"[System / ERROR] {message}")

    if journal.mode != "off" and not journal.failed:
        message = f"활동 기록 저장 위치: {journal.directory}"
        print(f"[System] {message}")
        ui.report("notice", message)
    report("controls", specs)
    report("history", recent)
    if recent_selection:
        numbers = ", ".join(map(str, recent_selection.omitted))
        ui.report("notice", f"첫 질문에서만 최근 대화 {numbers}번을 제외해요.")
    try:
        publish_model(initial_choices)
        # 재시작 전 공백은 회복으로 소급하지 않는다. 작업이 끝난 시각부터 다음 루프까지가
        # 실제 휴식이다. 모델·기억·화면·도구 처리에 걸린 시간은 여기에 들어가지 않는다.
        rest_started = time.monotonic()
        runtime_state.body_state.update_social_need(rest_started)
        next_save = rest_started
        while True:
            now = time.monotonic()
            rest_seconds = _advance_rest(runtime_state, emotion_net, scheduler, now - rest_started, now)
            # 모델 설치는 대화 입력이 아니다. 진행 중인 도구 호출과 후속 판단은 같은 모델로 마친다.
            choices = ui.requested_model()
            if choices is not None:
                refresh_model(choices)
                publish_model(choices)
            requested = ui.requested_settings()
            if requested is not None:
                _change_settings(ui, runtime_state, eye, emotion_net, owners, specs, requested, report=report)
            user_message = ui.get_and_clear()
            if user_message is None:
                report("state", _write_runtime_state(eye, emotion_net, runtime_state))
                print("\n[System] 입력이 닫혀 대화를 종료합니다.")
                break
            was_asleep = runtime_state.body_state.asleep
            idle_sleep = False
            _apply_autonomous_sleep_state(runtime_state)
            if was_asleep != runtime_state.body_state.asleep:
                next_save = now
            if was_asleep and not runtime_state.body_state.asleep:
                _retain_dream_on_waking(runtime_state, hippocampus)
            was_asleep = runtime_state.body_state.asleep

            if user_message:
                runtime_state.last_activity = "user"
                journal.event("input", user_message)
                if _handle_command(
                    user_message, eye, emotion_net, hippocampus, notepad, runtime_state,
                    refresh_model=refresh_model, report=report,
                ):
                    report("command", {"handled": True})
                elif recent_selection and recent_selection.turns != _load_recent_context():
                    # 수첩 직접 저장 등으로 문답 순서가 밀리면 다른 대화를 빼고 진행하지 않는다.
                    ui.report("user", user_message)
                    report("error", "최근 대화가 바뀌어 이 질문을 처리하지 않았어요. 제외 실험을 취소했어요.")
                    recent_selection = None
                else:
                    ui.report("user", user_message)
                    visual_summary = _observe_if_awake(eye, runtime_state.body_state)
                    _run_reasoning_cycle(
                        eye=eye, emotion_net=emotion_net, hippocampus=hippocampus,
                        notepad=notepad, cortex=cortex, runtime_state=runtime_state,
                        visual_summary=visual_summary, user_message=user_message,
                        is_silence_event=False, trauma_memory="", flashback_memory="",
                        should_interrupt=ui.has_pending_input, cancellation_requested=ui.cancellation_requested,
                        report=report, recent_selection=recent_selection,
                    )
                    recent_selection = None
            elif not ui.should_interrupt_idle():
                activity = scheduler.choose_activity(
                    runtime_state.body_state, hippocampus.pending_memory_count(), rest_seconds, now,
                    pending_cold=(
                        hippocampus.pending_cold_count()
                        if scheduler.COLD_REVIEW_INTERVAL > 0 and now >= scheduler.cold_retry_at else 0
                    ),
                )
                idle_sleep = activity == "rest" and was_asleep and scheduler.SLEEP_SPEED > 1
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
                        print(f"[System / ERROR] Archived recollection review failed: {error}")
                    if review["status"] != "interrupted":
                        scheduler.record_cold_review(int(review["status"] == "changed"), time.monotonic())
                    report("cold_review_done", {**review, "body": runtime_state.body_state.to_dict()})
                elif activity == "digest" and not ui.should_interrupt_idle():
                    changed_count = 0
                    try:
                        changed_count = hippocampus.restructure_hierarchical_memory(
                            cortex, should_interrupt=ui.should_interrupt_idle,
                        )
                        if changed_count:
                            print(f"[System] Memory restructured: {changed_count} item(s) changed.")
                    except Exception as error:
                        report("error", f"기억 정리를 건너뛰었습니다. {error}")
                        print(f"[System / ERROR] Memory restructure skipped: {error}")
                    if changed_count or not ui.should_interrupt_idle():
                        scheduler.record_digest(changed_count, time.monotonic())
                    report("digest_result", {"changed": changed_count, "body": runtime_state.body_state.to_dict()})
                elif activity == "thought" and not ui.should_interrupt_idle():
                    try:
                        _run_idle_thought(
                            eye, emotion_net, hippocampus, notepad, cortex, runtime_state, ui,
                            report,
                        )
                    except Exception as error:
                        # 선택적 회상 실패가 새 입력 처리와 상태 저장까지 끊지 않게 한다.
                        report("error", f"자율 활동을 건너뛰었습니다. {error}")
                        print(f"[System / ERROR] Idle thought skipped: {error}")

            if was_asleep and not runtime_state.body_state.asleep:
                _retain_dream_on_waking(runtime_state, hippocampus)
            runtime_state.body_state.update_social_need(time.monotonic())
            # 배속으로 조용히 자는 동안에도 화면은 갱신하되, 파일은 평소 간격으로 저장한다.
            if idle_sleep and now < next_save:
                report("state", _runtime_payload(eye, emotion_net, runtime_state))
            else:
                report("state", _write_runtime_state(eye, emotion_net, runtime_state))
                next_save = time.monotonic() + interval_sec
            rest_started = time.monotonic()
            try:
                # 배속만큼 자주 판정해 한 번의 긴 점프로 꿈·정리 기회를 건너뛰지 않는다.
                speed = scheduler.SLEEP_SPEED if runtime_state.body_state.asleep else 1.0
                ui.wait(interval_sec / speed)
            except KeyboardInterrupt:
                # 대기 중 종료된 경우에만 지금까지 쉰 시간을 반영한다.
                now = time.monotonic()
                _advance_rest(runtime_state, emotion_net, scheduler, now - rest_started, now)
                raise
    except KeyboardInterrupt:
        runtime_state.body_state.update_social_need(time.monotonic())
        _write_runtime_state(eye, emotion_net, runtime_state)
        print("\n[System] Baby stopped.")
    finally:
        warning = cortex.release_model(exiting=True)
        if warning:
            print(f"[System] {warning}")
        journal.event("session_end", {"body": runtime_state.body_state.to_dict()})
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
        # 앞선 작업에 쓴 시간까지 이전 설정으로 반영합니다.
        state.body_state.update_social_need(time.monotonic())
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
    report("state", saved)
    report("settings_changed", entry)
    report("settings_done", "")


def _advance_rest(
    state: RuntimeState, emotion: EmotionEngine, scheduler: RestScheduler, elapsed: float, now: float,
) -> float:
    state.body_state.update_social_need(now)
    elapsed = max(0.0, elapsed)
    speed = scheduler.SLEEP_SPEED if state.body_state.asleep else 1.0
    extra = elapsed * (speed - 1.0)
    # 짧게 유지하는 생각과 정리 재시도도 함께 앞당긴다. 기록 날짜와 호출 제한은 실시간이다.
    state.inner_event_expires_at -= extra
    if state.recall_cue_expires_at is not None:
        state.recall_cue_expires_at -= extra
    scheduler.digest_retry_at -= extra
    scheduler.cold_retry_at -= extra
    _recover_during_rest(state, emotion, elapsed + extra, now)
    return elapsed + extra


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
    state.recall_cue = excerpt(" ".join(remove_forbidden_han(thought).split()), 600)
    state.recall_cue_from_dream = bool(state.recall_cue) and from_dream
    state.recall_cue_expires_at = (
        time.monotonic() + INNER_EVENT_LIFETIME if state.recall_cue and state.body_state.asleep else None
    )


def _peek_thought_cue(state: RuntimeState) -> str:
    if state.recall_cue_expires_at is not None and time.monotonic() >= state.recall_cue_expires_at:
        return ""
    return state.recall_cue


def _take_thought_cue(state: RuntimeState) -> str:
    cue = _peek_thought_cue(state)
    # 실제 자율 판단을 시도할 때 소비하며, 계속 재개할 목표로 보존하지 않는다.
    _remember_thought_cue(state, "")
    return cue


def _observe_if_awake(eye: VisualObserver, body: BodyState) -> str:
    if body.asleep or not eye.enabled:
        return ""
    return eye.generate_summary(eye.capture_display())


def _run_idle_thought(
    eye: VisualObserver,
    emotion_net: EmotionEngine,
    hippocampus: MemoryManager,
    notepad: FactNotepad,
    cortex: ReasoningEngine,
    state: RuntimeState,
    ui: InputQueue,
    report: Callable[[str, object], None] | None = None,
) -> None:
    if not state.body_state.can_think or state.last_experience.get("model_read") is False:
        return  # 아직 읽지 못한 도구 결과를 덮지 않고, 사용자 입력과 휴식을 기다립니다.
    if ui.should_interrupt_idle():
        return
    # 발생 여부를 먼저 뽑았으므로 여기서부터만 실제 관찰·기억 읽기 비용이 생긴다.
    visual_summary = _observe_if_awake(eye, state.body_state)
    if ui.should_interrupt_idle():
        return
    if visual_summary in VisualObserver.UNAVAILABLE_SUMMARIES:
        visual_summary = ""
    if visual_summary and visual_summary != state.last_visual_summary:
        _run_reasoning_cycle(
            eye=eye, emotion_net=emotion_net, hippocampus=hippocampus,
            notepad=notepad, cortex=cortex, runtime_state=state,
            visual_summary=visual_summary, user_message="",
            is_silence_event=True, trauma_memory="", flashback_memory="",
            should_interrupt=ui.should_interrupt_idle, report=report,
        )
        return
    thought_cue = _peek_thought_cue(state)
    seed, source_ids = hippocampus.sample_dream_seed(thought_cue=thought_cue)
    if not (seed or thought_cue) or ui.should_interrupt_idle():
        return  # 빈 기억을 채우려고 고정된 꿈 문장을 만들지 않는다.
    dreaming = state.body_state.asleep
    recall = f"[{'Dream' if dreaming else 'Recall'}] {seed}" if seed else ""
    _run_reasoning_cycle(
        eye=eye, emotion_net=emotion_net, hippocampus=hippocampus,
        notepad=notepad, cortex=cortex, runtime_state=state,
        visual_summary="", user_message="", is_silence_event=False,
        trauma_memory="", flashback_memory=recall, is_dream=dreaming, source_ids=source_ids,
        initial_thought=thought_cue,
        should_interrupt=ui.should_interrupt_idle, report=report,
    )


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
    visual_summary: str,
    user_message: str,
    is_silence_event: bool,
    trauma_memory: str,
    flashback_memory: str,
    *,
    is_dream: bool = False,
    source_ids: list[str] | None = None,
    initial_thought: str = "",
    should_interrupt: Callable[[], bool] | None = None,
    report: Callable[[str, object], None] | None = None,
    cancellation_requested: Callable[[], bool] | None = None,
    recent_selection: RecentSelection | None = None,
) -> RuntimeState:
    # 대기 중인 다음 메시지와 직접 중단을 구별한다. 입력 평가까지 진행했다면
    # 그 입력과 중단 사실도 남겨, 다음 대화에서 어느 입력에 예측을 썼는지 혼동하지 않게 한다.
    cancel_notice = "답변을 만들기 전에 작업을 멈췄어요."

    def cancelled_before_inference() -> bool:
        if not cancellation_requested or not cancellation_requested():
            return False
        if report:
            report("notice", cancel_notice)
        return True

    if cancelled_before_inference():
        if report:
            report("cycle_end", {"origin": "user" if user_message else "thought", "reason": "interrupted",
                                 "stage": "before_retrieval"})
        return runtime_state
    body = runtime_state.body_state
    if not user_message and (
        not body.can_think or runtime_state.last_experience.get("model_read") is False
        or (should_interrupt and should_interrupt())
    ):
        return runtime_state

    started_at = time.monotonic()
    body.update_social_need(started_at)
    # 한 작업을 시작할 때의 한도를 기록합니다. 마지막 호출은 관찰한 결과를 정리할 수 있게 남겨 둡니다.
    max_calls, call_tokens = cortex.MAX_REASONING_CALLS, cortex.MAX_CALL_TOKENS
    deadline = started_at + cortex.MAX_TURN_SECONDS
    internal_recall = bool(trauma_memory or flashback_memory) and not user_message
    internal_activity = not (user_message or visual_summary) and bool(
        trauma_memory or flashback_memory or initial_thought
    )
    origin = (
        "user" if user_message else "dream" if is_dream else "recall" if internal_recall
        else "thought" if internal_activity else "observation"
    )
    last_experience = runtime_state.last_experience if user_message else {}
    episode_body_before = _body_snapshot(body)
    if report:
        report("cycle_start", {"origin": origin, "input": user_message, "body": episode_body_before,
                               "source_ids": source_ids or [], "cue": initial_thought, "limits": _reasoning_limits(cortex)})

    def trace_end(reason: str, **details: object) -> None:
        if report:
            report("cycle_end", {"origin": origin, "body": _body_snapshot(body),
                                 "arousal": emotion_net.arousal, "valence": emotion_net.valence,
                                 "mood": emotion_net.mood, "reason": reason, **details})

    # 화면을 읽지 못한 사실은 질문에 답할 때만 알려 주고, 관찰·기억으로 쓰지 않는다.
    screen_context = visual_summary
    if visual_summary in VisualObserver.UNAVAILABLE_SUMMARIES:
        visual_summary = ""
    memory_query = user_message or trauma_memory or flashback_memory or visual_summary
    # 회상 단서는 이미 읽었습니다. 같은 자료로 검색을 반복해 비용과 꿈을 증폭하지 않습니다.
    initial_retrieval = MemoryRetrieval([], []) if internal_activity else hippocampus.retrieve_memory(
        memory_query, current_arousal=emotion_net.arousal, current_mood=emotion_net.mood,
    )
    if report:
        if screen_context:
            report("screen", screen_context)
        if initial_retrieval.errors:
            report("retrieval_error", initial_retrieval.errors)
    if cancelled_before_inference():
        trace_end("interrupted", stage="initial_retrieval")
        return runtime_state
    memory_context = initial_retrieval.memories
    past_memories = [item.text for item in memory_context]
    used_source_ids = list(dict.fromkeys(source_ids or []))
    # 검색 순위는 질문뿐 아니라 당시 기분·각성에도 의존합니다. 세 입력이 같을 때만
    # 결과를 재사용해, 새 해석으로 상태가 바뀐 뒤에는 다른 기억을 찾을 여지를 둡니다.
    # 추가 조회는 후보 선택과 건수가 달라 초기 검색 결과를 재사용하지 않습니다.
    recall_results: dict[tuple[str, float, float], MemoryRetrieval] = {}
    recall_feedback = None
    if initial_retrieval.errors:
        recall_feedback = _memory_lookup_feedback(memory_query, initial_retrieval, time.monotonic() - started_at)
    if recent_selection:
        recent_turns, omit_recent = recent_selection
    else:
        recent_turns = _load_recent_context() if user_message else []
        omit_recent = ()
    recent_context = ""
    retrieved_memory_context = "\n".join(past_memories)
    has_external_observation = bool(
        user_message or (eye.enabled and visual_summary and visual_summary != runtime_state.last_visual_summary)
    )
    # 꿈/회상은 해석 직전 감정과 얼마나 달라졌는지만 봅니다. 외부 대화의 예측을 소비하거나
    # 그 차이를 새 외부 증거로 학습하지 않습니다. 기상 때 남길 드문 꿈의 단서로만 씁니다.
    prior_expectation = (
        runtime_state.previous_expected_emotions if user_message
        else _current_emotion_distribution(emotion_net) if internal_activity or is_dream else None
    )

    def report_emotion_error(stage: str, error: Exception) -> None:
        message = f"{stage} 정서 평가를 마치지 못했습니다. {error}"
        print(f"[System / ERROR] {message}")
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
            print(f"[System / ERROR] {message}")
            if report:
                report("error", message)
            trace_end("state_error", stage="prediction_consumption")
            return runtime_state

    input_assessment = {}
    memory_has_observation = has_external_observation
    if internal_activity and not internal_recall:
        # 이미 평가한 생각은 문맥으로만 잇고, 새로 떠오른 해석을 아래에서 한 번 평가합니다.
        emotion_token, current_arousal, surprise = emotion_net.to_prompt_token(), emotion_net.arousal, 0.0
    else:
        try:
            emotion_token, current_arousal, surprise = emotion_net.evaluate(
                visual_summary=visual_summary,
                user_message=user_message,
                internal_thought="",
                is_silence=is_silence_event,
                expected_emotions=prior_expectation,
                trauma_memory=trauma_memory,
                flashback_memory=flashback_memory,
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
    expected_emotions = None if user_message else runtime_state.previous_expected_emotions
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
    pending_memory = _record_memory(pending_tool)
    if pending_memory is not None:
        # 중단 전에 읽은 파일을 다시 열거나 과금하지 않고, 아직 못 읽은 본문을 판단에 전달합니다.
        memory_context = _merge_recalled_memories([pending_memory], memory_context)
        past_memories = [item.text for item in memory_context]
        retrieved_memory_context = "\n".join(past_memories)
    if pending_tool.get("name") in WRITE_TOOLS and pending_tool.get("status") in {"success", "unknown"}:
        # 이전 버전이 남긴 마지막 미확인 결과도 같은 방식으로 보호한다.
        try:
            key = _write_request_key(pending_tool["name"], _coerce_tool_args(pending_tool.get("args")), notepad)
            writes.setdefault(key, f"{pending_tool['name']}: {pending_tool['status']}")
        except ValueError:
            pass
    inherited_writes = dict(writes)
    remaining_tokens = max_calls * call_tokens
    generated_tokens = prompt_tokens = reasoning_calls = 0
    tokens_known = prompt_tokens_known = True
    finish_only_reason = last_decision_limit = ""
    response_text = inner_monologue = notice = ""
    last_private_thought, same_thought_count = "", 0
    stop_reason = "budget"
    completed = False

    def save_progress(*, publish: bool = True) -> bool:
        if user_message:
            runtime_state.previous_expected_emotions = expected_emotions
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
                "source_excerpt": (trauma_memory or flashback_memory)[:600],
                "surprise": peak_surprise, "valence": valence, "arousal": arousal,
                "emotion_token": token, "tool_result": _tool_results_for_memory(tool_results, salient_tool_index),
                "experience": last_experience,
            }
            runtime_state.inner_event_expires_at = time.monotonic() + INNER_EVENT_LIFETIME
        if visual_summary:
            runtime_state.last_visual_summary = visual_summary
        runtime_state.emotion_token, runtime_state.surprise = emotion_token, surprise
        runtime_state.arousal = emotion_net.arousal
        runtime_state.valence = emotion_net.valence
        runtime_state.mood = emotion_net.mood
        try:
            saved = _write_runtime_state(eye, emotion_net, runtime_state)
            if publish and report:
                report("state", saved)
        except OSError as error:
            message = f"진행 상황을 저장할 수 없습니다. {error}"
            print(f"[System / ERROR] {message}")
            if report:
                report("error", message)
            return False
        return True

    def save_recent() -> bool:
        try:
            _append_recent_context(
                dad_message=user_message, baby_response=response_text, inner_monologue=inner_monologue, notice=notice,
            )
            return True
        except (OSError, ValueError, RuntimeError) as error:
            message = f"최근 대화를 저장하지 못했습니다. 저장 폴더를 확인해 주세요. {error}"
            print(f"[System / ERROR] {message}")
            if report:
                report("error", message)
            return False

    def execute_tool(
        name: str, args: Any, token: str, write_key: str,
    ) -> tuple[ToolResult, str]:
        """쓰기 직전 상태와 실제 결과를 구분한다. 두 번째 반환값은 즉시 중단할 사유다."""
        if write_key:
            if name in NOTE_WRITES:
                label = args.get("id", "new")
            else:
                label = _fact_args(args)[0] if name == "write_fact" else _diary_args(args)[0]
            summary = f"{name} ({label[:120]})"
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
        if should_interrupt and should_interrupt():
            stop = "interrupted"
            outcome = ToolResult(name, args, "blocked", "Not executed: task interrupted.")
        elif time.monotonic() >= deadline:
            stop = "time_limit"
            outcome = ToolResult(name, args, "blocked", "Not executed: task time limit reached.")
        else:
            outcome = _execute_requested_tool(name, args, notepad, token, body_state=body)
        if write_key:
            if outcome.status in {"success", "unknown"}:
                writes[write_key] = f"{summary}: {outcome.status}"
            else:
                del writes[write_key]
        return outcome, stop

    for call_index in range(max_calls):
        if call_index == 0 and cancelled_before_inference():
            if user_message:
                notice = cancel_notice
                recent_saved = save_recent()
                state_saved = save_progress()
                trace_end("interrupted", stage="before_inference", state_saved=state_saved, recent_saved=recent_saved)
            else:
                trace_end("interrupted", stage="before_inference")
            return runtime_state
        if (call_index > 0 or not user_message) and should_interrupt and should_interrupt():
            stop_reason = "interrupted"
            break
        if remaining_tokens <= 0:
            stop_reason = "budget"
            break
        if not body.can_think and not user_message:
            stop_reason = "rest"
            break

        # 마지막 판단만 요청한 이유를 그대로 남긴다. 모델이 그래도 행동을
        # 제안했을 때 피로나 앞선 도구 제한을 호출 한도 초과로 기록하지 않는다.
        if not finish_only_reason:
            if call_index == max_calls - 1 or remaining_tokens <= call_tokens:
                finish_only_reason = "budget"
            elif not body.can_think:
                finish_only_reason = "rest"
        allow_continuation = not finish_only_reason
        call_token_limit = min(call_tokens, remaining_tokens)
        previous_burden = runtime_state.burden
        previous_thought = inner_monologue
        current_cue = _peek_thought_cue(runtime_state) if call_index == 0 else ""
        if call_index == 0:
            previous_thought = initial_thought or current_cue
            # 검색에는 원래 생각을 쓰고, 모델에는 그 생각이 꿈에서 왔는지도 알려 준다.
            if current_cue and previous_thought == current_cue and runtime_state.recall_cue_from_dream:
                previous_thought = f"[Dream thought] {previous_thought}"
            if user_message and not previous_thought:
                previous_thought = runtime_state.previous_inner_monologue
        facts_context = notepad.get_all()
        previous_experience = last_experience
        if user_message and inherited_writes:
            previous_experience = {**last_experience, "writes_before_interruption": list(inherited_writes.values())}
        # 직전 판단에 이미 들어 있는 생각을 또 강조하지 않는다. 화면에도 실제로 보낸 단서만 남긴다.
        if previous_thought == previous_experience.get("thought"):
            previous_thought = ""
        elif previous_thought and excerpt(previous_thought, STEP_THOUGHT_CHARS) == previous_experience.get("thought"):
            previous_experience = dict(previous_experience)
            del previous_experience["thought"]
        if user_message:
            recent_context = _format_recent_context(
                recent_turns, omit=omit_recent,
                exclude_thoughts=(previous_thought, previous_experience.get("thought", "")),
            )
        call_started = time.monotonic()
        remaining_seconds = deadline - call_started
        if remaining_seconds <= 0:
            stop_reason = "time_limit"
            break
        body.update_social_need(call_started)
        body_before_reasoning = _body_snapshot(body)
        if report:
            report("reasoning", call_index + 1)
        result = cortex.process(
            emotion_token=emotion_token, visual_summary=screen_context, past_memories=past_memories,
            user_message=user_message, previous_thought=previous_thought,
            is_silence_event=is_silence_event, current_mood=emotion_net.mood,
            trauma_memory=trauma_memory, flashback_memory=flashback_memory, recent_context=recent_context,
            facts_context=facts_context,
            body_state_context=body.to_prompt_context(),
            previous_experience=previous_experience or None,
            same_turn=call_index > 0,
            tool_feedback=[asdict(item) for item in tool_results],
            allow_tools=allow_continuation, allow_continuation=allow_continuation, is_dream=is_dream,
            recall_feedback=recall_feedback, allow_recall=allow_continuation,
            max_tokens=call_token_limit, timeout=min(cortex.REQ_TIMEOUT, remaining_seconds),
            remaining_calls=max_calls - call_index if call_index else None,
        )
        # 같은 시간 초과라도 작업 전체와 이번 응답 중 실제로 적용한 한도를 구분합니다.
        if result.status == "timeout" and remaining_seconds <= cortex.REQ_TIMEOUT:
            result.status = "time_limit"
        call_finished = time.monotonic()
        body.update_social_need(call_finished)
        if report:
            call_seconds = call_finished - call_started
            # 꿈·회상의 시작 단서와 재시작 뒤 넘겨받은 결과는 이번 검색 목록 밖에 있다.
            if call_index == 0 and internal_activity:
                report("seed", {
                    "origin": origin, "source_ids": source_ids or [],
                    "excerpt": trauma_memory or flashback_memory, "cue": previous_thought,
                })
            if call_index == 0 and pending_tool:
                report("previous_tool", {
                    "name": pending_tool.get("name"), "status": pending_tool.get("status"),
                    "result": pending_tool.get("result"),
                })
            inference = {
                "index": call_index + 1, "status": result.status, "error": result.error or None,
                "model": cortex.model_name, "finish_only_reason": finish_only_reason,
                "social_need_in_prompt": bool(body.SOCIAL_NEED_IN_PROMPT),
                **({"prior_same_thoughts": same_thought_count,
                    "repetition_in_prompt": bool(cortex.REPETITION_IN_PROMPT)} if same_thought_count >= 2 else {}),
                "seconds": round(call_seconds, 2),
                "prompt_tokens": result.prompt_tokens, "generated_tokens": result.generated_tokens,
                "cached_tokens": result.cached_tokens, "prompt_ns": result.prompt_ns,
                "generation_ns": result.generation_ns,
                "done_reason": result.done_reason,
                "body_before": body_before_reasoning, "body_after": _body_snapshot(body),
                "remaining_tokens_before": remaining_tokens,
                "remaining_seconds_before": round(remaining_seconds, 2),
                # 도구 실행 뒤 수첩이 달라질 수 있다. 매번 원문을 복사하지 않고 실제 입력 종류를 남긴다.
                "context_sources": [
                    key for key, data in (("recent", len(recent_turns) > len(omit_recent)), ("facts", facts_context)) if data
                ],
                "memories": [
                    {**asdict(item), "text": text,
                     **({"original_text": item.text} if text != item.text else {})}
                    for item, text in zip(
                        memory_context, ReasoningEngine.memories_for_prompt(past_memories, recall_feedback), strict=True,
                    )
                ],
            }
            if result.status == "ok":
                # 각 호출에서 모델이 반환한 작업 메모만 화면에 보낸다. 별도 추론이나 기억 저장은 없다.
                if result.tool_requested:
                    target = "tool"
                elif result.continue_thinking or result.recall_query or result.recall_error:
                    target = "intermediate"
                else:
                    target = "user" if user_message else "internal"
                inference.update(
                    thought=result.inner_monologue, continue_thinking=result.continue_thinking,
                    burden=result.burden, prediction=result.expected_emotions,
                    prediction_issue=result.prediction_issue, prediction_target=target,
                )
            if call_index == 0 and user_message:
                if omit_recent:
                    inference["omitted_recent"] = list(omit_recent)
                if input_assessment:
                    inference["assessment"] = input_assessment
                if prior_expectation is not None and memory_has_observation:
                    inference.update(previous_prediction=prior_expectation, input_surprise=surprise)
                # 답을 받은 뒤에는 최근 대화와 수첩이 달라질 수 있다. 첫 요청에 넣은
                # 단서를 그 질문에만 붙인다. 실행 상태나 다음 모델 입력에는 다시 저장하지 않는다.
                inference["initial_context"] = {
                    "recent": recent_context, "facts": facts_context, "cue": previous_thought,
                    "experience": ReasoningEngine.experience_for_prompt(previous_experience),
                }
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

        step = {
            "goal": excerpt(
                user_message or initial_thought
                or (result.inner_monologue if internal_activity and result.status == "ok" else "")
                or ("Self-directed recall" if internal_activity else "Observation"),
                400,
            ),
            "kind": "thinking", "origin": origin,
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
            print(f"[System] Reasoning stopped: {result.error or result.status}")
            break

        inner_monologue = result.inner_monologue
        runtime_state.burden = result.burden
        # 정상 판단에 실제로 전달한 기억만 새 생각의 출처로 잇습니다. 조회 뒤 중단됐거나
        # 모델 응답이 실패한 경우 아직 읽지 못한 기록을 생각의 근거로 붙이지 않습니다.
        used_source_ids = list(dict.fromkeys(used_source_ids + [item.memory_id for item in memory_context]))
        thought_text = ""
        if result.display_only:
            tool_name, tool_args = "", {}
            recall_query = ""
            recall_error = ""
        else:
            try:
                tool_name, tool_args = _parse_requested_tool(result.raw_output)
            except ValueError as error:
                stop_reason = "invalid"
                print(f"[System] Tool request rejected: {error}")
                break
            recall_query = result.recall_query if not tool_name else ""
            recall_error = result.recall_error if not tool_name else ""
            thought_payload = parse_complete_json_object(result.raw_output)
            if thought_payload is not None and isinstance(thought_payload.get("thought"), str):
                # 실패하거나 표시용으로 복구한 응답은 아직 읽지 못한 생각을 소비하지 않습니다.
                if current_cue:
                    _take_thought_cue(runtime_state)
                thought_text = ReasoningEngine._sanitize_model_text(thought_payload["thought"])
                _remember_thought_cue(runtime_state, thought_text, from_dream=is_dream)
        # 한 꿈·회상 안에서 확인할 수 있는 사실만 다음 판단에 보낸다.
        # 같은 주제의 검산이나 말만 바꾼 반복까지 코드가 판정하지 않는다.
        if internal_activity:
            private = thought_text if result.continue_thinking and not (tool_name or recall_query or recall_error) else ""
            same_thought_count = same_thought_count + 1 if private and private == last_private_thought else int(bool(private))
            last_private_thought = private
            if same_thought_count >= 2 and cortex.REPETITION_IN_PROMPT:
                step["consecutive_identical_thoughts"] = same_thought_count
        if not user_message and last_experience.get("tool_result"):
            # 이 정상 호출이 실제 결과를 읽었습니다. 이후 자율 생각이 그 반환값을 지우지 않습니다.
            runtime_state.last_experience["model_read"] = True
        last_experience = step

        thought_assessment = {}
        if thought_text and (internal_activity or not tool_name):
            # 답변·침묵으로 끝나는 새 해석도 한 번 반영합니다. 원래 사건을 다시 섞거나
            # 외부 경험으로 학습하지 않으며, 복구용 표시 문구는 새 생각으로 쓰지 않습니다.
            try:
                emotion_token, current_arousal, surprise = emotion_net.evaluate(
                    visual_summary="", user_message="", internal_thought=thought_text,
                    is_silence=False, expected_emotions=_current_emotion_distribution(emotion_net), allow_learning=False,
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
                "skipped": "tool_pending" if tool_name and not internal_activity else "no_thought" if not thought_text else None,
            })
            # 추가 사고도 현재 수치를 바로 보여 준다. 화면 갱신 때문에 저장·평가를 다시 하지 않는다.
            live_state = _runtime_payload(eye, emotion_net, runtime_state)
            live_state.update(emotion_token=emotion_token, surprise=surprise)
            report("state", live_state)

        if recall_query or recall_error:
            # 조회는 내부 사고입니다. 계산기/쓰기 권한이나 ToolResult의 외부 관찰 학습을
            # 거치지 않지만, 결과를 읽을 다음 호출과 현재 몸의 여력은 있어야 합니다.
            block_reason = ""
            if should_interrupt and should_interrupt():
                stop_reason, block_reason = "interrupted", "Task interrupted."
            elif finish_only_reason:
                stop_reason, block_reason = finish_only_reason, "Only a final response or silence was allowed."
            elif time.monotonic() >= deadline:
                stop_reason, block_reason = "time_limit", "Task time limit reached."
            elif call_index == max_calls - 1 or remaining_tokens < call_tokens:
                stop_reason, block_reason = "budget", "No follow-up decision is available in this turn."
            elif not body.can_think:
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
                if not save_progress():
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
            retrieved_memory_context = "\n".join(past_memories)
            recall_finished = time.monotonic()
            body.update_social_need(recall_finished)
            recall_feedback = _memory_lookup_feedback(
                recall_query, retrieval, recall_finished - recall_started, cached=cached,
            )
            # 같은 조회 결과가 여러 추론에 남는다. 언제 찾았고 이번 작업에서 처음 본
            # 사건이 몇 건인지 구별한다. 같은 사건의 새 해석도 있으므로 가치 판단은 하지 않는다.
            recall_feedback.update(
                requested_at_call=call_index + 1,
                new_source_count=len(set(recall_feedback["source_ids"]).difference(used_source_ids)),
            )
            step.update(
                kind="recall", recall_result=recall_feedback,
                body_after_recall=_body_snapshot(body),
            )
            if report:
                report("recall", {
                    **recall_feedback, "storage": [item.storage for item in recalled],
                    **({"current_interpretation": retrieval.current_interpretation} if retrieval.current_interpretation else {}),
                })
            if not save_progress():
                stop_reason = "state_error"
                break
            continue

        if not tool_name:
            if result.response_text or not result.continue_thinking:
                response_text = result.response_text
                step["kind"] = "reply" if response_text else "rest"
                expected_emotions = result.expected_emotions
                stop_reason = "answered" if response_text else "quiet"
                if not response_text and not thought_text:
                    _remember_thought_cue(runtime_state, "")
                completed = True
                break
            if not allow_continuation:
                stop_reason = finish_only_reason
                break
            continue

        previous_observation = runtime_state.last_experience
        body_before_action = _body_snapshot(body)
        step.update(
            kind="tool", expected_emotions=result.expected_emotions,
            body_before_action=body_before_action, model_read=False,
        )
        stop_after_result = False
        emotion_check_blocked = False
        # 정서적 예외 도구도 몸 상태와 허용 목록 검사는 통과해야 합니다.
        body_block = body.tool_block_reason(tool_name, is_dream=is_dream)
        if should_interrupt and should_interrupt():
            tool_result = ToolResult(tool_name, tool_args, "blocked", "Not executed: task interrupted.")
            stop_reason, stop_after_result = "interrupted", True
        elif time.monotonic() >= deadline:
            tool_result = ToolResult(tool_name, tool_args, "blocked", "Not executed: task time limit reached.")
            stop_reason, stop_after_result = "time_limit", True
        elif finish_only_reason:
            reason = "Only a final response or silence was allowed."
            if finish_only_reason == "rest" and body_block:
                reason = body_block
            tool_result = ToolResult(tool_name, tool_args, "blocked", f"Not executed: {reason}")
            stop_reason, stop_after_result = finish_only_reason, True
        elif body_block:
            tool_result = ToolResult(tool_name, tool_args, "blocked", body_block)
            finish_only_reason = "after_tool"
        else:
            try:
                tool_args = _coerce_tool_args(tool_args)
                is_write = tool_name in WRITE_TOOLS
                request_key = _write_request_key(tool_name, tool_args, notepad) if is_write else ""
            except ValueError as error:
                tool_result = ToolResult(tool_name, tool_args, "blocked", f"Not executed: {error}")
            else:
                # 같은 쓰기는 재실행하지 않되, 계산과 읽기는 새 판단에 따라 다시 할 수 있습니다.
                if request_key in writes:
                    tool_result = ToolResult(
                        tool_name, tool_args, "blocked",
                        f"Same write skipped. Earlier result: {writes[request_key]}. Check it before retrying.",
                    )
                    finish_only_reason = "after_tool"
                else:
                    # 실행 여부를 정서로 판단하거나 일기에 당시 정서를 적을 때만 미리 평가합니다.
                    # 내부 활동은 이미 반영한 해석을 씁니다.
                    post_emotion_token, post_surprise = emotion_token, surprise
                    if not internal_activity and (tool_name not in SAFE_TOOLS or tool_name == "write_diary_file"):
                        try:
                            post_emotion_token, _, post_surprise = emotion_net.peek_evaluate(
                                visual_summary=visual_summary, user_message=user_message,
                                internal_thought=inner_monologue, is_silence=is_silence_event,
                                # 실행 전에는 지금 떠올린 생각과 직전 정서를 비교한다.
                                # 도구 결과에 대한 예측은 실제 결과가 온 뒤에만 쓴다.
                                expected_emotions=_current_emotion_distribution(emotion_net), trauma_memory=trauma_memory,
                                flashback_memory=flashback_memory, retrieved_memory_context=retrieved_memory_context,
                            )
                        except Exception as error:
                            report_emotion_error("도구 실행 전", error)
                            emotion_check_blocked = tool_name not in SAFE_TOOLS
                            post_emotion_token = "unavailable"
                    if emotion_check_blocked:
                        tool_result = ToolResult(tool_name, tool_args, "blocked", "Not executed: emotion check failed.")
                        finish_only_reason = "after_tool"
                    elif "FEAR" in post_emotion_token and post_surprise > 0.55 and tool_name not in SAFE_TOOLS:
                        tool_result = ToolResult(tool_name, tool_args, "blocked", "Not executed: Conscience Intercept Loop.")
                        finish_only_reason = "after_tool"
                    else:
                        tool_result, stop = execute_tool(tool_name, tool_args, post_emotion_token, request_key)
                        if stop:
                            stop_reason, stop_after_result = stop, True
                        if tool_result.status == "unknown":
                            finish_only_reason = "after_tool"

        body.update_social_need(time.monotonic())
        step.update(tool_result=asdict(tool_result), body_after_action=_body_snapshot(body))
        control_stop = tool_result.status == "blocked" and stop_after_result
        # 자율 사고의 미실행 사유는 활동에 남긴다. 읽을 결과가 없는데 다음 생각까지 막지 않는다.
        # 쓰기 직전에 임시로 기록한 미확인 상태도 이때 원래 관찰로 되돌린다.
        runtime_state.last_experience = previous_observation if control_stop and not user_message else step
        tool_results.append(tool_result)
        if report:
            report("tool", {**asdict(tool_result), "draft": result.response_text})
        record_memory = _record_memory(step["tool_result"])
        writing_changed = (tool_name in NOTE_WRITES or tool_name == "write_diary_file") and tool_result.status == "success"
        if record_memory is not None or writing_changed:
            if writing_changed:
                # 원래 도구 결과는 보존하고 다음 판단에서 바뀐 메모만 뺍니다.
                changed_id = tool_args.get("id") if tool_name in NOTE_WRITES else None
                retained = []
                for item in memory_context:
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
            retrieved_memory_context = "\n".join(past_memories)
        expected_emotions = None  # 이 예측은 방금 반환된 결과에 소비됐습니다.
        # 긴 인자보다 실제 결과를 먼저 평가합니다. 실행·기록의 원래 ToolResult는 그대로입니다.
        observed_result = {"name": tool_result.name, "status": tool_result.status,
                           "result": tool_result.result, "args": tool_result.args}
        record_tool = tool_name in SELF_RECORD_TOOLS
        # 자기 서술이나 실행되지 않은 꿈속 제안이 도구에서 확인한 사실처럼 남지 않게 한다.
        if record_tool or (is_dream and tool_result.status == "blocked"):
            observed_result.pop("args")
        observation_background = "" if record_tool or is_dream else f"Goal (background): {step['goal']}\n"
        observation = (
            "Actual tool observation: " + json.dumps(observed_result, ensure_ascii=False)
            + "\n" + observation_background
            + f"Fatigue during this action: {body_before_action['fatigue']:.3f} -> {body.fatigue:.3f}. "
            f"Reported burden before acting: {result.burden}."
        )
        # 이전에 쓴 기록을 읽는 일은 새 외부 사건이 아닙니다. 읽은 내용에 대한
        # 새로운 해석은 다음 추론의 thought에서 평가하고, 같은 기록을 다시 학습하지 않습니다.
        # 정서 평가 자체가 실패해 실행을 막은 경우에도 그 실패를 외부 경험으로 학습하지 않는다.
        # 중단 또는 마지막 판단 제한에 걸려 실행하지 않은 제안을 새 외부 사건으로 학습하지 않습니다.
        # 실제 도구 오류와 실행 과정에서 받은 제약 피드백은 계속 평가합니다.
        if record_memory is None and not emotion_check_blocked and not control_stop and stop_reason != "state_error":
            try:
                tool_assessment = {}
                emotion_token, current_arousal, surprise = emotion_net.evaluate(
                    visual_summary="", user_message="", internal_thought="", is_silence=False,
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
        if not save_progress():
            stop_reason = "state_error"
            break
        if stop_after_result:
            break

    body.update_social_need(time.monotonic())
    exchange = {}
    if completed:
        if user_message and response_text and not is_dream and not body.asleep:
            # 한 문답 안의 도구·추가 추론이나 혼자 한 말로는 교류가 늘지 않습니다.
            exchange["social_need_before"] = body.social_need
            body.on_conversation()
            exchange["social_need_after"] = body.social_need
        # 다른 작업에서 같은 내용을 다시 쓰는 것은 허용한다. 쉬는 동안의 생각으로
        # 중단된 사용자 작업의 기록이 사라지지는 않게 한다.
        runtime_state.pending_writes = {} if user_message else inherited_writes

    # 중단 안내를 발화로 저장하면 다음 대화에서 모델이 스스로 실패를 파악했다고 오인한다.
    if not completed and (user_message or tool_results):
        notice = _stopped_task_notice(user_message, stop_reason, tool_results)
    if report:
        report("finish", {
            "origin": origin, "reason": stop_reason, "calls": reasoning_calls,
            **exchange,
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
        if not completed and not is_dream and (user_message or tool_results or stop_reason in {"error", "timeout"}):
            report("stopped", {
                "reason": stop_reason,
                "tools": [{"name": item.name, "status": item.status} for item in tool_results],
            })
        elif response_text and not is_dream:
            report("baby", response_text)
        elif user_message and completed:
            report("quiet", "이번에는 답하지 않았어요.")

    memory_token, memory_arousal, memory_surprise, memory_valence, memory_expectation = memory_emotion
    # 혼자 실제 도구를 사용해 얻은 관찰도 경험입니다. 순수 회상·꿈은 계속 별도 경로를 따릅니다.
    if not is_dream and memory_has_observation and (not internal_activity or tool_results) and _should_store_memory(
        memory_arousal, memory_surprise, user_message, trauma_memory, flashback_memory, response_text,
        has_observation=bool(tool_results or has_external_observation),
    ):
        try:
            _store_interaction_memory(
                hippocampus=hippocampus, emotion_token=memory_token,
                current_arousal=memory_arousal, valence=memory_valence, surprise=memory_surprise,
                memory_kind=_classify_memory_kind(memory_valence, memory_arousal, memory_surprise),
                visual_summary=visual_summary, user_message=user_message,
                trauma_memory=trauma_memory, flashback_memory=flashback_memory,
                response_text=response_text, tool_result_text=_tool_results_for_memory(tool_results, salient_tool_index),
                inner_monologue=inner_monologue, before_prediction=memory_expectation,
                memory_target=memory_target,
                next_prediction=expected_emotions if user_message and completed else None,
                self_directed=internal_activity, self_directed_cue=initial_thought,
                experience_text=(
                    (f"Emotion refers to {memory_target}. " if tool_results else "")
                    + f"Reported burden: {runtime_state.burden}; "
                    f"Fatigue before this event / before memory storage: "
                    f"{episode_body_before['fatigue']:.3f} -> {body.fatigue:.3f}; "
                    f"Reasoning calls: {reasoning_calls}."
                    + (f" System stop: {stop_reason}." if notice else "")
                ),
            )
        except Exception as error:
            message = f"사건 기억을 저장하지 못했습니다. {error}"
            print(f"[System / ERROR] {message}")
            if report:
                report("error", message)
    recent_saved = save_recent() if user_message else None
    state_saved = save_progress()
    trace_end(stop_reason, state_saved=state_saved, recent_saved=recent_saved)
    return runtime_state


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
        print(f"[System / ERROR] Dream retention skipped: {error}")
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

def _handle_command(
    user_message: str,
    eye: VisualObserver,
    emotion_net: EmotionEngine,
    hippocampus: MemoryManager,
    notepad: FactNotepad,
    runtime_state: RuntimeState,
    *, refresh_model: Callable[[], None], report: Callable[[str, object], None],
) -> bool:
    def show(message: str) -> None:
        report("notice", message)

    normalized_message = _normalize_command(user_message)
    if normalized_message in {"/help", "/도움말"}:
        show("명령어 · /상태, /모델 확인, /기억, /사실, /사실 저장 항목 = 내용, /자자, /일어나, /화면 끄기, /화면 켜기")
        return True
    if normalized_message in {"/status", "/상태"}:
        body = runtime_state.body_state
        if runtime_state.last_notice:
            last = f"처리 안내 · {runtime_state.last_notice}"
        else:
            last = f"마지막 응답 · {runtime_state.last_response or '없음'}"
        show(
            f"{'잠든 중' if body.asleep else '깨어 있음'} · 화면 관찰 {'켬' if eye.enabled else '끔'}\n"
            f"추론 모델 · {runtime_state.model_info}\n"
            f"피로 {body.fatigue:.2f} · 각성 {body.arousal:.2f} · 생각할 여력 {body.thought_readiness:.2f}\n"
            f"수면 압력 {body.sleep_pressure:+.2f} · 정서 각성 {emotion_net.arousal:.2f} · "
            f"유쾌도 {emotion_net.valence:.2f} · 기분 {emotion_net.mood:.2f} · 교류 필요도 {body.social_need:.3f}\n"
            f"{last}",
        )
        return True
    if normalized_message in {"/memory", "/기억"}:
        memories = hippocampus.get_recent_memories(limit=5)
        lines = "\n".join(f"- {m}" for m in (memories or []))
        show("최근 기억\n" + (lines or "저장된 기억이 없어요."))
        return True
    if normalized_message in {"/facts", "/사실"}:
        facts = notepad.get_all()
        show("사실 수첩\n" + (facts or "저장된 사실이 없어요."))
        return True
    parts = user_message.strip().split(maxsplit=2)
    if tuple(word.lower() for word in parts[:2]) in {("/사실", "저장"), ("/facts", "set")}:
        if len(parts) != 3 or len(user_message.strip().splitlines()) != 1:
            show("한 줄로 입력해 주세요. 예) /사실 저장 아기 이름 = 다람")
        else:
            _save_user_fact(parts[2], notepad, runtime_state.body_state, show)
        return True
    if normalized_message in SLEEP_COMMANDS:
        _set_sleep_state(runtime_state, asleep=True, source="manual")
        return True
    if normalized_message in WAKE_COMMANDS:
        _set_sleep_state(runtime_state, asleep=False, source="manual")
        return True
    if normalized_message == "/모델 확인":
        refresh_model()
        return True
    if normalized_message in SCREEN_COMMANDS:
        if SCREEN_COMMANDS[normalized_message]:
            eye.enable()
        else:
            eye.disable()
        runtime_state.eyes_enabled = eye.enabled
        refresh_model()
        return True
    return False


def _save_user_fact(
    entry: str, notepad: FactNotepad, body: BodyState, show: Callable[[str], None],
) -> None:
    if body.tool_block_reason("write_fact"):
        show("지금은 수첩에 쓸 수 없어요. 깨어 있고 여력이 있을 때 다시 시도해 주세요.")
        return

    key, _, value = entry.partition("=")
    try:
        key, value = write_fact(notepad, key, value)
    except (OSError, ValueError) as error:
        show(f"수첩에 저장하지 못했어요. {error}")
        return

    show(f"수첩에 직접 저장했어요. {key} = {value}")
    # 누가 적었는지만 남긴다. 값까지 대화에 복사하면 나중에 수첩을 고쳐도 옛 값이 단서로 남는다.
    try:
        _append_recent_context(
            dad_message="", baby_response="", inner_monologue="", notice=f"사용자가 수첩의 ‘{key}’ 항목을 직접 수정함",
        )
    except (OSError, ValueError) as error:
        show(f"수첩은 저장했지만 수정 기록을 남기지 못했어요. {error}")


def _normalize_command(user_message: str) -> str:
    return " ".join(str(user_message or "").lower().strip(" .。!！?？,，").split())


def _apply_autonomous_sleep_state(runtime_state: RuntimeState) -> bool:
    # 기상 판정을 먼저 끝낸다. 이미 깨어났다면 이번 사건은 꿈이 아닌 각성 중 사고다.
    if runtime_state.body_state.should_auto_wake():
        return _set_sleep_state(runtime_state, asleep=False, source="auto")
    if runtime_state.body_state.should_auto_sleep():
        return _set_sleep_state(runtime_state, asleep=True, source="auto")
    return False


def _set_sleep_state(runtime_state: RuntimeState, *, asleep: bool, source: str) -> bool:
    body = runtime_state.body_state
    if body.asleep == asleep and (not asleep or body.sleep_source == source):
        return False
    body.update_social_need(time.monotonic())
    if asleep:
        body.mark_sleeping(source)
    else:
        body.mark_awake()
    # 화면 사용자의 선택은 보존한다. 잠든 동안 캡처만 쉬고, /wake가 /eyes off를 취소하지 않는다.
    return True


def _parse_requested_tool(raw_output: str) -> tuple[str, Any]:
    """
    이성 코어의 출력물에서 실제 요청된 도구 이름과 인자를 안전하게 바인딩합니다.
    실행 요청은 완결된 원문만 사용하며, 표시용 JSON 복구나 문자 정규화와 분리합니다.
    """
    tool_name = ""
    tool_args: Any = ""

    data = parse_complete_json_object(raw_output)
    if data is not None:
        tool_value = data.get("tool")
        # 명시적인 null을 response 안의 예시 태그가 실행 요청으로 뒤집지 못하게 합니다.
        if tool_value is None or tool_value == "":
            return "", {}
        if isinstance(tool_value, dict):
            tool_name = tool_value.get("name", "")
            tool_args = tool_value.get("args", {})
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError("Tool name must be a non-empty string.")
        elif isinstance(tool_value, str):
            if "|" in tool_value:
                tool_name, tool_args = tool_value.split("|", 1)
                tool_name = tool_name.strip()
                tool_args = tool_args.strip()
            else:
                tool_name = tool_value.strip()
        else:
            raise ValueError("Tool must be an object, a legacy string, or null.")
    else:
        clean_output = raw_output.strip()
        if clean_output.startswith(("{", "[", "```")):
            raise ValueError("Incomplete or invalid JSON cannot authorize a tool.")
        clean_output = re.sub(r"^assistant\s*:?\s*", "", clean_output, flags=re.IGNORECASE)
        # 이전 태그 형식은 유지하되, 다른 필드 안에 인용된 TOOL 태그는 실행하지 않습니다.
        outside_fields = re.sub(
            r"<(THOUGHT|RESPONSE|EXPECT)>.*?</\1>", "", clean_output, flags=re.IGNORECASE | re.S,
        ).strip()
        # 예전 THOUGHT:/RESPONSE:/EXPECT: 라벨 출력에서도 별도 줄의 TOOL 요청을 읽습니다.
        outside_fields = re.sub(
            r"^\s*(?:THOUGHT|RESPONSE|EXPECT)\s*:.*?"
            r"(?=^\s*(?:THOUGHT|RESPONSE|EXPECT)\s*:|^\s*<TOOL>|\Z)",
            "", outside_fields, flags=re.IGNORECASE | re.S | re.M,
        ).strip()
        if not re.search(r"</?TOOL\b", outside_fields, re.IGNORECASE):
            return "", {}
        if len(re.findall(r"<TOOL>", outside_fields, re.IGNORECASE)) != 1:
            raise ValueError("Expected one complete legacy tool request.")
        tool_match = re.fullmatch(
            r"<TOOL>\s*([^<>|]+?)\s*\|\s*(.*?)\s*</TOOL>", outside_fields, re.IGNORECASE | re.S,
        )
        if not tool_match:
            raise ValueError("Expected one complete legacy tool request.")
        tool_name, tool_args = tool_match.group(1).strip(), tool_match.group(2).strip()

    normalized_name = _normalize_tool_name(tool_name)
    if normalized_name in {"null", "none"}:
        return "", {}
    return normalized_name, tool_args


def _normalize_tool_name(tool_name: str) -> str:
    normalized_name = tool_name.strip().lower()
    return TOOL_NAME_ALIASES.get(normalized_name, normalized_name)


def _coerce_tool_args(tool_args: Any) -> Any:
    if not isinstance(tool_args, (dict, str)):
        raise ValueError("Tool args must be an object or a legacy string.")
    if isinstance(tool_args, str):
        parsed_args = parse_complete_json_object(tool_args)
        if parsed_args is not None:
            return parsed_args
        if tool_args.strip().startswith(("{", "[", "```")):
            raise ValueError("Tool args contain incomplete or invalid JSON.")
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


def _store_interaction_memory(
    hippocampus: MemoryManager,
    emotion_token: str,
    current_arousal: float,
    valence: float,
    surprise: float,
    memory_kind: str,
    visual_summary: str,
    user_message: str,
    trauma_memory: str,
    flashback_memory: str,
    response_text: str,
    tool_result_text: str,
    inner_monologue: str,
    before_prediction: dict[str, float] | None,
    memory_target: str,
    next_prediction: dict[str, float] | None,
    experience_text: str = "",
    self_directed: bool = False,
    self_directed_cue: str = "",
) -> None:
    event_tag = "[TRAUMA]" if memory_kind == "threat" else "[EPISODE]"
    context_text = user_message if user_message else (trauma_memory or flashback_memory or "Silence")
    if self_directed:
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
    # 짧은 항목을 먼저 배정하면 남는 자리를 긴 대화가 쓸 수 있다.
    suffix = (f" | Experience: {experience_text}" if experience_text else "") + tool_result_text
    template = (
        f"{event_tag} Screen observation: {{}} | Context: {{}} | "
        f"Expect: {expected_text} | Thought: {{}} | Spoke: {{}}"
    )
    # DB가 호환 문자(예: … → ...)를 펼친 뒤 한도를 다시 적용한다. 길이도 같은 기준으로 잰다.
    fields = [
        remove_forbidden_han(text)
        for text in (visual_summary, context_text, inner_monologue, response_text or "(none)")
    ]
    remaining = MemoryManager.MAX_MEMORY_CONTENT_CHARS - len(template.format("", "", "", "") + suffix)
    for count, index in enumerate(sorted(range(len(fields)), key=lambda i: len(fields[i]))):
        fields[index] = excerpt(fields[index], remaining // (len(fields) - count))
        remaining -= len(fields[index])
    memory_content = template.format(*fields) + suffix
    hippocampus.store_memory(
        memory_content,
        emotion_token,
        current_arousal,
        valence_score=valence,
        surprise_score=surprise,
        memory_kind=memory_kind,
    )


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
        "last_user_message": remove_forbidden_han(state.last_user_message),
        "last_response": remove_forbidden_han(state.last_response),
        "last_notice": remove_forbidden_han(state.last_notice),
        "last_inner_monologue": remove_forbidden_han(state.previous_inner_monologue),
        "last_visual_summary": remove_forbidden_han(state.last_visual_summary),
        "last_activity": state.last_activity,
        "last_inner_event": state.last_inner_event,
        "burden": state.burden,
        "last_experience": state.last_experience,
        "pending_writes": state.pending_writes,
        "settings": state.settings,
        "setting_log": state.setting_log,
    }


def _write_runtime_state(eye: VisualObserver, emotion_net: EmotionEngine, state: RuntimeState) -> dict[str, Any]:
    payload = _runtime_payload(eye, emotion_net, state)
    temp_path = RUNTIME_STATE_PATH.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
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
    baby_response: str,
    inner_monologue: str,
    notice: str = "",
) -> None:
    turns = _load_recent_context()
    turns.append(
        {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dad": excerpt(remove_forbidden_han(dad_message), RECENT_CONTEXT_FIELD_CHARS),
            "baby": excerpt(remove_forbidden_han(baby_response), RECENT_CONTEXT_FIELD_CHARS),
            "notice": excerpt(remove_forbidden_han(notice), RECENT_CONTEXT_FIELD_CHARS),
            "thought": excerpt(remove_forbidden_han(inner_monologue), RECENT_CONTEXT_FIELD_CHARS),
        }
    )
    _save_recent_context(turns)


def _format_recent_context(
    turns: list[dict[str, str]], *, exclude_thoughts: tuple[str, ...] = (), omit: tuple[int, ...] = (),
) -> str:
    lines = []
    excluded = {excerpt(text, RECENT_CONTEXT_FIELD_CHARS).strip() for text in exclude_thoughts if isinstance(text, str)}
    window = turns[-RECENT_CONTEXT_MAX_TURNS:]
    for index, turn in enumerate(window):
        # 원래 위치에서 건너뛰어, 마지막 문답을 뺄 때 앞 문답의 속생각까지 달라지지 않게 한다.
        if index + 1 in omit:
            continue
        if turn.get("notice") and not turn.get("dad"):
            lines.append(f"- [{turn.get('time', '')}] System notice: {turn['notice']}")
            continue
        reply = f"System notice: {turn['notice']}" if turn.get("notice") else f"Baby: {turn.get('baby', '')}"
        thought = turn.get("thought", "").strip()
        # 별개의 과거 사건에서 같은 생각을 했다는 기록까지 지우지 않습니다.
        repeated = index == len(window) - 1 and thought in excluded
        note = f" | Thought: {thought}" if thought and not repeated and thought != turn.get("baby", "").strip() else ""
        lines.append(f"- [{turn.get('time', '')}] User: {turn.get('dad', '')} | {reply}{note}")
    return "\n".join(lines) or "No recent conversation."


def _should_store_memory(
    current_arousal: float,
    surprise: float,
    user_message: str,
    trauma_memory: str,
    flashback_memory: str,
    response_text: str,
    *,
    has_observation: bool = False,
) -> bool:
    if (not response_text or response_text.strip().upper() == "N/A") and not has_observation:
        return False
    has_meaningful_context = bool(user_message or trauma_memory or flashback_memory or has_observation)
    if not has_meaningful_context:
        return False
    return _memory_priority(current_arousal, surprise)[0]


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
        "social_need": round(body.social_need, 4),
        "asleep": body.asleep,
    }

def _write_request_key(tool_name: str, tool_args: Any, notepad: FactNotepad) -> str:
    """현재 작업에서 실제로 같은 쓰기가 되는 별칭·정규화까지 비교합니다."""
    canonical_args = tool_args
    if tool_name == "write_fact":
        key, value = _fact_args(tool_args)
        canonical_args = {
            "key": notepad.key_for_write(key),
            "value": FactNotepad._clean_fact_text(value),
        }
    elif tool_name == "write_diary_file":
        title, content = _diary_text(*_diary_args(tool_args))
        canonical_args = {"title": title, "content": content}
    elif tool_name in NOTE_WRITES:
        canonical_args = note_changes(tool_name, tool_args)
    canonical = json.dumps([tool_name, canonical_args], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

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
    *, body_state: BodyState | None = None,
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
            return ToolResult(tool_name, tool_args, "success", f"fact saved: {saved_key} = {saved_value}")
        except ValueError as error:
            return ToolResult(tool_name, tool_args, "blocked", f"Not saved: {error}")
        except OSError as error:
            return ToolResult(tool_name, tool_args, "error", f"Fact save failed; previous facts retained. {error}")

    return ToolResult(tool_name, tool_args, "blocked", f"Not executed: unknown tool {tool_name}.")

def _stopped_task_notice(user_message: str, reason: str, results: list[ToolResult]) -> str:
    """후속 추론이 끝나지 않아도 실행 전 약속 대신 확인된 결과를 남깁니다."""
    english = _prefers_english_text(user_message)
    reasons = {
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
        "invalid": ("Invalid model response.", "모델의 응답을 읽지 못했어요."),
        "truncated": ("Model response cut short.", "모델의 응답이 중간에 끊겼어요."),
    }
    messages = [reasons.get(reason, reasons["error"])[0 if english else 1]]
    status_labels = {"success": "성공", "error": "실패", "blocked": "미실행", "unknown": "저장 여부를 확인할 수 없음"}
    for item in results:
        status = item.status if english else status_labels[item.status]
        messages.append(f"[{status}] {item.name}: {item.result_summary()}")
    return "\n".join(messages)

def _tool_results_for_memory(results: list[ToolResult], salient_index: int | None = None) -> str:
    if not results:
        return ""
    # 긴 작업도 핵심 중간 결과와 최종 결과 두 개로 남겨 목표·발화가 기억 한도 밖으로 밀리지 않게 합니다.
    indices = sorted({salient_index if salient_index is not None else 0, len(results) - 1})
    parts = []
    for index in indices:
        item = results[index]
        # 메모 본문과 검색어 속 추측은 활동 기록에서만 확인한다.
        args = "" if item.name in NOTE_WRITES or item.name in {"write_diary_file", "search_notes"} else json.dumps(
            item.args, ensure_ascii=False, sort_keys=True,
        )
        request = remove_forbidden_han(item.name)[:80]
        if args:
            request += f"({excerpt(remove_forbidden_han(args), 120)})"
        result = excerpt(remove_forbidden_han(item.result_summary()), 400)
        parts.append(f" | [TOOL {item.status.upper()} #{index + 1}] {request}: {result}")
    return "".join(parts)

def _memory_priority(arousal: float, surprise: float) -> tuple[bool, float]:
    # 각성과 놀람의 저장 문턱은 다릅니다. 단순 최대값 비교로 저장 대상이 탈락하지 않게 합니다.
    eligible = arousal > MEMORY_STORE_AROUSAL_THRESHOLD or surprise > MEMORY_STORE_SURPRISE_THRESHOLD
    return eligible, max(arousal, surprise)
