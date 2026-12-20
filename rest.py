from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from body import BodyState
from experiment import DEFAULTS


@dataclass
class ActivityClock:
    """이번 실행에서 짧은 기억과 다음 활동의 시각을 잰다. 외부 작업의 제한 시간은 실제 시계를 쓴다."""

    extra_seconds: float = 0.0

    def now(self, real_time: float | None = None) -> float:
        return (time.monotonic() if real_time is None else real_time) + self.extra_seconds

    def rest(self, elapsed: float, speed: float) -> float:
        # 실제 시계에 이미 포함된 1배분을 빼고 누적한다. 작업 시간은 배속도 회복도 적용하지 않는다.
        self.extra_seconds += elapsed * (speed - 1.0)
        return elapsed * speed


@dataclass
class SleepRecord:
    """잠든 뒤 실제로 줄어든 피로와 그동안의 활동으로 다시 쌓인 피로를 구분한다."""

    fatigue: float
    arousal: float
    started: float
    resumed: bool = False
    idle: float = 0.0
    recovery: float = 0.0
    recovered: float = 0.0
    last_activity: tuple[str, float, float, float] | None = None

    def wait_seconds(self, interval: float, speed: float) -> float:
        # 20배속에서 0.01초씩 늦어지면 40번 뒤에는 판정 시점이 8초 밀린다.
        # 누적 휴식의 다음 경계까지만 기다린다. 긴 공백에 놓친 활동은 몰아서 실행하지 않는다.
        elapsed = self.recovery % interval if interval > 0 else 0.0
        return (interval - elapsed) / speed

    def snapshot(self, body: BodyState) -> dict:
        record = {
            "resumed": self.resumed, "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "idle_seconds": round(self.idle, 3), "recovery_seconds": round(self.recovery, 3),
            "start_fatigue": round(self.fatigue, 4), "start_arousal": round(self.arousal, 4),
            "fatigue_recovered": round(self.recovered, 4),
            "fatigue_added": round(max(0.0, body.fatigue - self.fatigue + self.recovered), 4),
        }
        if self.last_activity:
            origin, before, after, at = self.last_activity
            record["last_activity"] = {
                "origin": origin, "arousal_before": round(before, 4), "arousal_after": round(after, 4),
                "rest_since": round(self.recovery - at, 3),
            }
        return record


@dataclass
class RestScheduler:
    """쉬는 시간에 생각·기억 정리 중 하나가 생길 기회만 정한다. 내용은 정하지 않는다."""

    # 초 단위의 초기 실험값. 인간의 수면 주기를 그대로 옮긴 값은 아니다.
    SLEEP_SPEED = DEFAULTS["SLEEP_SPEED"]
    THOUGHT_INTERVAL = DEFAULTS["THOUGHT_INTERVAL"]
    DREAM_INTERVAL = DEFAULTS["DREAM_INTERVAL"]
    DIGEST_INTERVAL = DEFAULTS["DIGEST_INTERVAL"]
    COLD_REVIEW_INTERVAL = DEFAULTS["COLD_REVIEW_INTERVAL"]  # 낮은 빈도의 장기기억 재활성화 기회(0이면 중단).
    MEMORY_PRESSURE_SCALE = 7  # 압축 한 묶음만큼 쌓이면 최대 발생률의 절반
    MAX_RETRY_INTERVAL = 3600.0

    digest_retry_at: float = 0.0
    empty_digest_count: int = 0
    last_pending_count: int = 0
    cold_retry_at: float = 0.0

    def shorten_waits(self, changes: dict, now: float) -> None:
        """정리 간격을 줄이면 남은 대기도 새 간격 이내로 줄인다. 활동 추첨은 그대로 둔다."""
        if "DIGEST_INTERVAL" in changes and self.DIGEST_INTERVAL < changes["DIGEST_INTERVAL"][0]:
            self.digest_retry_at = min(self.digest_retry_at, now + self.DIGEST_INTERVAL)
        if "COLD_REVIEW_INTERVAL" in changes and self.COLD_REVIEW_INTERVAL < changes["COLD_REVIEW_INTERVAL"][0]:
            self.cold_retry_at = min(self.cold_retry_at, now + self.COLD_REVIEW_INTERVAL)

    def choose_activity(
        self,
        body: BodyState,
        pending_memories: int,
        rest_seconds: float,
        now: float,
        *,
        pending_cold: int = 0,
        thought_seconds: float = 0,
    ) -> str:
        # 기억 개수 조회에는 임베딩/모델 호출이 없다. 실제 읽기는 당첨된 뒤에 한다.
        pending = max(0, pending_memories)
        # 새 사건이 생겼다면 긴 실패 대기를 그대로 유지하지 않습니다. 즉시 반복 스캔도 피합니다.
        if pending > self.last_pending_count:
            self.digest_retry_at = min(self.digest_retry_at, now + self.DIGEST_INTERVAL)
        self.last_pending_count = pending
        memory_pressure = pending / (pending + self.MEMORY_PRESSURE_SCALE)
        memory_rate = memory_pressure / self.DIGEST_INTERVAL if now >= self.digest_retry_at else 0.0
        interval = self.DREAM_INTERVAL if body.asleep else (thought_seconds or self.THOUGHT_INTERVAL)
        thought_rate = body.thought_readiness / interval
        cold_rate = (
            1.0 / self.COLD_REVIEW_INTERVAL
            if pending_cold > 0 and self.COLD_REVIEW_INTERVAL > 0 and now >= self.cold_retry_at else 0.0
        )
        total_rate = thought_rate + memory_rate + cold_rate
        elapsed = max(0.0, BodyState.coerce_float(rest_seconds))
        if total_rate <= 0.0 or elapsed <= 0.0:
            return "rest"

        # 발생률(초당 횟수)을 이번 휴식 구간의 확률로 바꾼다. 대부분은 아무 일 없이 쉰다.
        # 한 루프에서 한 사건만 처리하므로 긴 공백의 일을 몰아서 재생하지 않는다.
        event_probability = -math.expm1(-total_rate * elapsed)
        if random.random() >= event_probability:
            return "rest"
        draw = random.random() * total_rate
        if draw < thought_rate:
            return "thought"
        return "digest" if draw < thought_rate + memory_rate else "cold_review"

    def record_cold_review(self, changed_count: int, finished_at: float) -> None:
        if changed_count <= 0:
            self.cold_retry_at = finished_at + self.COLD_REVIEW_INTERVAL

    def record_digest(self, changed_count: int, finished_at: float) -> None:
        if changed_count > 0:
            self.empty_digest_count = 0
            self.digest_retry_at = finished_at
            return
        # HOT 개수는 정리 가능량의 대용치다. 아직 모두 생생하거나 압축이 실패하면
        # 같은 자료를 반복해서 읽지 않도록 5→10→20→40→60분으로 쉬었다 다시 살핀다.
        self.empty_digest_count = min(5, self.empty_digest_count + 1)
        retry_interval = min(
            self.MAX_RETRY_INTERVAL,
            self.DIGEST_INTERVAL * 2 ** (self.empty_digest_count - 1),
        )
        self.digest_retry_at = finished_at + retry_interval
