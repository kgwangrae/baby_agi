from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from experiment import DEFAULTS


@dataclass
class BodyState:
    """Shared physical state driven by work, emotional stimuli and actual rest."""

    # --- 기억 작업과 피로도 ---
    MEMORY_WORK_UNIT = 0.018  # 기억 입출력 1단위가 피로도에 남기는 기본 흔적
    MIN_MEMORY_AROUSAL_LOAD = 0.25  # 낮은 각성 상태에서도 꿈/기억 정리는 완전히 공짜가 아님
    MAX_WRITE_STIMULUS_LOAD = 3.00  # arousal/valence/surprise 합산 자극이 숫자 폭주로 번지지 않게 막는 물리 상한

    # 추론 비용과 반감기(초)는 가상 몸의 초기 실험값입니다(#5·#6·#39).
    # 느린 장비에서 같은 생각을 했다는 이유로 더 지치지 않도록 호출당 비용을 둡니다.
    REASONING_FATIGUE_COST = DEFAULTS["REASONING_FATIGUE_COST"]
    SLEEP_RECOVERY_HALF_LIFE = DEFAULTS["SLEEP_RECOVERY_HALF_LIFE"]
    AWAKE_RECOVERY_HALF_LIFE = 3600.0
    AROUSAL_RECOVERY_HALF_LIFE = 180.0
    SOCIAL_NEED_HALF_LIFE = DEFAULTS["SOCIAL_NEED_HALF_LIFE"]
    SOCIAL_RELIEF_FRACTION = DEFAULTS["SOCIAL_RELIEF_FRACTION"]
    SOCIAL_NEED_IN_PROMPT = DEFAULTS["SOCIAL_NEED_IN_PROMPT"]

    # 기억 종류별 저장 부담. 사실/위협/놀람은 더 오래 붙잡히므로 저장 흔적도 조금 더 무겁게 봅니다.
    KIND_WRITE_FATIGUE_BONUS = {
        "fact": 0.50,
        "threat": 0.20,
        "surprise": 0.10,
        "diary": 0.10,
        "reward": 0.08,
        "episode": 0.00,
        "consolidated": 0.00,
    }

    # --- 수면 압력 ---
    SLEEP_PRESSURE_SWITCH_POINT = 0.0  # fatigue가 각성 장벽을 넘으면 수면 압력이 양수로 전환됨
    SLEEP_PRESSURE_MOMENTUM = 0.70  # 수면 관성 : 잦은 수면/기상 전환을 줄임
    SLEEP_MOMENTUM_REFERENCE_SECONDS = 15.0  # 기존 한 루프의 관성을 실제 경과시간으로 환산
    MIN_SLEEP_FATIGUE = DEFAULTS["MIN_SLEEP_FATIGUE"]  # 이 정도 피로 전에는 각성이 낮아도 바로 잠들지 않게 하는 기본 수면 문턱
    HIGH_AROUSAL_SLEEP_DELAY = 0.60  # 과각성이 수면을 미루는 추가 장벽. fatigue=1.0을 완전히 이기지는 못함
    THOUGHT_TRANSITION_WIDTH = 0.25  # 기상 문턱 앞에서 사고 여력이 부드럽게 열리는 수면 압력 폭
    MIN_THOUGHT_READINESS = 0.10
    SLEEP_TOOL_READINESS = 0.50
    PROMPT_LEVEL_COUNT = 5

    arousal: float = 0.0
    fatigue: float = 0.0
    fatigue_delta: float = 0.0
    asleep: bool = False
    sleep_source: str = ""
    sleep_fatigue_floor: float = 0.0
    sleep_pressure_momentum: float = 0.0
    social_need: float = 0.0
    # 실행 중에만 유효한 시계입니다. 재시작 전 공백은 교류를 기다린 시간에 넣지 않습니다.
    _social_updated_at: float | None = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BodyState":
        if not isinstance(data, dict):
            return cls()

        fatigue = cls._clamp(cls.coerce_float(data.get("fatigue", 0.0)), 0.0, 1.0)
        body_state = cls(
            arousal=cls._clamp(cls.coerce_float(data.get("arousal", 0.0)), 0.0, 1.0),
            fatigue=fatigue,
            fatigue_delta=cls._clamp(cls.coerce_float(data.get("fatigue_delta", 0.0)), -1.0, 1.0),
            social_need=cls._clamp(data.get("social_need", 0.0), 0.0, 1.0),
            asleep=cls.coerce_bool(data.get("asleep", False)),
            sleep_source=str(data.get("sleep_source", "") or ""),
            sleep_fatigue_floor=cls._clamp(cls.coerce_float(data.get("sleep_fatigue_floor", fatigue)), 0.0, 1.0),
            sleep_pressure_momentum=cls._clamp(cls.coerce_float(data.get("sleep_pressure_momentum", 0.0)), -1.0, 1.0),
        )
        if "sleep_pressure_momentum" not in data:
            body_state.sleep_pressure_momentum = body_state.sleep_pressure
        return body_state

    def to_dict(self) -> dict[str, Any]:
        return {
            "arousal": round(self.arousal, 4),
            "fatigue": round(self.fatigue, 4),
            "fatigue_delta": round(self.fatigue_delta, 4),
            "social_need": self.social_need,
            "arousal_barrier": round(self.arousal_barrier, 4),
            "sleep_pressure": round(self.sleep_pressure, 4),
            "thought_readiness": round(self.thought_readiness, 4),
            "asleep": self.asleep,
            "sleep_source": self.sleep_source,
            "sleep_fatigue_floor": round(self.sleep_fatigue_floor, 4),
            "sleep_pressure_momentum": round(self.sleep_pressure_momentum, 4),
        }

    def to_memory_metadata(self) -> dict[str, Any]:
        return {
            "body_arousal": round(self.arousal, 4),
            "body_fatigue": round(self.fatigue, 4),
            "body_social_need": round(self.social_need, 4),
            "body_sleep_pressure": round(self.sleep_pressure, 4),
            "body_asleep": self.asleep,
        }

    def absorb_emotional_state(self, *, valence: float, surprise: float, arousal_hint: float = 0.0) -> None:
        # 감정 엔진의 ARO, 정서 강도(|VAL|), 놀람(RPE)을 독립 자극으로 합칩니다.
        # 하나만 강해도 몸은 각성되고, 여러 자극이 겹치면 1.0에 부드럽게 수렴합니다.
        self.arousal = self.estimate_arousal(
            arousal=arousal_hint,
            valence=valence,
            surprise=surprise,
        )

    @classmethod
    def estimate_arousal(cls, *, arousal: float = 0.0, valence: float = 0.0, surprise: float = 0.0) -> float:
        clean_arousal = cls._clamp(arousal, 0.0, 1.0)
        clean_valence = cls._clamp(abs(cls.coerce_float(valence, 0.0)), 0.0, 1.0)
        clean_surprise = cls._clamp(surprise, 0.0, 1.0)
        return cls._clamp(
            1.0 - ((1.0 - clean_arousal) * (1.0 - clean_valence) * (1.0 - clean_surprise)),
            0.0,
            1.0,
        )

    def on_memory_read(self, item_count: int, *, effort: float = 1.0) -> None:
        safe_count = max(0, int(self.coerce_float(item_count, 0.0)))
        if safe_count <= 0:
            return
        self._add_fatigue(self._work_cost(math.log1p(safe_count) * max(0.0, self.coerce_float(effort, 1.0))))

    def on_reasoning_call(self) -> None:
        """Charge each actual model attempt once, including dreams and failed calls."""
        self._add_fatigue(self.REASONING_FATIGUE_COST)

    def update_social_need(self, now: float) -> None:
        """깨어 있는 동안 쉬거나 일한 시간만큼 교류 필요도를 1에 가깝게 높입니다(#39·#42)."""
        previous = self._social_updated_at
        self._social_updated_at = now
        if previous is None or self.asleep or now <= previous:
            return
        # 남은 여유가 반감기마다 절반이 됩니다. 같은 시간을 여러 번 나눠도 결과가 같습니다.
        remaining = 2.0 ** (-(now - previous) / self.SOCIAL_NEED_HALF_LIFE)
        self.social_need = 1.0 - (1.0 - self.social_need) * remaining

    def on_conversation(self) -> None:
        """실제로 말을 주고받은 한 차례를 교류 한 번으로 봅니다. 답변 길이와 기분은 무관합니다."""
        self.social_need *= 1.0 - self.SOCIAL_RELIEF_FRACTION

    def recover(self, rest_seconds: float) -> None:
        """Recover over an idle interval supplied by the runtime, in seconds."""
        elapsed = max(0.0, self.coerce_float(rest_seconds))
        if elapsed <= 0.0:
            return

        # 반감기만큼 쉬면 남은 피로가 절반이 됩니다. 기억이 없어도 회복하며,
        # 기억을 만들고 지우는 작업 자체에는 별도 회복 보너스를 주지 않습니다.
        # 모델·도구 실행시간과 종료 중의 시간은 호출자가 휴식에서 제외합니다.
        half_life = self.SLEEP_RECOVERY_HALF_LIFE if self.asleep else self.AWAKE_RECOVERY_HALF_LIFE
        remaining_fatigue = self.fatigue * (2.0 ** (-elapsed / half_life))
        self._add_fatigue(remaining_fatigue - self.fatigue)
        self.arousal *= 2.0 ** (-elapsed / self.AROUSAL_RECOVERY_HALF_LIFE)

    def on_memory_write(
            self,
            *,
            memory_kind: str = "episode",
            arousal: float = 0.0,
            valence: float = 0.0,
            surprise: float = 0.0,
    ) -> None:
        clean_kind = str(memory_kind or "episode").lower()
        stimulus_load = (
            abs(self.coerce_float(valence, 0.0))
            + self.coerce_float(surprise, 0.0)
            + self.coerce_float(arousal, 0.0)
        )
        intensity = 1.0 + self._clamp(stimulus_load, 0.0, self.MAX_WRITE_STIMULUS_LOAD)
        intensity += self.KIND_WRITE_FATIGUE_BONUS.get(clean_kind, 0.0)
        self._add_fatigue(self._work_cost(intensity))

    def mark_sleeping(self, source: str) -> None:
        if not self.asleep:
            self.sleep_fatigue_floor = self.fatigue
        self.asleep = True
        self.sleep_source = str(source or "")
        self.sleep_pressure_momentum = self.sleep_pressure

    def mark_awake(self) -> None:
        self.asleep = False
        self.sleep_source = ""
        self.sleep_fatigue_floor = self.fatigue
        self.sleep_pressure_momentum = self.sleep_pressure

    @property
    def arousal_barrier(self) -> float:
        # 과각성은 선형보다 급하게 잠을 밀어냅니다. 단, 피로가 끝까지 쌓이면 결국 수면이 이깁니다.
        return self._clamp(
            self.MIN_SLEEP_FATIGUE + (self.HIGH_AROUSAL_SLEEP_DELAY * self.arousal * self.arousal),
            0.0,
            1.0,
        )

    @property
    def sleep_pressure(self) -> float:
        return self.fatigue - self.arousal_barrier

    @property
    def thought_readiness(self) -> float:
        """Available thought activity (0..1), distinct from permission to use tools."""
        available_energy = 1.0 - self.fatigue
        if not self.asleep:
            return available_energy

        # 기상 문턱까지 남은 압력을 0~1로 바꿉니다. 깊은 수면에서는 정확히 0,
        # 문턱 근처에서는 1입니다. Smoothstep은 양 끝의 기울기가 0인 S자 곡선입니다.
        wake_proximity = self._clamp(1.0 - self.sleep_pressure / self.THOUGHT_TRANSITION_WIDTH, 0.0, 1.0)
        sleep_activation = wake_proximity * wake_proximity * (3.0 - 2.0 * wake_proximity)
        # 각성만 높고 몸은 지친 경우에도 꿈/독백이 폭주하지 않도록 남은 여력을 곱합니다.
        return sleep_activation * available_energy

    @property
    def can_think(self) -> bool:
        # 모델 능력은 그대로 두고, 몸이 추가 사고를 이어갈 여력만 판단합니다.
        return self.thought_readiness >= self.MIN_THOUGHT_READINESS

    def tool_block_reason(self, tool_name: str, *, is_dream: bool = False) -> str:
        """Check current capacity and the proposal's origin before execution."""
        if self.asleep and self.sleep_source == "manual":
            return "Tools are paused during manual sleep. Use /wake first."
        if not self.can_think:
            return "Not enough energy to act; rest is needed."
        if self.asleep or is_dream:
            if tool_name != "calculate_math":
                return "Only the calculator can run during sleep or a dream."
            if self.thought_readiness < self.SLEEP_TOOL_READINESS:
                return "Sleep is still too deep to use the calculator."
        # 깨어 있을 때는 값싼 도구가 부담을 덜 수 있으므로 도구별 피로 문턱을 더하지 않습니다.
        return ""

    def update_sleep_pressure_momentum(self, elapsed_seconds: float) -> float:
        elapsed = max(0.0, self.coerce_float(elapsed_seconds))
        # 판정 함수를 여러 번 읽어도 시간이 더 흐르지는 않습니다.
        # 호출자는 실제 휴식 구간마다 한 번 갱신하고, 이후 수면/기상을 판정합니다.
        old_weight = self.SLEEP_PRESSURE_MOMENTUM ** (elapsed / self.SLEEP_MOMENTUM_REFERENCE_SECONDS)
        self.sleep_pressure_momentum = self._clamp(
            (self.sleep_pressure_momentum * old_weight)
            + (self.sleep_pressure * (1.0 - old_weight)),
            -1.0,
            1.0,
        )
        return self.sleep_pressure_momentum

    def should_auto_sleep(self) -> bool:
        if self.asleep:
            return False
        return self.sleep_pressure_momentum > self.SLEEP_PRESSURE_SWITCH_POINT

    def should_auto_wake(self) -> bool:
        if not self.asleep or self.sleep_source == "manual":
            return False
        return self.sleep_pressure_momentum < self.SLEEP_PRESSURE_SWITCH_POINT

    def to_prompt_context(self, *, include_social_need: bool = True) -> str:
        sleep_state = "awake"
        if self.asleep:
            sleep_state = (
                "sleeping (manual, tools paused until /wake)" if self.sleep_source == "manual"
                else "sleeping (automatic)"
            )
        social = ""
        if include_social_need and self.SOCIAL_NEED_IN_PROMPT:
            social = f"Social need (0–1): {self.social_need:.3f}; "
        return (
            f"Arousal: {self.arousal:.2f} ({self._level_text(self.arousal)}); "
            f"Fatigue: {self.fatigue:.2f} ({self._level_text(self.fatigue)}); "
            f"Sleep pressure: {self.sleep_pressure:+.2f}; "
            f"Thought readiness: {self.thought_readiness:.2f}; "
            f"{social}"
            f"State: {sleep_state}"
        )

    def _work_cost(self, intensity: float) -> float:
        arousal_load = self.MIN_MEMORY_AROUSAL_LOAD + (self.arousal * self.arousal)
        return self.MEMORY_WORK_UNIT * max(0.0, self.coerce_float(intensity, 0.0)) * arousal_load

    def _add_fatigue(self, amount: float) -> None:
        old_fatigue = self.fatigue
        self.fatigue = self._clamp(self.fatigue + self.coerce_float(amount, 0.0), 0.0, 1.0)
        self.fatigue_delta = self.fatigue - old_fatigue
        if self.asleep:
            self.sleep_fatigue_floor = min(self.sleep_fatigue_floor, self.fatigue)

    @classmethod
    def _level_text(cls, value: float) -> str:
        safe_value = cls._clamp(value, 0.0, 1.0)
        level = min(cls.PROMPT_LEVEL_COUNT, max(1, int(safe_value * cls.PROMPT_LEVEL_COUNT) + 1))
        label = ["very low", "low", "medium", "high", "very high"][level - 1]
        return f"level {level}/{cls.PROMPT_LEVEL_COUNT}, {label}"

    @classmethod
    def _clamp(cls, value: float, lower_bound: float, upper_bound: float) -> float:
        safe_value = cls.coerce_float(value, lower_bound)
        return max(min(safe_value, upper_bound), lower_bound)

    @staticmethod
    def coerce_float(value: Any, fallback: float = 0.0) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return fallback
        if not math.isfinite(numeric_value):
            return fallback
        return numeric_value

    @staticmethod
    def coerce_bool(value: Any, fallback: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "y", "on"}:
                return True
            if normalized in {"false", "0", "no", "n", "off", ""}:
                return False
        if value is None:
            return fallback
        return bool(value)
