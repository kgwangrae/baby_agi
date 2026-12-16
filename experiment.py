"""실험 화면과 각 기능에서 함께 쓰는 설정. 변경한 값은 작업 사이에 적용한다."""

from __future__ import annotations

from typing import Any, NamedTuple

from embedding_input import embedding_mode


class Field(NamedTuple):
    owner: str
    label: str
    default: int | float
    minimum: float
    maximum: float
    hint: str


GROUPS = {
    "수면": {
        "SLEEP_SPEED": Field(
            "rest", "수면 배속", 1.0, 1, 20,
            "잠든 동안 회복과 꿈·기억 정리의 기회가 빨라집니다. 직접 재웠다면 직접 깨워 주세요.",
        ),
        "SLEEP_RECOVERY_HALF_LIFE": Field(
            "body", "수면 중 피로 반감기(초)", 900.0, 30, 14400,
            "이만큼 쉬면 남은 피로가 절반이 됩니다.",
        ),
        "MIN_SLEEP_FATIGUE": Field(
            "body", "잠들기 시작하는 최소 피로", 0.35, 0.05, 0.9,
            "각성이 높으면 더 피곤해야 잠듭니다.",
        ),
    },
    "사고와 피로": {
        "THOUGHT_INTERVAL": Field(
            "rest", "자율 사고 기준 간격(초)", 240.0, 30, 3600,
            "짧을수록 생각이나 꿈이 시작될 확률이 커집니다. 사고 여력이 최대이고 기억 정리가 없을 때 기본값이면 15초에 약 6%입니다.",
        ),
        "REPETITION_IN_PROMPT": Field(
            "reasoning", "같은 생각을 연달아 한 횟수 전달", 1, 0, 1,
            "꿈이나 자발적 사고에서 같은 속생각이 두 번 이상 이어지면 다음 추론에 횟수를 알려 줍니다. 0이면 활동에만 기록합니다.",
        ),
        "REASONING_FATIGUE_COST": Field(
            "body", "추론 한 번의 피로 비용", 0.005, 0, 0.1,
            "꿈과 실패한 호출에도 듭니다.",
        ),
    },
    "교류 필요도": {
        "SOCIAL_NEED_HALF_LIFE": Field(
            "body", "교류 필요도가 0에서 0.5로 오르는 시간(초)", 7200.0, 1, 86400,
            "깨어 있는 동안 문답 없이 이만큼 더 지나면 0.5에서 0.75로 오릅니다. 혼자 작업한 시간도 포함합니다.",
        ),
        "SOCIAL_RELIEF_FRACTION": Field(
            "body", "문답 한 번에 교류 필요도가 줄어드는 비율", 0.5, 0, 1,
            "깨어 있을 때 사용자의 말에 답한 경우만 셉니다. 0.5이면 필요도가 0.8에서 0.4로 줄어듭니다.",
        ),
        "SOCIAL_NEED_IN_PROMPT": Field(
            "body", "추론에 교류 필요도 전달", 1, 0, 1,
            "1이면 현재 수치를 알려 줍니다. 0으로 가려도 필요도는 계속 변하고 기록됩니다.",
        ),
    },
    "한 작업의 추론 한도": {
        "MAX_REASONING_CALLS": Field(
            "reasoning", "최대 추론 횟수", 12, 1, 24,
            "대화 한 차례, 꿈이나 자발적 회상 한 번에 적용합니다. 마지막 추론은 마무리만 하므로 1회로 두면 도구 사용과 추가 회상을 할 수 없습니다.",
        ),
        "MAX_TURN_SECONDS": Field(
            "reasoning", "작업 시간(초)", 300.0, 5, 600,
            "첫 추론을 준비할 때부터 잽니다. 시간이 다 되면 추가 추론과 도구 실행을 멈춥니다.",
        ),
        "MAX_CALL_TOKENS": Field(
            "reasoning", "추론 한 번의 생성 상한(토큰)", 2_048, 128, 4_096,
            "속생각과 답변, 도구 요청을 합친 길이입니다. 잘린 요청은 실행하지 않습니다. 기억 정리에는 적용하지 않습니다.",
        ),
    },
    "모델 입력과 대기": {
        "NUM_CTX": Field(
            "reasoning", "문맥 상한(토큰)", 0, 0, 32768,
            "0은 Ollama 설정을 따릅니다. 직접 비교할 때는 2048~32768을 입력하세요. 입력과 생성이 함께 쓰는 공간이며, 크게 잡으면 메모리가 더 필요합니다.",
        ),
        "REQ_TIMEOUT": Field(
            "reasoning", "추론 응답 대기(초)", 35.0, 5, 300,
            "모델 적재와 입력 처리도 포함합니다. 작업에 남은 시간과 이 값 중 짧은 쪽을 적용합니다.",
        ),
        "COMPRESS_TIMEOUT": Field(
            "reasoning", "기억 정리 응답 대기(초)", 15.0, 5, 300,
            "정리와 재정리의 모델 응답을 기다립니다. 시간이나 생성 한도에 걸리면 원래 기억을 유지합니다.",
        ),
    },
    "사건 회상": {
        "INITIAL_EPISODE_COUNT": Field(
            "memory", "처음 떠올릴 사건 수", 2, 1, 4,
            "첫 판단에 보낼 최대 건수입니다. 더 필요하면 아기가 질문을 바꿔 다시 찾습니다.",
        ),
        "RETRIEVAL_MIN_SIMILARITY": Field(
            "memory", "기억 검색 최소 유사도", 0.0, 0, 1,
            "0이면 유사도로 제외하지 않습니다. 검색 거리와 누락을 기록하며 비교하세요.",
        ),
        "RETRIEVAL_AROUSAL_WEIGHT": Field(
            "memory", "검색할 때 각성에 주는 가중치", 0.18, 0, 1,
            "높이면 당시 각성이 높았던 기억이 검색에서 유리해집니다.",
        ),
        "FLASHBACK_MEMORY_READ_EFFORT": Field(
            "memory", "꿈·자발적 회상의 단서 탐색 비용", 0.15, 0, 2,
            "기억 후보를 읽을 때 일반 읽기 비용에 곱합니다. 대화 중 검색 비용은 그대로입니다.",
        ),
    },
    "기억 정리": {
        "DIGEST_INTERVAL": Field(
            "rest", "기억 정리 기준 간격(초)", 300.0, 30, 3600,
            "짧을수록 정리 기회가 잦습니다. 진척이 없을 때의 다음 대기 시간에도 쓰입니다.",
        ),
        "COLD_REVIEW_INTERVAL": Field(
            "rest", "장기기억 재정리 기준 간격(초)", 1800.0, 0, 86400,
            "원문은 남기고 회상용 표현을 가끔 다시 정리합니다. 0이면 새 재정리를 하지 않습니다.",
        ),
    },
    "정서 판단": {
        "SIMILAR_EMOTION_COUNT": Field(
            "emotion", "함께 참고할 정서 기억 수", 2, 1, 5,
            "가까운 순서로 이만큼까지 봅니다. 줄이면 가장 비슷한 기억에 더 크게 좌우됩니다.",
        ),
        "CURRENT_VIEW_WEIGHT": Field(
            "emotion", "이번 상황을 따로 읽는 비중", 0.5, 0, 1,
            "짧은 지적이 긴 회상에 묻히는지 봅니다. 말을 듣고 사건이 떠올랐을 때 정서 기억 검색에 쓰는 비중입니다. 답변 모델에는 사건을 그대로 보냅니다.",
        ),
        "MOMENTUM_WEIGHT": Field(
            "emotion", "직전 정서의 비중", 0.15, 0, 1,
            "클수록 새 자극에 유쾌도와 각성이 천천히 바뀝니다.",
        ),
        "MOOD_MOMENTUM_WEIGHT": Field(
            "emotion", "직전 기분의 비중", 0.55, 0, 1,
            "한 번 평가할 때 직전 기분을 얼마나 유지할지 정합니다.",
        ),
    },
    "정서 학습": {
        "LEARNING_THRESHOLD": Field(
            "emotion", "정서 기억을 갱신할 오차 기준", 0.3, 0, 1,
            "말이나 도구 결과에 대한 예측 오차가 이 값을 넘어야 기록합니다. 낮추면 작은 차이도 남습니다. 속생각만으로 정서 기억을 갱신하지 않습니다.",
        ),
        "SURPRISE_ENCODING_GAIN": Field(
            "emotion", "기록할 때 예측에 주는 비중", 0.35, 0, 1,
            "기대가 달랐을 때 같은 경험을 어떻게 기억할지 비교합니다. 0이면 기억에서 추정한 유쾌도를, 1이면 예측에서 환산한 값을 씁니다.",
        ),
    },
    "쉴 때의 정서": {
        "POSITIVE_VALENCE_HALF_LIFE": Field(
            "emotion", "유쾌도가 절반으로 줄어드는 시간(초)", 600.0, 1, 86400,
            "180으로 맞추면 불쾌할 때와 같은 속도로 줄어듭니다.",
        ),
        "POSITIVE_MOOD_HALF_LIFE": Field(
            "emotion", "좋은 기분이 절반으로 줄어드는 시간(초)", 1800.0, 1, 86400,
            "600으로 맞추면 기분이 나쁠 때와 같은 속도로 줄어듭니다.",
        ),
    },
}
DEFAULTS = {key: field.default for fields in GROUPS.values() for key, field in fields.items()}


def saved_conditions(values: dict) -> list[str]:
    if not isinstance(values, dict):
        return []
    return [
        f"수면 {values[key]}배속" if key == "SLEEP_SPEED" else f"{field.label} {values[key]}"
        for fields in GROUPS.values() for key, field in fields.items() if key in values
    ]


def controls(body, emotion, memory, rest, reasoning) -> tuple[dict, dict]:
    objects = dict(body=body, emotion=emotion, memory=memory, rest=rest, reasoning=reasoning)
    owners, specs = {}, {}
    for group, fields in GROUPS.items():
        for key, field in fields.items():
            owners[key] = objects[field.owner]
            specs[key] = dict(group=group, label=field.label, min=field.minimum, max=field.maximum,
                              hint=field.hint, integer=type(field.default) is int, default=field.default)
    # 0은 모델의 기본 문맥을 쓰는 값이며, 직접 지정하는 범위와 구분한다.
    specs["NUM_CTX"]["min_nonzero"] = 2048
    mode = embedding_mode(emotion=True)
    if mode != "blend":
        effect = {
            "without_retrieved": "떠오른 사건을 뺀 입력으로만 정서 기억을 찾습니다.",
            "compact": "떠오른 사건과 함께 읽은 발췌문으로 정서 기억을 찾습니다.",
            "raw": "발췌 전 원문으로 정서 기억을 찾습니다.",
        }[mode]
        specs["CURRENT_VIEW_WEIGHT"]["fixed_hint"] = f"AGI_EMOTION_VIEW={mode} · {effect}"
    return owners, specs


def checked(values: Any, specs: dict) -> dict[str, float]:
    if not isinstance(values, dict) or values.keys() - specs.keys():
        raise ValueError("알 수 없는 실험 항목이 있습니다. 현재 설정을 확인해 주세요.")
    for key, value in values.items():
        spec = specs[key]
        if type(value) not in (int, float) or not spec["min"] <= value <= spec["max"]:
            raise ValueError(f'{spec["label"]}에 {spec["min"]}~{spec["max"]} 사이의 수를 입력해 주세요.')
        if spec.get("integer") and type(value) is not int:
            raise ValueError(f'{spec["label"]}에는 정수를 입력해 주세요.')
        if value and value < spec.get("min_nonzero", spec["min"]):
            raise ValueError(spec["hint"])
    return dict(values)


def apply(owners: dict, specs: dict, overrides: dict) -> None:
    checked(overrides, specs)
    for key, obj in owners.items():
        setattr(obj, key, overrides.get(key, specs[key]["default"]))
