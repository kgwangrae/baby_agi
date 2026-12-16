from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from config import apply_model_cache_policy
from experiment import DEFAULTS
from model_loading import load_embedding_model
from embedding_input import embedding_mode, emotion_view, stable_emotion_context
from tools import emotion_scores, parse_emotion_prediction, remove_forbidden_han

apply_model_cache_policy()

import chromadb
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmotionQuery:
    text: str
    mode: str
    current: str = ""
    current_weight: float = 0.0

    def encode(self, encoder: Any) -> list[float]:
        if not self.current:
            return encoder.encode(self.text).tolist()
        # 두 입력을 따로 읽어 긴 회상이 짧은 말을 가리는지 비교한다. DB 조회는 여전히 한 번이다.
        current, together = encoder.encode([self.current, self.text]).tolist()
        w = self.current_weight
        return [w * a + (1 - w) * b for a, b in zip(current, together, strict=True)]

    def description(self) -> str:
        if not self.current:
            return self.text
        return (
            f"검색한 기억을 뺀 입력 벡터 {100 * self.current_weight:.4g}%\n{self.current}\n\n"
            f"검색한 기억을 포함한 입력 벡터 {100 * (1 - self.current_weight):.4g}%\n{self.text}"
        )


class EmotionEngine:
    """Lightweight emotional state and plastic emotion memory."""

    # 휴식 반감기(초): 호출 횟수가 아니라 실제로 쉰 시간에 따라 진정됩니다.
    # 긍정 정서가 더 오래 남고, 기분이 순간 정서보다 천천히 변하는 기존 방향을
    # 유지한 초기 실험값입니다. 인간의 생리학적 측정값은 아닙니다.
    AROUSAL_RECOVERY_HALF_LIFE = 180.0
    POSITIVE_VALENCE_HALF_LIFE = DEFAULTS["POSITIVE_VALENCE_HALF_LIFE"]
    NEGATIVE_VALENCE_HALF_LIFE = 180.0
    POSITIVE_MOOD_HALF_LIFE = DEFAULTS["POSITIVE_MOOD_HALF_LIFE"]
    NEGATIVE_MOOD_HALF_LIFE = 600.0

    # 한 번 평가할 때 직전 상태를 유지하는 비중. 쉬는 동안의 변화는 위 반감기로 정한다.
    MOMENTUM_WEIGHT = DEFAULTS["MOMENTUM_WEIGHT"]
    MOOD_MOMENTUM_WEIGHT = DEFAULTS["MOOD_MOMENTUM_WEIGHT"]

    LEARNING_THRESHOLD = DEFAULTS["LEARNING_THRESHOLD"]
    EKMAN_THRESHOLD = 0.7
    SURPRISE_ENCODING_GAIN = DEFAULTS["SURPRISE_ENCODING_GAIN"]  # 놀람으로 인한 학습 각인력을 높입니다. (0.2 -> 0.35)
    # 두 입력 모두 이번 말을 포함한다. 회상을 빼고 읽은 쪽의 비중은 두 방식의 차이를 비교하기 위한 초기 실험값이다.
    CURRENT_VIEW_WEIGHT = DEFAULTS["CURRENT_VIEW_WEIGHT"]
    SIMILAR_EMOTION_COUNT = DEFAULTS["SIMILAR_EMOTION_COUNT"]
    CHROMA_RETRY_COUNT = 3
    CHROMA_RETRY_BASE_DELAY = 0.5

    def __init__(self, db_path: str = "./emotion_db", *, encoder: SentenceTransformer | None = None) -> None:
        self.arousal: float = 0.0
        self.valence: float = 0.0
        self.mood: float = 0.0
        self.trace: Callable[[str, object], None] | None = None

        self.encoder = encoder if encoder is not None else load_embedding_model()
        self.client = self._open_chroma_client(db_path)
        self.db = self._chroma_call(lambda: self.client.get_or_create_collection(name="emotion_space"))

        if self._chroma_call(self.db.count) == 0:
            self._inject_seeds()

    def load_state(self, arousal: float, valence: float, mood: float) -> None:
        self.arousal = self._clamp(arousal, 0.0, 1.0)
        self.valence = self._clamp(valence, -1.0, 1.0)
        self.mood = self._clamp(mood, -1.0, 1.0)

    def recover(self, rest_seconds: float) -> None:
        """Settle current emotion during rest without recalling or teaching memories."""
        if not math.isfinite(rest_seconds) or rest_seconds <= 0.0:
            return

        valence_half_life = (
            self.POSITIVE_VALENCE_HALF_LIFE if self.valence >= 0.0 else self.NEGATIVE_VALENCE_HALF_LIFE
        )
        mood_half_life = self.POSITIVE_MOOD_HALF_LIFE if self.mood >= 0.0 else self.NEGATIVE_MOOD_HALF_LIFE
        self.arousal *= 2.0 ** (-rest_seconds / self.AROUSAL_RECOVERY_HALF_LIFE)
        self.valence *= 2.0 ** (-rest_seconds / valence_half_life)
        self.mood *= 2.0 ** (-rest_seconds / mood_half_life)

    def to_prompt_token(self) -> str:
        """Describe the current state without replaying the last event's surprise."""
        return self._generate_token(0.0, self.valence, self.arousal, self.mood)

    def evaluate(
        self,
        visual_summary: str,
        user_message: str,
        internal_thought: str,
        is_silence: bool,
        expected_emotions: dict[str, float] | None,
        trauma_memory: str = "",
        flashback_memory: str = "",
        retrieved_memory_context: str = "",
        *,
        allow_learning: bool = True,
        observation: str = "",
        assessment: dict | None = None,
    ) -> tuple[str, float, float]:
        expected_emotions = parse_emotion_prediction(expected_emotions)
        internal_stimulus = trauma_memory or flashback_memory
        context_text, query = self._emotion_input(
            visual_summary, user_message, internal_thought, internal_stimulus, retrieved_memory_context, observation,
        )
        # 아빠가 조용해도(is_silence) 내적 독백이나 시각 정보가 있으면 뇌는 돌아가는 중임.
        is_empty_ctx = not query.text.strip()
        has_stimulus = bool(user_message or internal_stimulus or retrieved_memory_context or observation)

        # 상태 변화값 사전 연산 (내부 필드 필터링)
        # 조회나 저장이 실패하면 부분 결과가 정상 평가처럼 화면에 남지 않게 한다.
        if assessment is not None:
            assessment.clear()
        evidence = {} if assessment is not None and not is_empty_ctx else None
        next_aro, next_val, next_mood, surprise, actual_valence, query_vector = self._predict_next_states(
            query, is_empty_ctx, has_stimulus, expected_emotions, evidence
        )

        # 같은 관찰을 되새기는 일은 현재 느낌에 영향을 줄 수 있지만 새 경험으로 학습하지 않습니다.
        stored = None
        if (
            allow_learning
            and expected_emotions is not None
            and not is_empty_ctx
            and surprise > self.LEARNING_THRESHOLD
            and query_vector
        ):
            identity_context = self._build_context_text(
                visual_summary, user_message, internal_thought, internal_stimulus,
                stable_emotion_context(retrieved_memory_context), observation,
            )
            predicted_valence = self._expected_valence_scalar(expected_emotions)
            stored = self._store_learned_emotion(
                context_text, query_vector, actual_valence, predicted_valence,
                query=query, identity_context=identity_context,
            )
            if evidence is not None:
                evidence.update(gain=self.SURPRISE_ENCODING_GAIN, predicted_valence=predicted_valence)

        if assessment is not None:
            # 갱신 전 각성으로 계산한 값과 실제 DB 쓰기 결과만 관찰자에게 보낸다.
            if user_message.strip() and retrieved_memory_context.strip() and query.mode != "without_retrieved":
                assessment["current_weight"] = query.current_weight
            if query.mode == "without_retrieved":
                assessment["excluded_retrieved"] = True
            assessment.update(
                **(evidence or {}), expected=expected_emotions,
                kind="observation" if allow_learning else "internal",
                allow_learning=allow_learning,
                learning_reason=(
                    "no_input" if is_empty_ctx else "internal" if not allow_learning
                    else "no_prediction" if expected_emotions is None
                    else "stored" if stored is not None else "below_threshold"
                ),
                before=dict(valence=self.valence, arousal=self.arousal, mood=self.mood),
                after=dict(label=self._emotion_label(surprise, next_val, next_aro),
                           valence=next_val, arousal=next_aro, mood=next_mood),
                valence=actual_valence, arousal=self.arousal,
                threshold=self.LEARNING_THRESHOLD,
                error=surprise if expected_emotions is not None and not is_empty_ctx else None, stored=stored,
            )

        if self.trace is not None:
            self.trace("emotion_evaluation", {"embedding_view": query.description(), "expected": expected_emotions,
                                               "embedding_mode": query.mode,
                                               **({"current_weight": query.current_weight} if query.current else {}),
                                               "estimated_valence": actual_valence, "surprise": surprise,
                                               "stored": stored, "allow_learning": allow_learning,
                                               "before": [self.arousal, self.valence, self.mood],
                                               "after": [next_aro, next_val, next_mood]})
        self.arousal, self.valence, self.mood = next_aro, next_val, next_mood
        emotion_token = self._generate_token(surprise, self.valence, self.arousal, self.mood)
        return emotion_token, self.arousal, surprise

    def peek_evaluate(
        self,
        visual_summary: str,
        user_message: str,
        internal_thought: str,
        is_silence: bool,
        expected_emotions: dict[str, float] | None,
        trauma_memory: str = "",
        flashback_memory: str = "",
        retrieved_memory_context: str = "",
    ) -> tuple[str, float, float]:
        """
        내부 정서 상태를 변이시키지 않고,
        주어진 내적 독백이 유발할 감정 상태 토큰과 각성도를 가상으로 예측합니다.
        """
        expected_emotions = parse_emotion_prediction(expected_emotions)
        internal_stimulus = trauma_memory or flashback_memory
        _, query = self._emotion_input(
            visual_summary, user_message, internal_thought, internal_stimulus, retrieved_memory_context,
        )
        has_stimulus = bool(user_message or internal_stimulus or retrieved_memory_context)

        # 객체 상태(self.*)를 건드리지 않고 결과만 리턴받음
        peek_aro, peek_val, peek_mood, surprise, _, _ = self._predict_next_states(
            query, not query.text.strip(), has_stimulus, expected_emotions
        )

        peek_token = self._generate_token(surprise, peek_val, peek_aro, peek_mood)
        return peek_token, peek_aro, surprise

    def _predict_next_states(
        self,
        query: EmotionQuery,
        is_empty_ctx: bool,
        has_stimulus: bool,
        expected_emotions: dict[str, float] | None,
        evidence: dict | None = None,
    ) -> tuple[float, float, float, float, float, list[float] | None]:
        """다음 턴에 유도될 각 상태 가중치 요소를 복사 및 예측 연산합니다 (Side-effect Free)"""
        if is_empty_ctx:
            # 빈 입력을 여러 번 읽어도 휴식 시간이 늘지는 않습니다.
            # 회복은 recover()에 전달한 실제 휴식 시간으로만 계산합니다.
            return self.arousal, self.valence, self.mood, 0.0, self.valence, None

        actual_valence, surprise, query_vector = self._calculate_surprise(query, expected_emotions, evidence)

        # 아빠의 피드백에 즉각 널뛰는 아기다운 상태 업데이트
        arousal_gain = 1.8 if has_stimulus else 1.0
        arousal_spike = surprise + abs(actual_valence) * arousal_gain

        next_arousal = self._blend(self.arousal, arousal_spike, self.MOMENTUM_WEIGHT)
        next_valence = self._blend(self.valence, actual_valence, self.MOMENTUM_WEIGHT)
        next_mood = self._blend(self.mood, actual_valence, self.MOOD_MOMENTUM_WEIGHT)

        return (
            self._clamp(next_arousal, 0.0, 1.0),
            self._clamp(next_valence, -1.0, 1.0),
            self._clamp(next_mood, -1.0, 1.0),
            surprise,
            actual_valence,
            query_vector
        )

    def _inject_seeds(self) -> None:
        seeds = [
            (
                "처음 만난 사람이 자신을 아빠라고 소개하고 내가 한 일을 칭찬해 줘서 기뻤다. "
                "Someone introduced himself as Dad and praised what I did. I felt appreciated.",
                0.9,
            ),
            (
                "알려 준 사실을 수첩에 적어 두었다가 나중에 찾아서 도움이 됐다. "
                "I wrote something down and found it useful when I needed it later.",
                0.75,
            ),
            (
                "실수한 일로 지적을 받았다. 조심해서 고쳐야 한다. "
                "Someone pointed out a mistake I made. I should fix it carefully.",
                -0.8,
            ),
            (
                "조용하고 평화롭다. 관찰하고 학습한다. "
                "It is quiet and peaceful. I observe and learn.",
                0.25,
            ),
            (
                "처음 보는 것이 나왔다. 잘 모르지만 궁금하다. "
                "Something new appeared. I do not understand it yet, but I am curious.",
                0.35,
            ),
        ]

        documents = [seed_text for seed_text, _ in seeds]
        embeddings = self.encoder.encode(documents).tolist()
        self._chroma_call(
            lambda: self.db.upsert(
                embeddings=embeddings,
                documents=documents,
                metadatas=[{"valence": float(valence)} for _, valence in seeds],
                ids=[f"seed_{index}" for index in range(len(seeds))],
            )
        )

    def _emotion_input(
        self, visual: str, user: str, thought: str, stimulus: str, memories: str, observation: str = "",
    ) -> tuple[str, EmotionQuery]:
        """사건 원문은 그대로 두고, 새 말에 딸려 온 회상을 정서 검색에 얼마나 쓸지 비교한다."""
        original = self._build_context_text(visual, user, thought, stimulus, memories, observation)

        def view(raw: str, recalled: str) -> str:
            return emotion_view(
                self.encoder, raw, user=user, observation=observation,
                stimulus=stimulus, visual=visual, thought=thought, memories=recalled,
            )

        mode = embedding_mode(emotion=True)
        if user.strip() and memories.strip() and mode in {"without_retrieved", "blend"}:
            weight = 1.0 if mode == "without_retrieved" else self.CURRENT_VIEW_WEIGHT
            if weight > 0:
                current = view(self._build_context_text(visual, user, thought, stimulus, "", observation), "")
                if weight == 1:
                    return original, EmotionQuery(current, "without_retrieved")
                return original, EmotionQuery(view(original, memories), "blend", current, weight)
        # 도구 결과나 회상이 없는 입력은 기본 설정에서도 한 번만 읽는다.
        return original, EmotionQuery(view(original, memories), "raw" if mode == "raw" else "compact")

    @staticmethod
    def _build_context_text(
        visual_summary: str,
        user_message: str,
        internal_thought: str,
        internal_stimulus: str,
        retrieved_memory_context: str,
        observation: str = "",
    ) -> str:
        return remove_forbidden_han(
            " ".join(
                part.strip()
                for part in [
                    user_message,
                    internal_stimulus,
                    visual_summary,
                    internal_thought,
                    retrieved_memory_context,
                    # 실제 반환값을 아빠의 말이나 내적 해석과 구별해 정서 판단의 단서로 둡니다.
                    f"Actual observation: {observation}" if observation.strip() else "",
                ]
                if part and part.strip()
            )
        )

    def _calculate_surprise(
        self,
        query: EmotionQuery,
        expected_emotions: dict[str, float] | None,
        evidence: dict | None = None,
    ) -> tuple[float, float, list[float]]:
        query_vector = query.encode(self.encoder)
        emotion_count = self._chroma_call(self.db.count)
        if emotion_count == 0:
            raise ValueError("No emotion memories available.")

        result_count = min(self.SIMILAR_EMOTION_COUNT, emotion_count)
        query_results = self._chroma_call(
            lambda: self.db.query(
                query_embeddings=[query_vector],
                n_results=result_count,
            ),
        )

        valence_sum = 0.0
        weight_sum = 0.0
        distances = query_results.get("distances") or [[]]
        metadatas = query_results.get("metadatas") or [[]]

        ids = (query_results.get("ids") or [[]])[0]
        documents = (query_results.get("documents") or [[]])[0]
        candidates = []
        sources = []
        for index, (distance, metadata) in enumerate(zip(distances[0], metadatas[0])):
            if not metadata or "valence" not in metadata:
                continue

            valence = float(metadata["valence"])
            if not math.isfinite(valence) or not math.isfinite(distance) or distance < 0:
                continue
            weight = 1.0 / (float(distance) + 0.001)
            valence_sum += valence * weight
            weight_sum += weight
            key = ids[index] if index < len(ids) else None
            if evidence is not None:
                # 같은 조회의 기록을 보여 준다. 나중에 같은 ID의 값이 바뀔 수 있다.
                doc = documents[index] if index < len(documents) else ""
                text = str(metadata.get("embedding_view") or doc or "")
                sources.append({
                    "id": key, "valence": valence, "weight": weight,
                    "excerpt": text[:160] + ("…" if len(text) > 160 else ""),
                })
            if self.trace is not None:
                candidates.append({
                    "id": key,
                    "distance": float(distance), "valence": valence, "weight": weight,
                    "embedding_mode": metadata.get("embedding_mode", "raw"),
                })
        if self.trace is not None:
            self.trace("emotion_candidates", {"candidates": candidates, "embedding_view": query.description()})

        # 조회 실패를 중립으로 간주하면 그 차이 자체를 새 정서 기억으로 저장할 수 있다.
        if weight_sum <= 0:
            raise ValueError("No usable emotion memories returned.")
        actual_valence = valence_sum / weight_sum
        actual_valence = self._clamp(actual_valence, -1.0, 1.0)
        if evidence is not None:
            for source in sources:
                source["share"] = source.pop("weight") / weight_sum
            evidence.update(sources=sources, embedding_view=query.description())
        surprise = self._calculate_distributional_error(actual_valence, expected_emotions, evidence)

        return actual_valence, surprise, query_vector

    def _calculate_distributional_error(
            self,
            actual_valence: float,
            expected_emotions: dict[str, float] | None,
            evidence: dict | None = None,
    ) -> float:
        """경량 모델의 노이즈 특성을 유지하되, 미세한 토큰 생성 진동만 잡아주는 스무딩"""
        # None은 예측하지 않았거나 이전 결과에 이미 사용한 상태입니다. 모두 0인 예측과 구별합니다.
        estimate = emotion_scores(actual_valence, self.arousal)
        if evidence is not None:
            evidence["estimate"] = estimate
        if expected_emotions is None:
            return 0.0
        gaps = {key: abs(expected_emotions[key] - score) for key, score in estimate.items()}
        raw_error = sum(gaps.values()) / 3.0

        # 종의 특성(경량 모델의 날것의 노이즈)을 해치지 않는 선에서,
        # 미세한 수학적 진동(0.15 미만)으로 인해 무의미한 RPE 스파이크가 튀는 것만 절반으로 부드럽게 깎아줍니다.
        cutoff = 0.15
        if evidence is not None:
            evidence.update(gaps=gaps, raw_error=raw_error, smoothing_cutoff=cutoff)
        return raw_error * 0.5 if raw_error < cutoff else raw_error

    def _store_learned_emotion(
        self,
        context_text: str,
        query_vector: list[float],
        actual_valence: float,
        expected_valence: float,
        *,
        query: EmotionQuery,
        identity_context: str,
    ) -> float:
        # 희망이나 평정이 다음 반응에 영향을 줄 수 있다는 가설. 저장값을 예측 쪽으로
        # 옮기는 효과와 이후 실제 선택이 달라지는지는 구분한다. 음수는 불쾌한 쪽이다.
        learned_valence = actual_valence + self.SURPRISE_ENCODING_GAIN * (
            expected_valence - actual_valence
        )
        learned_valence = self._clamp(learned_valence, -1.0, 1.0)
        stable_id = hashlib.sha256(identity_context.encode("utf-8")).hexdigest()[:24]

        self._chroma_call(
            lambda: self.db.upsert(
                embeddings=[query_vector],
                documents=[context_text],
                metadatas=[{"valence": float(learned_valence), "embedding_view": query.description(),
                            "embedding_mode": query.mode,
                            **({"current_weight": query.current_weight} if query.current else {})}],
                ids=[f"emo_{stable_id}"],
            )
        )

        if self.trace is not None:
            self.trace("emotion_saved", {"id": f"emo_{stable_id}", "valence": learned_valence})
        return learned_valence

    @staticmethod
    def _expected_valence_scalar(expected_emotions: dict[str, float]) -> float:
        expected_joy = expected_emotions["JOY"]
        expected_sad = expected_emotions["SAD"]
        expected_ang = expected_emotions["ANG"]
        return max(min(expected_joy - expected_sad - expected_ang, 1.0), -1.0)

    def _emotion_label(self, surprise: float, valence: float, arousal: float) -> str:
        """주어진 수치를 바탕으로 독립적인 에크만 상태 스트링 토큰을 동적으로 빌드합니다."""
        if surprise > self.EKMAN_THRESHOLD:
            base_emotion = "SURPRISE (DELIGHTED)" if valence > 0.2 else "FEAR (STARTLED)"
        elif valence > 0.35:
            base_emotion = "JOY (EXCITED)" if arousal > 0.6 else "TRUST (SAFE)"
        elif valence < -0.35:
            base_emotion = "FEAR (ALARMED)" if arousal > 0.6 else "SADNESS (HURT)"
        else:
            base_emotion = "CURIOSITY (RESTLESS)" if arousal > 0.5 else "NEUTRAL (CALM)"

        return base_emotion

    def _generate_token(self, surprise: float, valence: float, arousal: float, mood: float) -> str:
        base_emotion = self._emotion_label(surprise, valence, arousal)
        return (
            f"<EKMAN:{base_emotion} | VAL:{valence:.2f} | "
            f"MOOD:{mood:.2f} | ARO:{arousal:.2f} | RPE:{surprise:.2f}>"
        )

    @staticmethod
    def _blend(old_value: float, new_value: float, old_weight: float) -> float:
        return (old_value * old_weight) + (new_value * (1.0 - old_weight))

    @classmethod
    def _open_chroma_client(cls, db_path: str) -> Any:
        return cls._chroma_call(lambda: chromadb.PersistentClient(path=db_path))

    @classmethod
    def _chroma_call(cls, operation: Callable[[], Any]) -> Any:
        for attempt in range(cls.CHROMA_RETRY_COUNT - 1):
            try:
                return operation()
            except Exception:
                time.sleep(cls.CHROMA_RETRY_BASE_DELAY * (2 ** attempt))
        return operation()

    @staticmethod
    def _clamp(value: float, lower_bound: float, upper_bound: float) -> float:
        return max(min(value, upper_bound), lower_bound)
