from __future__ import annotations

import hashlib
import json
import random
import re
import time
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from body import BodyState
from experiment import DEFAULTS
from config import apply_model_cache_policy
from model_loading import load_embedding_model
from embedding_input import encode_search_inputs, episode_parts, search_input, without_prediction
from tools import excerpt, has_forbidden_han, remove_forbidden_han, repair_forbidden_han_leaks, replace_state_file

apply_model_cache_policy()

import chromadb
from sentence_transformers import SentenceTransformer


_NO_CHROMA_FALLBACK = object()
RecallView = Literal["current", "compare", "original"]


@dataclass(frozen=True)
class RetrievedMemory:
    memory_id: str
    text: str
    # 보관 위치는 조회 시점에 확정한다. 같은 사건도 나중에 장기로 옮겨질 수 있다.
    storage: str = ""
    # 현재 실험 설정과 각 기록을 저장할 때 쓴 방식은 다를 수 있다. 관찰 화면에만 쓴다.
    embedding_mode: str = ""
    embedding_chunks: int | None = None


@dataclass(frozen=True)
class _MemoryCandidate:
    score: float
    memory: RetrievedMemory
    roots: frozenset[str]


@dataclass
class MemoryRetrieval:
    memories: list[RetrievedMemory] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # 보관 당시의 기록을 그대로 연 경우에도 현재 해석은 별도로 대조할 수 있게 둡니다.
    current_interpretation: str = ""

    @property
    def status(self) -> str:
        if self.errors:
            return "partial" if self.memories else "error"
        return "ok" if self.memories else "empty"


class FactNotepad:
    """Deterministic key-value store for facts that should bypass vector search."""

    INVALID_FACT_KEYS = {
        "",
        "key",
        "fact",
        "emotion",
        "thought",
        "response",
        "expect",
        "tool",
        "none",
        "null",
    }
    MAX_FACT_KEY_CHARS = 80
    MAX_FACT_VALUE_CHARS = 300

    def __init__(self, file_path: str = "facts.json") -> None:
        self.file_path = Path(file_path)
        self.facts, needs_save = self._load()
        if needs_save:
            self._save()

    @staticmethod
    def _normalize_key(key: str) -> str:
        return " ".join(key.split()).casefold()

    def key_for_write(self, key: str) -> str:
        """실제 기존 키와 새 항목의 별칭을 같은 규칙으로 해석한다."""
        # 기존 파일의 키는 읽을 때 고치지 않으므로, 실제 키로 요청한 수정도 그대로 적용한다.
        key = key.strip()
        clean_key = self._clean_fact_text(key)
        if key in self.facts:
            return key
        normalized_key = self._normalize_key(key)
        if clean_key in self.facts:
            return clean_key
        # 이미 저장된 별칭이 하나라면 그 항목을 수정한다. 충돌한 원본을 임의로 합치지 않는다.
        aliases = [existing for existing in self.facts if self._normalize_key(existing) == normalized_key]
        if len(aliases) > 1:
            raise ValueError("같은 대상의 항목이 여러 개 있습니다. 수정할 기존 항목 이름을 그대로 적어 주세요.")
        return aliases[0] if aliases else clean_key

    def add_fact(self, key: str, value: str) -> tuple[str, str]:
        clean_key = self.key_for_write(key)
        clean_value = self._clean_fact_text(value)
        self._validate_fact(clean_key, clean_value)

        updated_facts = {**self.facts, clean_key: clean_value}
        # 저장 실패 후의 재판단에서도 디스크와 같은 사실을 사용한다.
        self._save(updated_facts)
        self.facts = updated_facts
        return clean_key, clean_value

    def get_all(self) -> str:
        return "\n".join(f"- {key}: {value}" for key, value in self.facts.items())

    def _load(self) -> tuple[dict[str, str], bool]:
        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                loaded_facts = json.load(file)
        except FileNotFoundError:
            return {}, True
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read state file {self.file_path}: {error}") from error

        if not isinstance(loaded_facts, dict):
            raise ValueError(f"Expected a JSON object in {self.file_path}.")

        for key, value in loaded_facts.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError(
                    f"{self.file_path}의 {key!r} 항목은 이름과 내용이 모두 문자열이어야 합니다. "
                    "원본 파일은 변경하지 않았습니다."
                )

        # 저장 규칙은 새 쓰기에만 적용한다. 읽기·재시작으로 기존 사실을 지우거나 바꾸지 않는다.
        return loaded_facts, False

    def _save(self, facts: dict[str, str] | None = None) -> None:
        temp_path = self.file_path.with_suffix(f"{self.file_path.suffix}.tmp")
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(self.facts if facts is None else facts, file, ensure_ascii=False, indent=4)
        replace_state_file(temp_path, self.file_path)

    @classmethod
    def _validate_fact(cls, key: str, value: str) -> None:
        lower_key = key.strip().lower()
        lower_value = value.strip().lower()
        if lower_key in cls.INVALID_FACT_KEYS:
            raise ValueError("항목 이름에 key, fact 같은 형식용 이름 대신 기억할 대상이나 속성을 적어 주세요.")
        if lower_value in {"", "none", "null", "n/a"}:
            raise ValueError("내용이 비어 있거나 none, null, n/a로 되어 있습니다. 기억할 사실을 적어 주세요.")
        if len(key) > cls.MAX_FACT_KEY_CHARS:
            raise ValueError(f"항목 이름이 {len(key)}자입니다. {cls.MAX_FACT_KEY_CHARS}자 이내로 줄여 주세요.")
        if len(value) > cls.MAX_FACT_VALUE_CHARS:
            raise ValueError(f"내용이 {len(value)}자입니다. {cls.MAX_FACT_VALUE_CHARS}자 이내로 줄여 주세요.")

    @staticmethod
    def _clean_fact_text(text: str) -> str:
        # 직접 입력과 도구 모두 공백 이외의 변경은 기존 항목을 찾기 전에 거절한다.
        original = " ".join(text.split())
        cleaned = remove_forbidden_han(text)
        cleaned = re.sub(r"<\|.*?\|>", "", cleaned)
        cleaned = cleaned.replace("<FACT>", "").replace("</FACT>", "")
        if " ".join(cleaned.split()) != original:
            raise ValueError("저장할 수 없는 글자가 있어요. 수첩은 그대로예요.")
        return original


class MemoryManager:
    """Tiered episodic memory backed by ChromaDB hot and cold collections."""
    FORGET_THRESHOLD = 0.15  # 기본 삭제 문턱값 (이 점수보다 각성도가 낮으면 기억 삭제)
    ARCHIVE_MARGIN = 0.10  # 기본 아카이브 마진 (삭제는 면했지만 이 마진보다 낮으면 장기 기억으로 이동)

    # 실험해보니 인위적으로 이 값을 제한하는 건 기억의 자유로운 정리를 심하게 막는 것으로 보여짐
    MAX_FORGET_THRESHOLD = 1.00  # 삭제 문턱값의 상한선 (1.00으로 설정해 사실상 제한 해제)
    MAX_ARCHIVE_THRESHOLD = 1.00  # 아카이브 문턱값의 상한선 (1.00으로 설정해 사실상 제한 해제)

    # --- 인지 부하 및 감정 가드레일 ---
    MIN_ARCHIVE_MARGIN = 0.04  # 과부하로 마진이 압축될 때, 삭제와 보존 구역이 겹치지 않게 막는 최소 버퍼
    ADAPTIVE_FORGET_GAIN = 0.35  # 정보 과부하(밀린 작업) 발생 시 망각 속도를 얼마나 가속할지 결정하는 민감도
    LOW_VALENCE_KEEP_THRESHOLD = -0.25  # 감정 수치(Valence)가 이 기준보다 낮으면 '강한 부정 감정(상처)'으로 판단해 삭제 방지

    # --- 기억 종류별 망각 저항 보너스 (각성도에 더해져서 잘 안 잊히게 만듦) ---
    KIND_RETENTION_BONUS = {
        "fact": 0.35,  # 사실성 정보 보존력 최상
        "threat": 0.30,  # 위협/경고 정보 보존력 상
        "consolidated": 0.20,  # 이미 한 번 압축된 기억 보존력 중
        "reward": 0.16,  # 보상/칭찬 기억 보존력 중하
        "surprise": 0.12,  # 놀라운 사건 기억 보존력 하
        "diary": 0.12,  # 일기 형태 기억 보존력 하
        "episode": 0.00,  # 일반 일상 대화는 보너스 없음 (가장 쉽게 잊힘)
    }

    # --- 기억 종류별 장기 기억(Cold) 전환 압력 가중치 (지속성 점수) ---
    KIND_CONSOLIDATION_BONUS = {
        "fact": 0.80,  # 지식성 팩트는 무조건 장기 기억으로 넘기도록 강력 유도
        "threat": 0.70,  # 위험 신호도 장기 기억 전환 최우선 순위
        "consolidated": 0.10,  # 이미 압축된 것은 중복 처리 방지를 위해 최하위
        "reward": 0.35,  # 긍정 보상 기억 전환율 중
        "surprise": 0.50,  # 놀라운 사건은 장기 기억으로 비교적 잘 넘어감
        "diary": 0.45,  # 기록 가치가 있는 일기 전환율 중상
        "episode": 0.20,  # 일반 일상은 장기 기억 전환율 낮음
    }

    # --- 기억 종류별 조회 가능성 보너스 (이성 엔진에 먼저 떠오르게 만드는 정도) ---
    KIND_RETRIEVAL_BONUS = {
        "fact": 0.08,
        "threat": 0.10,
        "consolidated": 0.04,
        "reward": 0.04,
        "surprise": 0.06,
        "diary": 0.04,
        "episode": 0.00,
    }

    # --- 구조화 배정 및 연산 범위 ---
    RESTRUCTURE_BATCH_SIZE = 300  # 한 번에 스캔하고 정리할 단기 기억(Hot)의 기본 묶음 크기
    ARCHIVE_THRESHOLD_BUFFER = 0.03  # 삭제와 장기기억 전환 문턱이 겹치지 않게 두는 최소 간격

    # --- 몸 상태 비용 계수 ---
    TRAUMA_MEMORY_READ_EFFORT = 0.25  # 위협 기억 후보군을 훑는 비용은 일반 대화 조회보다 낮게 처리
    FLASHBACK_MEMORY_READ_EFFORT = DEFAULTS["FLASHBACK_MEMORY_READ_EFFORT"]  # 꿈/플래시백 샘플링은 얕은 무작위 찌르기에 가깝게 처리
    RECENT_MEMORY_READ_EFFORT = 0.25  # 최근 기억 훑기는 디버그/꿈 보조용이므로 낮은 비용
    RESTRUCTURE_SCAN_READ_EFFORT = 0.25  # 수면 중 정리 스캔은 외부 응답용 검색보다 낮은 비용

    # --- 인지 임계치 및 검색 제한 ---
    TRAUMA_THRESHOLD = 0.6  # 트라우마성 각인 기준 (이 각성도를 넘으면 위협 기억으로 강하게 보존 유도)
    LEARNING_SURPRISE_THRESHOLD = 0.3  # 새로 배운 것(깨달음)으로 인정하여 삭제를 면하게 해주는 놀라움 기준점
    INITIAL_EPISODE_COUNT = DEFAULTS["INITIAL_EPISODE_COUNT"]
    RECALL_CONTEXT_LIMIT = 4  # 추가로 회상한 사건·일기를 합쳐 다음 판단에 보여 줄 최대 건수
    CANDIDATES_PER_TIER = 8  # 먼저 읽을 건수를 줄여도 최근·장기기억의 검색 범위는 보존한다.
    FLASHBACK_SAMPLE_ATTEMPTS = 10  # 수면/대기 중 유효한 꿈(플래시백)을 찾기 위해 무작위 찌르기를 시도할 횟수
    RECENT_MEMORY_SCAN_LIMIT = 300  # 플래시백 및 대화 흐름 추적 시 훑어볼 최신 기억의 물리적 한계선

    # --- 기억 조회 관련 감정 영향도 ---
    RETRIEVAL_MIN_SIMILARITY = DEFAULTS["RETRIEVAL_MIN_SIMILARITY"]  # 실측 거리 분포에 맞춰 실험에서 조정합니다.
    RETRIEVAL_SURPRISE_TRAUMA_WEIGHT = 0.2
    RETRIEVAL_MOOD_RESONANCE_WEIGHT = 0.08  # 현재 기분과 같은 방향의 정서 기억은 더 쉽게 떠오름 (기분 좋을땐 좋은 생각)
    RETRIEVAL_AROUSAL_RESONANCE_WEIGHT = 0.04  # 현재 각성도와 비슷한 강도의 기억은 약하게 공명
    # 아래 상수 합은 1로 맞추는 것을 권장 (KIND_RETRIEVAL_BONUS와 적정 스케일로 맞출 것)
    RETRIEVAL_SIMILARITY_WEIGHT = 0.62  # 의미가 가까운 후보를 먼저 뽑는다. 후보끼리 비슷하면 다른 가산점이 순서를 바꿀 수 있다.
    RETRIEVAL_AROUSAL_WEIGHT = DEFAULTS["RETRIEVAL_AROUSAL_WEIGHT"]  # 각성도가 높은 기억은 현재 판단에 더 잘 끼어듦
    RETRIEVAL_SURPRISE_WEIGHT = 0.14  # 놀라웠던 기억은 학습 신호로 더 잘 떠오름
    RETRIEVAL_VALENCE_WEIGHT = 0.06  # 좋든 싫든 감정 절댓값이 큰 기억은 약하게 보정 (negative loop, 안정성 확보)

    # --- 시간 감쇄 상수 ---
    EMOTIONAL_TIME_DECAY_LAMBDA = 0.015  # 정서 기억의 지수 감쇄율
    FACT_TIME_DECAY_RATE = 0.005  # 팩트 기억의 선형 감쇄율
    EPISODE_TIME_DECAY_RATE = 0.02  # 일반 일상 기억의 선형 감쇄율
    MIN_TIME_DECAY = 0.10  # 시간이 오래 지나도 남겨둘 최소 흔적

    # --- 압축 및 재정리 상수 ---
    ARCHIVE_CHUNK_SIZE = 7  # 한 번에 압축할 기억 묶음 크기
    COLD_REVIEW_CHARS = 600  # 회상용 표현의 상한. 보관 원문을 덮어쓰지 않습니다.
    DREAM_CANDIDATE_WINDOW = 7  # 최근/임의 구간을 작게 읽고 그 안에서 꿈의 단서를 고릅니다.
    DREAM_SOURCE_LABEL = "[DREAM HYPOTHESIS: not an observed event]"

    # --- 데이터 파이프라인 및 DB 가드레일 ---
    CONSOLIDATED_PREVIEW_CHARS = 2_000  # 장기 기억으로 압축(요약)할 때 컨텍스트로 밀어 넣을 최대 텍스트 길이
    MAX_MEMORY_CONTENT_CHARS = 3_000  # 크로마 DB에 들어가는 단일 기억 조각의 최대 글자 수 제한
    MAX_RETRIEVED_MEMORY_CHARS = MAX_MEMORY_CONTENT_CHARS + 400  # 출처·몸 상태를 포함한 입력 한도
    CHROMA_RETRY_COUNT = 3  # Chroma DB 연결 지연 또는 에러 발생 시 최대 재시도 횟수
    CHROMA_RETRY_BASE_DELAY = 0.5  # DB 재시도 간격의 시작 대기 시간(초 단위, 지수 백오프 적용)

    def __init__(
        self,
        db_path: str = "./memory_db",
        body_state: BodyState | None = None,
        *,
        encoder: SentenceTransformer | None = None,
    ) -> None:
        self.body_state = body_state
        self.trace: Callable[[str, object], None] | None = None
        self._recent_experience_ids: list[str] = []
        self.encoder = encoder if encoder is not None else load_embedding_model()
        self.client = self._open_chroma_client(db_path)
        self.hot_storage = self._chroma_call(lambda: self.client.get_or_create_collection(name="hot_episodic"))
        self.cold_storage = self._chroma_call(lambda: self.client.get_or_create_collection(name="cold_archive"))

    def set_body_state(self, body_state: BodyState) -> None:
        self.body_state = body_state

    def pending_memory_count(self) -> int:
        """정리 필요성의 저렴한 대용치. 내용을 읽거나 임베딩을 만들지는 않습니다."""
        return max(0, int(self._chroma_call(self.hot_storage.count, fallback=0)))

    def finish_archives_if_hot_empty(self) -> None:
        # 마지막 원문을 옮긴 직후 종료되면 다음 HOT 정리 기회가 없다.
        # 실제 건수를 확인한 뒤 남은 표시만 풀어 장기기억을 다시 검토할 수 있게 한다.
        if self._chroma_call(self.hot_storage.count) != 0:
            return
        pending = self._chroma_call(lambda: self.cold_storage.get(where={"move_pending": True}, include=[]))
        for key in pending["ids"]:
            self._mark_archived(key)

    def pending_cold_count(self) -> int:
        return max(0, int(self._chroma_call(self.cold_storage.count, fallback=0)))

    def store_memory(
        self,
        content: str,
        emotion_token: str,
        arousal_score: float,
        *,
        valence_score: float = 0.0,
        surprise_score: float = 0.0,
        memory_kind: str = "episode",
        source: str = "experience",
        source_ids: list[str] | None = None,
    ) -> None:
        clean_content = remove_forbidden_han(content).strip()
        if not clean_content or self._is_empty_memory(clean_content):
            return
        clean_source = self._memory_source(clean_content, {"source": source})
        if clean_source == "dream" and not clean_content.startswith(self.DREAM_SOURCE_LABEL):
            clean_content = f"{self.DREAM_SOURCE_LABEL} {clean_content}"
        clean_content = clean_content[:self.MAX_MEMORY_CONTENT_CHARS]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        content_hash = hashlib.sha256(clean_content.encode("utf-8")).hexdigest()[:12]
        doc_id = f"mem_{timestamp}_{content_hash}"
        clean_kind = str(memory_kind or "episode").lower()
        metadata = {
            "emotion": emotion_token,
            "arousal": BodyState.coerce_float(arousal_score, 0.0),
            "valence": BodyState.coerce_float(valence_score, 0.0),
            "surprise": BodyState.coerce_float(surprise_score, 0.0),
            "kind": clean_kind,
            "time": timestamp,
            "source": clean_source,
            # Chroma의 단일 값 메타데이터에 근거 ID 목록을 JSON으로 보관합니다.
            "source_ids": json.dumps(list(dict.fromkeys(source_ids or [])), ensure_ascii=False),
        }
        if self.body_state is not None:
            metadata.update(self.body_state.to_memory_metadata())

        prepared = search_input(self.encoder, clean_content)
        if not prepared.view.strip():
            raise ValueError("Memory embedding input is empty.")
        metadata.update(prepared.metadata())
        embeddings = encode_search_inputs(self.encoder, [prepared])
        self._chroma_call(
            lambda: self.hot_storage.add(
                documents=[clean_content],
                embeddings=embeddings,
                metadatas=[metadata],
                ids=[doc_id],
            )
        )
        if clean_source == "experience" and clean_kind != "consolidated":
            self._recent_experience_ids.append(doc_id)
            del self._recent_experience_ids[:-self.ARCHIVE_CHUNK_SIZE]
        if self.trace is not None:
            self.trace("memory_saved", {"id": doc_id, "kind": clean_kind, "source": clean_source,
                                        **prepared.metadata(), "source_ids": source_ids or []})
        if self.body_state is not None:
            self.body_state.on_memory_write(
                memory_kind=clean_kind,
                arousal=arousal_score,
                valence=valence_score,
                surprise=surprise_score,
            )

    def retrieve_memory(
            self,
            query: str,
            current_arousal: float = 0.0,
            current_mood: float = 0.0,
            *,
            detail: bool = False,
    ) -> MemoryRetrieval:
        clean_query = remove_forbidden_han(query).strip()
        if not clean_query:
            return MemoryRetrieval()
        if detail and re.fullmatch(r"mem_[0-9a-zA-Z_]{1,100}", clean_query):
            return self._retrieve_by_id(clean_query)

        try:
            query_embedding = self._embed_text(clean_query)
        except Exception as error:
            return MemoryRetrieval(errors=[f"Embedding: {error}"[:240]])
        retrieved_candidates: list[_MemoryCandidate] = []
        errors: list[str] = []
        for collection, label in (
            (self.hot_storage, "VIVID"),
            (self.cold_storage, "DISTANT"),
        ):
            try:
                retrieved_candidates.extend(self._query_collection(
                    collection, query_embedding, label, current_arousal, current_mood,
                    detail=detail,
                ))
            except Exception as error:
                # 일부 저장소를 못 읽은 경우를 '관련 기억 없음'으로 바꾸지 않습니다.
                errors.append(f"{label}: {error}"[:240])

        retrieved_candidates.sort(key=lambda item: item.score, reverse=True)
        result_limit = self.RECALL_CONTEXT_LIMIT if detail else self.INITIAL_EPISODE_COUNT
        memories: dict[str, RetrievedMemory] = {}
        covered: set[str] = set()
        selected_scores = []

        def competition_score(item: _MemoryCandidate) -> float:
            # 약한 독립 기억을 무조건 앞세우지 않고, 일부 근거가 겹치는 예외도 읽을 수 있게 합니다.
            overlap = len(item.roots & covered) / max(1, len(item.roots))
            return item.score if detail else item.score / (1.0 + overlap)

        while retrieved_candidates and len(memories) < result_limit:
            index = max(range(len(retrieved_candidates)), key=lambda i: competition_score(retrieved_candidates[i]))
            candidate = retrieved_candidates.pop(index)
            memory = candidate.memory
            if memory.memory_id in memories:
                continue
            memories[memory.memory_id] = memory
            if self.trace is not None:
                selected_scores.append({"id": memory.memory_id, "score": candidate.score,
                                        "competition_score": competition_score(candidate)})
            covered.update(candidate.roots)
        if self.body_state is not None:
            # HOT/COLD의 분할 방식이 아니라 실제 읽은 기억 수에 비용을 부과합니다.
            self.body_state.on_memory_read(len(memories))
        if self.trace is not None:
            self.trace("memory_retrieval", {"query": clean_query, "detail": detail,
                                            "selected": list(memories), "ranking": selected_scores, "errors": errors})
        return MemoryRetrieval(list(memories.values()), errors)

    def retrieve_trauma(self) -> str:
        query_results = self._chroma_call(
            lambda: self.hot_storage.get(
                where={"kind": "threat"},
                limit=50,
                include=["documents", "metadatas"],
            ),
            fallback={},
        )
        documents = query_results.get("documents") if query_results else None
        metadatas = query_results.get("metadatas") if query_results else None
        if not documents or not metadatas:
            return ""

        weighted_documents = []
        for document, metadata in zip(documents, metadatas):
            metadata = metadata or {}
            clean_document = remove_forbidden_han(document).strip()
            if self._is_empty_memory(clean_document):
                continue
            valence = self._read_metadata_number(metadata, "valence", 0.0)
            arousal = self._read_metadata_number(metadata, "arousal", 0.0)
            surprise = self._read_metadata_number(metadata, "surprise", 0.0)
            weight = arousal + max(0.0, -valence) + self.RETRIEVAL_SURPRISE_TRAUMA_WEIGHT * surprise
            if self._memory_source(clean_document, metadata) == "dream":
                clean_document = f"{self.DREAM_SOURCE_LABEL} {clean_document}"
            weighted_documents.append((clean_document, max(weight, 0.01)))

        if weighted_documents:
            if self.body_state is not None:
                self.body_state.on_memory_read(len(weighted_documents), effort=self.TRAUMA_MEMORY_READ_EFFORT)
            return self._weighted_choice(weighted_documents)
        return ""

    def retrieve_flashback(self) -> str:
        collections = [self.hot_storage, self.cold_storage]
        attempts_used = 0
        for _ in range(self.FLASHBACK_SAMPLE_ATTEMPTS):
            attempts_used += 1
            collection = random.choice(collections)
            document = remove_forbidden_han(self._sample_document(collection)).strip()
            if document and "[CONSOLIDATED]" not in document and not self._is_empty_memory(document):
                if self.body_state is not None:
                    self.body_state.on_memory_read(attempts_used, effort=self.FLASHBACK_MEMORY_READ_EFFORT)
                return document
        if self.body_state is not None:
            self.body_state.on_memory_read(attempts_used, effort=self.FLASHBACK_MEMORY_READ_EFFORT)
        return ""

    def get_recent_memories(self, limit: int = 5) -> list[str]:
        memories: list[tuple[str, str]] = []
        memories.extend(self._recent_collection_items(self.hot_storage, limit, "HOT"))
        memories.extend(self._recent_collection_items(self.cold_storage, limit, "COLD"))
        memories.sort(key=lambda item: item[0], reverse=True)
        recent_memories = [memory for _, memory in memories[:limit]]
        if self.body_state is not None:
            self.body_state.on_memory_read(len(recent_memories), effort=self.RECENT_MEMORY_READ_EFFORT)
        return recent_memories

    def sample_dream_seed(self, thought_cue: str = "") -> tuple[str, list[str]]:
        """꿈 발생이 결정된 뒤에만 호출합니다. 단서가 없으면 조용히 쉽니다."""
        candidates: dict[str, tuple[str, dict]] = {}
        similarities: dict[str, float] = {}
        query_embedding = None
        embedding_attempted = False
        errors: list[str] = []

        def read(operation: Callable[[], Any], label: str, fallback: Any) -> Any:
            try:
                return self._chroma_call(operation)
            except Exception as error:
                # 재시도 뒤에도 못 읽은 경우만 남기고, 기존 대체 후보 선택은 유지합니다.
                errors.append(f"{label}: {error}"[:240])
                return fallback

        clean_cue = remove_forbidden_han(thought_cue).strip()[:600]
        collections = [
            (collection, label, read(collection.count, f"{label} count", 0))
            for collection, label in ((self.hot_storage, "HOT"), (self.cold_storage, "COLD"))
        ]
        has_alternatives = sum(count for _, _, count in collections) > 1
        for collection, label, count in collections:
            if not count:
                continue
            window = min(count, self.DREAM_CANDIDATE_WINDOW)
            related_count = 0
            if clean_cue and has_alternatives and not embedding_attempted:
                embedding_attempted = True
                try:
                    query_embedding = self._embed_text(clean_cue)
                except Exception as error:
                    errors.append(f"Embedding: {error}"[:240])
                    print(f"[System] Thought cue lookup skipped: {error}")
            if query_embedding is not None:
                # 기존 두 구간의 총한도 안에서 임의 후보 일부만 의미 검색으로 바꿉니다.
                related = read(
                    lambda: collection.query(
                        query_embeddings=[query_embedding], n_results=max(1, window // 2),
                        include=["documents", "metadatas", "distances"],
                    ),
                    f"{label} query", {},
                )
                for doc_id, document, metadata, distance in zip(
                    (related.get("ids") or [[]])[0], (related.get("documents") or [[]])[0],
                    (related.get("metadatas") or [[]])[0], (related.get("distances") or [[]])[0],
                ):
                    candidates[doc_id] = (remove_forbidden_han(document).strip(), metadata or {})
                    similarities[doc_id] = 1.0 / (1.0 + max(0.0, BodyState.coerce_float(distance, 1.0)))
                    related_count += 1
            random_window = window - related_count
            # 최근 구간과 임의 구간을 함께 봅니다. 위협/좋은 기억의 비율을 고정하지 않습니다.
            windows = {(max(0, count - window), window)}
            if random_window:
                windows.add((random.randint(0, max(0, count - random_window)), random_window))
            for offset, limit in windows:
                result = read(
                    lambda: collection.get(limit=limit, offset=offset, include=["documents", "metadatas"]),
                    f"{label} get", {},
                )
                for doc_id, document, metadata in zip(
                    result.get("ids") or [], result.get("documents") or [], result.get("metadatas") or []
                ):
                    candidates[doc_id] = (remove_forbidden_han(document).strip(), metadata or {})

        if self.body_state is not None:
            self.body_state.on_memory_read(len(candidates), effort=self.FLASHBACK_MEMORY_READ_EFFORT)

        weighted_ids: list[tuple[str, float]] = []
        diagnostics = []
        now = datetime.now()
        for doc_id, (document, metadata) in candidates.items():
            if self._is_empty_memory(document) or self._memory_source(document, metadata) == "dream":
                if self.trace is not None:
                    diagnostics.append({"id": doc_id, "excluded": "empty" if self._is_empty_memory(document) else "dream"})
                continue
            try:
                remembered_at = datetime.strptime(str(metadata.get("time", ""))[:15], "%Y%m%d_%H%M%S")
                age_hours = max(0.0, (now - remembered_at).total_seconds() / 3600)
                recency = 1 / (1 + age_hours)
            except ValueError:
                recency = 0.0
            arousal = self._read_metadata_number(metadata, "arousal", 0.0)
            surprise = self._read_metadata_number(metadata, "surprise", 0.0)
            # 새 기억과 오래됐어도 정서적으로 두드러진 기억 모두 기회를 얻습니다.
            weight = 0.1 + recency + max(0.0, arousal) + max(0.0, surprise)
            # 후보가 이미 겹쳐도 현재 생각이 선택 확률에 반영되도록 기존 의미 가중치를 씁니다.
            weight += self.RETRIEVAL_SIMILARITY_WEIGHT * similarities.get(doc_id, 0.0)
            weighted_ids.append((doc_id, weight))
            if self.trace is not None:
                diagnostics.append({
                    "id": doc_id, "weight": weight, "recency": recency, "arousal": arousal, "surprise": surprise,
                    "similarity": similarities.get(doc_id, 0.0),
                })
        selected_id = self._weighted_choice(weighted_ids) if weighted_ids else None
        if self.trace is not None:
            # 후보 선택과 이후 추론의 고착을 구별합니다. 원문 재조회나 임베딩은 하지 않습니다.
            self.trace("recall_seed_candidates", {
                "cue_present": bool(clean_cue), "cue_embedding_ready": query_embedding is not None,
                "candidates": diagnostics, "selected": selected_id, "errors": errors,
            })
        if selected_id is None:
            return "", []
        document, metadata = candidates[selected_id]
        document = self._recall_text(document, metadata, view="current")
        excerpt = document[:self.MAX_MEMORY_CONTENT_CHARS]
        if len(document) > len(excerpt):
            excerpt += " [Excerpt truncated]"
        return f"[Remembered source: {selected_id}] {excerpt}", [selected_id]

    def restructure_hierarchical_memory(
        self, cortex: Any, verbose: bool = False, *, should_interrupt: Callable[[], bool] | None = None,
    ) -> int:
        if should_interrupt and should_interrupt():
            return 0
        # 보관은 됐지만 원문 삭제가 중단된 묶음은 다른 사건과 다시 섞기 전에 마무리한다.
        pending = self._chroma_call(
            lambda: self.cold_storage.get(where={"move_pending": True}, include=["metadatas"])
        )
        for archive_id, metadata in zip(pending["ids"], pending["metadatas"], strict=True):
            if should_interrupt and should_interrupt():
                return 0
            self._finish_archive(archive_id, json.loads(metadata["move_ids"]))
        hot_count = self._chroma_call(self.hot_storage.count, fallback=0)
        if hot_count <= 0 or (should_interrupt and should_interrupt()):
            return 0

        # [1. 정보 간섭과 평균 회귀]
        # 인지 모방 : 평소 대비 많은 일이나 정보 과부하가 있었으면, 망각도 더 많이. 안정 시 기본 상태로 부드럽게 복원됩니다.
        # 즉, 단기(HOT) 기억이 일반적 망각 배치 크기를 초과할 때만 정리 압력이 증가합니다.
        backlog_pressure = max(
            0.0,
            (hot_count - self.RESTRUCTURE_BATCH_SIZE) / max(1, self.RESTRUCTURE_BATCH_SIZE),
        )
        adaptive_multiplier = 1.0 + self.ADAPTIVE_FORGET_GAIN * math.log1p(backlog_pressure)
        dynamic_forget_threshold = min(self.MAX_FORGET_THRESHOLD, self.FORGET_THRESHOLD * adaptive_multiplier)
        dynamic_margin = max(self.MIN_ARCHIVE_MARGIN, self.ARCHIVE_MARGIN / adaptive_multiplier)

        # 한 번의 정리가 휴식을 오래 점유하지 않게 읽기와 모델 호출을 각각 제한합니다.
        fetch_limit = min(self.RESTRUCTURE_BATCH_SIZE, hot_count)

        # 앞쪽을 더 자주 살피되 마지막 구간도 뽑힐 수 있게 한다. 조회 순서가 곧 시간순은 아니다.
        max_space = hot_count - fetch_limit
        bias_ratio = random.betavariate(1.0, 3.0)
        scan_offset = min(max_space, int(bias_ratio * (max_space + 1)))

        if verbose:
            print(
                f"[Memory Restructure] DB Count: {hot_count} | Scan Range: 0~{max_space} | "
                f"Selected Spot: {scan_offset} (Ratio: {bias_ratio:.2f})"
            )

        hot_memories = self._chroma_call(
            lambda: self.hot_storage.get(
                limit=fetch_limit,
                offset=scan_offset,
                include=["documents", "metadatas", "embeddings"],
            ),
            fallback={},
        )

        ids = hot_memories.get("ids") if hot_memories else None
        documents = hot_memories.get("documents") if hot_memories else None
        metadatas = hot_memories.get("metadatas") if hot_memories else None
        if not ids or not documents or not metadatas:
            if verbose:
                print(f"[Memory Restructure] Early Exit | No memories fetched at offset {scan_offset}.")
            return 0

        if self.body_state is not None:
            self.body_state.on_memory_read(len(ids), effort=self.RESTRUCTURE_SCAN_READ_EFFORT)

        parsed_items = []
        decayed_arousals = []
        now_dt = datetime.now()

        # [2. 이중 경로 감쇄(Dual-path Decay) 적용]
        for doc_id, document, metadata in zip(ids, documents, metadatas):
            metadata = metadata or {}
            arousal = self._read_metadata_number(metadata, "arousal", 0.0)
            kind = str(metadata.get("kind", "episode")).lower()
            ts_str = metadata.get("time", "")

            hours_passed = 0.0
            if ts_str and '_' in ts_str:
                try:
                    parts = ts_str.split('_')
                    dt = datetime.strptime(parts[0] + '_' + parts[1], "%Y%m%d_%H%M%S")
                    hours_passed = max(0.0, (now_dt - dt).total_seconds() / 3600.0)
                except Exception as error:
                    if verbose:
                        print(f"[System] Memory decay - timestamp parse failure {error}")
                    pass

            # 정서 데이터(위협, 보상, 놀람 등)는 지수 감쇄로 은은하게 보존
            if kind in {"threat", "reward", "surprise", "diary"}:
                time_decay = math.exp(-self.EMOTIONAL_TIME_DECAY_LAMBDA * hours_passed)
            # 일상/팩트 데이터는 선형 감쇄로 시스템 자원 관리를 위해 단호하게 삭제
            elif kind == "fact":
                time_decay = max(self.MIN_TIME_DECAY, 1.0 - (self.FACT_TIME_DECAY_RATE * hours_passed))
            else:
                time_decay = max(self.MIN_TIME_DECAY, 1.0 - (self.EPISODE_TIME_DECAY_RATE * hours_passed))

            decayed_arousals.append(arousal * time_decay)
            parsed_items.append((doc_id, document, metadata, time_decay))

        average_arousal = sum(decayed_arousals) / max(1, len(decayed_arousals))
        # 인지 부하 비중에 따라 망각 문턱값과 마진을 동적으로 스케일링 (생물학적 간섭 메커니즘 모사)
        archive_threshold = min(
            self.MAX_ARCHIVE_THRESHOLD,
            max(dynamic_forget_threshold + self.ARCHIVE_THRESHOLD_BUFFER, average_arousal - dynamic_margin),
        )

        if verbose:
            print(
                f"[Memory Restructure] Fetched: {len(ids)} | Avg Arousal: {average_arousal:.4f} -> Archive Thresh: {archive_threshold:.4f}"
            )

        ids_to_delete: list[str] = []
        archive_candidates: list[tuple[str, str, dict]] = []

        for doc_id, document, metadata, time_decay in parsed_items:
            metadata = metadata or {}
            kind = str(metadata.get("kind", "episode")).lower()
            arousal = self._read_metadata_number(metadata, "arousal", 0.0)
            surprise = self._read_metadata_number(metadata, "surprise", 0.0)
            valence = self._read_metadata_number(metadata, "valence", 0.0)

            if self._is_empty_memory(document):
                ids_to_delete.append(doc_id)
                continue

            retention_bonus = self.KIND_RETENTION_BONUS.get(kind, 0.0)
            effective_arousal = (arousal + retention_bonus) * time_decay

            should_delete = (
                    effective_arousal < dynamic_forget_threshold
                    and surprise < self.LEARNING_SURPRISE_THRESHOLD
                    and valence > self.LOW_VALENCE_KEEP_THRESHOLD
            )

            if should_delete:
                ids_to_delete.append(doc_id)
                continue

            if effective_arousal < archive_threshold:
                archive_candidates.append((doc_id, document, metadata))

        # 조회 중 입력이 들어오면 원본을 그대로 두고 대화로 돌아갑니다.
        if should_interrupt and should_interrupt():
            return 0
        if ids_to_delete:
            self._chroma_call(lambda: self.hot_storage.delete(ids=ids_to_delete))
            if self.trace is not None:
                self.trace("memory_forgotten", {"ids": ids_to_delete})

        archived_count = 0
        if archive_candidates and not (should_interrupt and should_interrupt()):
            # 이미 저장된 벡터를 사용해 첫 후보와 가까운 경험부터 묶습니다.
            # 유사도가 같은 규칙을 뜻하지는 않으므로 출처·길이 제한은 유지합니다.
            vectors = hot_memories.get("embeddings")
            if vectors is not None and len(vectors) == len(ids) and len(archive_candidates) > 1:
                by_id = dict(zip(ids, vectors, strict=True))
                seed = by_id[archive_candidates[0][0]]
                try:
                    archive_candidates = sorted(archive_candidates, key=lambda item: math.dist(seed, by_id[item[0]]))
                except (TypeError, ValueError):
                    pass
            archived_count = self._archive_hot_memories(archive_candidates, cortex, should_interrupt=should_interrupt)

        if verbose:
            print(
                f"[Memory Restructure] Complete | Deleted: {len(ids_to_delete)}, Archived: {archived_count}"
            )

        # 새 단서 없는 Cold 재압축은 하지 않습니다. 회복은 실제 쉰 시간에서 발생하며,
        # 기억을 만들고 지우는 일을 피로 회복 보상으로 삼지 않습니다.
        if self.trace is not None:
            self.trace("digest_scan", {"hot_count": hot_count, "scanned": len(ids),
                                        "archive_candidates": [item[0] for item in archive_candidates],
                                        "deleted": len(ids_to_delete), "archived": archived_count})
        return len(ids_to_delete) + archived_count

    def _recent_review_evidence(self, interrupted: Callable[[], bool]) -> list[tuple[str, str, str, Any]]:
        """이번 실행의 직접 경험을 우선하고 재시작 뒤에는 제한된 표본만 살핍니다."""
        recent = {}
        for collection in (self.hot_storage, self.cold_storage):
            if interrupted():
                break
            total = self._chroma_call(collection.count)
            if not total:
                continue
            # get의 반환 순서가 시간순이라고 가정하지 않습니다.
            if self._recent_experience_ids:
                rows = self._chroma_call(lambda: collection.get(
                    ids=self._recent_experience_ids, include=["documents", "metadatas", "embeddings"],
                ))
            else:
                rows = self._chroma_call(lambda: collection.get(
                    offset=random.randint(0, max(0, total - self.ARCHIVE_CHUNK_SIZE)),
                    limit=min(total, self.ARCHIVE_CHUNK_SIZE),
                    include=["documents", "metadatas", "embeddings"],
                ))
            ids = rows.get("ids") or []
            if self.body_state is not None:
                self.body_state.on_memory_read(len(ids), effort=self.RESTRUCTURE_SCAN_READ_EFFORT)
            vectors = rows.get("embeddings")
            if vectors is None:
                continue
            for key, document, meta, vector in zip(ids, rows["documents"], rows["metadatas"], vectors, strict=True):
                meta = meta or {}
                if not self._reviewable(document, meta) or meta.get("kind") == "consolidated":
                    continue
                period = self._record_period(document, meta)
                if period:
                    recent[key] = (period[1], key, document, vector)
        if not interrupted():
            # 이미 망각되거나 요약으로 대체된 사건은 이번 실행의 단서 목록에서도 제외합니다.
            self._recent_experience_ids = [key for key in self._recent_experience_ids if key in recent]
        return list(recent.values())

    def review_cold_memory(
        self, cortex: Any, perspective: str, *, should_interrupt: Callable[[], bool] | None = None,
    ) -> dict[str, str | None]:
        """원래 장기기억은 보존하고, 현재 관점에서 떠올릴 표현 하나만 갱신합니다."""
        interrupted = should_interrupt or (lambda: False)
        if interrupted():
            return {"status": "interrupted"}
        count = self.pending_cold_count()
        if not count:
            return {"status": "empty"}

        recent = self._recent_review_evidence(interrupted)
        if interrupted():
            return {"status": "interrupted"}
        target = None
        evidence = None
        if recent:
            # 마지막 사건 하나가 다른 경험의 재활성화 기회를 계속 독점하지 않게 합니다.
            fresh = random.choice(recent)
            stamp, key, _, vector = fresh
            rows = self._chroma_call(lambda: self.cold_storage.query(
                query_embeddings=[list(map(float, vector))], n_results=min(count, self.ARCHIVE_CHUNK_SIZE),
                include=["documents", "metadatas", "distances"],
            ))
            ids = (rows.get("ids") or [[]])[0]
            if self.body_state is not None:
                self.body_state.on_memory_read(len(ids), effort=self.RESTRUCTURE_SCAN_READ_EFFORT)
            for old_id, document, meta, distance in zip(
                ids, rows["documents"][0], rows["metadatas"][0], rows["distances"][0], strict=True,
            ):
                meta = meta or {}
                if not self._reviewable(document, meta) or old_id == key or key in self._source_ids(meta):
                    continue
                similarity = 1.0 / (1.0 + max(0.0, BodyState.coerce_float(distance, 1.0)))
                if similarity < self.RETRIEVAL_MIN_SIMILARITY:
                    continue
                period = self._record_period(document, meta)
                earlier = period[1] if period else str(meta.get("time") or "")
                if not earlier or max(earlier, str(meta.get("reviewed_through") or "")) >= stamp:
                    continue
                target, evidence = (old_id, document, meta), fresh
                break

        if interrupted():
            return {"status": "interrupted"}
        if target is None:
            # 새 단서가 없다면 오래된 기억을 처음 한 번 정리할 기회를 줍니다.
            rows = self._chroma_call(lambda: self.cold_storage.get(
                offset=random.randint(0, max(0, count - self.ARCHIVE_CHUNK_SIZE)),
                limit=min(count, self.ARCHIVE_CHUNK_SIZE),
                include=["documents", "metadatas"],
            ))
            ids = rows.get("ids") or []
            if self.body_state is not None:
                self.body_state.on_memory_read(len(ids), effort=self.RESTRUCTURE_SCAN_READ_EFFORT)
            candidates = [
                (key, document, meta or {})
                for key, document, meta in zip(ids, rows["documents"], rows["metadatas"], strict=True)
                if self._reviewable(document, meta or {}) and not (meta or {}).get("reviewed_at")
            ]
            target = random.choice(candidates) if candidates else None
        if interrupted():
            return {"status": "interrupted"}
        if target is None:
            return {"status": "empty"}

        key, document, meta = target
        prior = str(meta.get("review_text") or "")
        previous = f"\nPrevious interpretation (not new evidence): {prior}" if prior else ""
        # 이전 해석은 새 근거가 아닙니다. 원래 기록과 새 경험을 함께 읽고, 잘린 곳을 표시합니다.
        budget = (self.CONSOLIDATED_PREVIEW_CHARS - len(previous) - 280) // (2 if evidence else 1)
        if budget < 8:
            return {"status": "failed"}
        # 단일 사건의 기록일은 본문 밖에 있다. 요약은 본문에 원래 기간이 있고 생성일은 별개다.
        period = self._record_period(document, meta)
        date = f", recorded {period[0]}" if period and meta.get("kind") != "consolidated" else ""
        text = f"Earlier memory (original retained{date}):\n{excerpt(document, budget, marker=' … ')}"
        evidence_id = evidence_excerpt = ""
        if evidence:
            stamp, evidence_id, fresh_document, _ = evidence
            evidence_excerpt = excerpt(fresh_document, budget, marker=" … ")
            text += f"\nLater experience ({stamp}):\n{evidence_excerpt}"
        text += previous
        if interrupted():
            return {"status": "interrupted"}
        if len(text) > self.CONSOLIDATED_PREVIEW_CHARS:
            return {"status": "failed"}
        revised = cortex.compress_memories(
            text, fallback_text=document, review_perspective=perspective,
            max_chars=self.COLD_REVIEW_CHARS,
        ).strip()
        if interrupted():
            return {"status": "interrupted"}
        if self._is_empty_memory(revised) or len(revised) > self.COLD_REVIEW_CHARS:
            return {"status": "failed"}
        # UNCHANGED는 기존 회상을 유지한다는 뜻입니다. 원래 기록으로 되돌아가는 선택과는 다릅니다.
        if revised == "USE_ORIGINAL" or revised == document.strip():
            revised = ""
        elif revised == "UNCHANGED" or (not evidence and len(revised) >= len(document)):
            revised = prior
        unchanged = revised == prior
        update = {"reviewed_at": datetime.now().strftime("%Y%m%d_%H%M%S_%f")}
        if evidence:
            update["reviewed_through"] = stamp
        if not unchanged:
            update["review_text"] = revised
            update["review_evidence_id"] = evidence_id if revised else ""
            # HOT이 나중에 정리되더라도 이번 해석에 실제로 제시한 새 단서를 확인할 수 있습니다.
            update["review_evidence_excerpt"] = evidence_excerpt if revised else ""
        # 원문, 원래 벡터, 감정 각인 수치 및 출처는 변경하지 않습니다.
        merged_metadata = dict(meta, **update)
        self._chroma_call(lambda: self.cold_storage.update(ids=[key], metadatas=[merged_metadata]))
        saved = self._chroma_call(lambda: self.cold_storage.get(ids=[key], include=["metadatas"]))
        if saved["ids"] != [key] or any(
            saved["metadatas"][0].get(name) != value for name, value in merged_metadata.items()
        ):
            raise RuntimeError("Could not confirm archived recollection update.")
        # 화면과 실행 기록 모두 실제로 저장된 표현과 근거를 사용한다.
        return {
            "status": "unchanged" if unchanged else "changed", "id": key,
            "previous": prior, "review": revised, "evidence_id": evidence_id or None,
            "review_evidence_id": merged_metadata.get("review_evidence_id") or None,
            "original_text": document, "original_time": str(meta.get("time") or ""),
            "original_excerpt": excerpt(" ".join(part for part, _ in episode_parts(document)[:3] if part.strip()), 260),
            "evidence_excerpt": evidence_excerpt, "evidence_time": stamp if evidence else None,
            "evidence_summary": excerpt(" ".join(part for part, _ in episode_parts(evidence_excerpt)[:3] if part.strip()), 260),
            "review_evidence_excerpt": merged_metadata.get("review_evidence_excerpt") or "",
            "review_input": text,
        }

    def _reviewable(self, document: str, metadata: dict) -> bool:
        return bool(
            isinstance(document, str) and document and not self._is_empty_memory(document)
            and not metadata.get("move_pending")
            and self._memory_source(document, metadata) == "experience"
        )

    @classmethod
    def _recall_text(cls, document: str, metadata: dict, *, view: RecallView) -> str:
        reviewed = str(metadata.get("review_text") or "").strip()
        if not reviewed or view == "original":
            return document
        label = "Current recollection (interpretation, not another observation)"
        evidence_id = str(metadata.get("review_evidence_id") or "")
        evidence = f"\nLater experience ID: {evidence_id}" if evidence_id else ""
        current = f"{label}: {reviewed}{evidence}"
        if view == "current":
            return current
        # 다시 물었을 때 정정이 사라지지 않게 하고, 같은 사건을 두 근거로 세지 않습니다.
        prefix = current + "\nEarlier record of the same memory: "
        available = cls.MAX_MEMORY_CONTENT_CHARS - len(prefix)
        return prefix + excerpt(without_prediction(document), available, marker=" [Excerpt truncated] ")

    def _render_memory(self, doc_id: str, document: str, metadata: dict, label: str, *, view: RecallView) -> RetrievedMemory:
        timestamp = metadata.get("time", "unknown")
        kind = str(metadata.get("kind", "episode")).lower()
        arousal = self._read_metadata_number(metadata, "arousal", 0.0)
        importance = "CRITICAL" if arousal > 0.6 else "SIGNIFICANT" if arousal > 0.3 else "NORMAL"
        source = self._memory_source(document, metadata)
        source_label = "dream hypothesis, not observed" if source == "dream" else source
        recalled = self._recall_text(document, metadata, view=view)
        excerpt = recalled[:self.MAX_MEMORY_CONTENT_CHARS]
        if len(recalled) > len(excerpt):
            excerpt += " [Excerpt truncated]"
        text = (
            f"[Memory ID: {doc_id}] "
            f"[{label}/{kind}: {'summarized ' if kind == 'consolidated' else ''}{timestamp}] "
            f"(Source: {source_label}, Recency: {self._parse_time_ago(timestamp)}, Importance: {importance}, "
            f"Arousal: {arousal:.2f}, {self._format_body_trace(metadata)}) {excerpt}"
        )
        if len(text) > self.MAX_RETRIEVED_MEMORY_CHARS:
            text = text[:self.MAX_RETRIEVED_MEMORY_CHARS - 20] + " [Excerpt truncated]"
        return RetrievedMemory(
            doc_id, text, "hot" if label == "VIVID" else "cold",
            metadata.get("embedding_mode", ""), metadata.get("embedding_chunks"),
        )

    def _retrieve_by_id(self, doc_id: str) -> MemoryRetrieval:
        errors = []
        for collection, label in ((self.hot_storage, "VIVID"), (self.cold_storage, "DISTANT")):
            try:
                rows = self._chroma_call(lambda: collection.get(ids=[doc_id], include=["documents", "metadatas"]))
                if not rows["ids"]:
                    continue
                document = remove_forbidden_han(rows["documents"][0]).strip()
                if self._is_empty_memory(document):
                    continue
                metadata = rows["metadatas"][0] or {}
                item = self._render_memory(doc_id, document, metadata, label, view="original")
                if self.body_state is not None:
                    self.body_state.on_memory_read(1)
                if self.trace is not None:
                    self.trace("memory_retrieval", {"query": doc_id, "detail": True, "selected": [doc_id], "errors": errors})
                return MemoryRetrieval([item], errors, str(metadata.get("review_text") or "").strip())
            except Exception as error:
                errors.append(f"{label}: {error}"[:240])
        return MemoryRetrieval(errors=errors)

    def _parse_time_ago(self, ts_str: str) -> str:
        """타임스탬프 문자열을 계산하여 최신성(Recency) 인지용 거리 문자열로 변환합니다."""
        if not ts_str or not isinstance(ts_str, str) or ts_str in ("unknown", "N/A"):
            return "sometime ago"

        try:
            parts = ts_str.split('_')
            if len(parts) < 2 or len(parts[0]) != 8 or len(parts[1]) != 6:
                return "sometime ago"
            dt = datetime.strptime(parts[0] + '_' + parts[1], "%Y%m%d_%H%M%S")
            diff = datetime.now() - dt

            if diff.days > 0:
                return f"{diff.days} days ago"
            hours = diff.seconds // 3600
            if hours > 0:
                return f"{hours} hours ago"
            minutes = diff.seconds // 60
            if minutes > 0:
                return f"{minutes} mins ago"
            return "just now"
        except Exception as error:
            print(f"[System] memory / _parse_time_ago failed : {error}")
            return "sometime ago"

    def _query_collection(
        self,
        collection: Any,
        query_embedding: list[float],
        label: str,
        current_arousal: float = 0.0,
        current_mood: float = 0.0,
        *,
        detail: bool = False,
    ) -> list[_MemoryCandidate]:
        collection_count = self._chroma_call(collection.count)
        if collection_count == 0:
            return []

        fetch_count = min(self.CANDIDATES_PER_TIER, collection_count)

        query_results = self._chroma_call(
            lambda: collection.query(
                query_embeddings=[query_embedding],
                n_results=fetch_count,
                include=["documents", "metadatas", "distances"],
            ),
        )
        ids = query_results.get("ids") or [[]]
        documents = query_results.get("documents") or [[]]
        metadatas = query_results.get("metadatas") or [[]]
        distances = query_results.get("distances") or [[]]
        if not (len(ids[0]) == len(documents[0]) == len(metadatas[0]) == len(distances[0])):
            raise ValueError("Memory lookup returned incomplete records.")

        memories: list[_MemoryCandidate] = []
        diagnostics = []
        for doc_id, document, metadata, distance in zip(ids[0], documents[0], metadatas[0], distances[0]):
            clean_document = remove_forbidden_han(document).strip()
            if self._is_empty_memory(clean_document):
                continue

            timestamp = metadata.get("time", "unknown") if metadata else "unknown"
            kind = str(metadata.get("kind", "episode")).lower() if metadata else "episode"
            arousal = self._read_metadata_number(metadata, "arousal", 0.0) if metadata else 0.0
            surprise = self._read_metadata_number(metadata, "surprise", 0.0) if metadata else 0.0
            valence = self._read_metadata_number(metadata, "valence", 0.0) if metadata else 0.0

            # Chroma distance는 낮을수록 가깝기 때문에 0~1에 가까운 유사도 점수로 바꿉니다.
            # TODO : Personality Drift 구현의 시작점?
            # 가끔 감정적으로 연상되는 기억이 튀어나옴 → 좋음. 개성/선호/상태 반영.
            # 그런데 계속 관련 없는 기억이 답변을 오염함 → 나쁨. retrieval 스케일 조정 필요 (지나친 딴소리)
            # 혹은, 특정 threat/reward가 거의 항상 튀어나옴 → kind/arousal 가중치 과함 (지나친 과민 반응)
            similarity_score = 1.0 / (1.0 + max(0.0, BodyState.coerce_float(distance, 1.0)))
            mood_resonance = max(0.0, current_mood * valence)
            arousal_resonance = 1.0 - min(1.0, abs(current_arousal - arousal))
            affective_score = (
                    self.RETRIEVAL_SIMILARITY_WEIGHT * similarity_score
                    + self.RETRIEVAL_AROUSAL_WEIGHT * arousal
                    + self.RETRIEVAL_SURPRISE_WEIGHT * surprise
                    + self.RETRIEVAL_VALENCE_WEIGHT * abs(valence)
                    + self.RETRIEVAL_MOOD_RESONANCE_WEIGHT * mood_resonance
                    + self.RETRIEVAL_AROUSAL_RESONANCE_WEIGHT * arousal_resonance
                    + self.KIND_RETRIEVAL_BONUS.get(kind, 0.0)
            )

            accepted = similarity_score >= self.RETRIEVAL_MIN_SIMILARITY
            if self.trace is not None:
                diagnostics.append({
                    "id": doc_id, "similarity": similarity_score, "score": affective_score, "accepted": accepted,
                    "embedding_mode": (metadata or {}).get("embedding_mode"),
                    "embedding_chunks": (metadata or {}).get("embedding_chunks"),
                })
            if not accepted:
                continue
            metadata = metadata or {}
            source = self._memory_source(clean_document, metadata)
            roots = set(
                (self._source_ids(metadata) or [doc_id])
                if source == "experience" and kind == "consolidated" else [doc_id]
            )
            if metadata.get("review_text") and metadata.get("review_evidence_id"):
                roots.add(str(metadata["review_evidence_id"]))
            memory = self._render_memory(doc_id, clean_document, metadata, label, view="compare" if detail else "current")
            memories.append(_MemoryCandidate(affective_score, memory, frozenset(roots)))

        memories.sort(key=lambda item: item.score, reverse=True)
        if self.trace is not None:
            self.trace("memory_candidates", {"tier": label, "candidates": diagnostics})
        # 두 저장소에서 얻은 후보는 전체 읽기 한도 안에서 함께 비교합니다.
        return memories

    def _archive_hot_memories(
            self,
            archive_candidates: list[tuple[str, str, dict]],
            cortex: Any,
            *,
            should_interrupt: Callable[[], bool] | None = None,
    ) -> int:
        chunk: list[tuple[str, str, dict]] = []
        source = ""
        input_chars = 0
        # 한 기회에는 한 묶음만 처리합니다. 꿈을 직접 경험과 섞거나, 문맥 한도에서
        # 잘려 모델이 읽지도 않은 원본까지 삭제하지 않도록 출처·길이를 먼저 맞춥니다.
        for candidate_id, document, metadata in archive_candidates:
            # 뜻을 보존해 옮길 수 없는 기록은 원래 자리에 두고 다른 후보부터 보관합니다.
            clean_document = repair_forbidden_han_leaks(document).strip()
            metadata = metadata or {}
            if has_forbidden_han(clean_document) or self._is_empty_memory(clean_document):
                continue
            candidate_source = self._memory_source(clean_document, metadata)
            if chunk and candidate_source != source:
                continue
            fragment_chars = len(self._consolidation_fragment(clean_document, metadata)) + bool(chunk)
            if chunk and input_chars + fragment_chars > self.CONSOLIDATED_PREVIEW_CHARS:
                continue
            chunk.append((candidate_id, clean_document, metadata))
            source = candidate_source
            input_chars += fragment_chars
            if len(chunk) >= self.ARCHIVE_CHUNK_SIZE:
                break

        if not chunk:
            return 0
        ids = [candidate[0] for candidate in chunk]
        documents = [candidate[1] for candidate in chunk]
        metadatas = [candidate[2] for candidate in chunk]
        if len(chunk) == 1:
            # 긴 원본 하나도 자르지 않고 옮깁니다. 압축할 상대가 없으면 모델 호출이 필요 없습니다.
            cold_ids, cold_documents, cold_metadatas = ids, documents, metadatas
        else:
            document, metadata, doc_id = self._consolidate_memories(documents, metadatas, cortex, source_ids=ids)
            if not document:
                print(f"[System] Memory consolidation made no progress; preserved {len(ids)} hot memories.")
                return 0
            cold_ids, cold_documents, cold_metadatas = [doc_id], [document], [metadata]

        # 압축과 임베딩을 기다리던 중에도 입력이 올 수 있다. 보관을 시작하기 전까지만
        # 멈춘다. 이미 저장한 묶음은 이동을 마쳐 같은 원문을 다시 압축하지 않는다.
        if should_interrupt and should_interrupt():
            return 0
        prepared = [search_input(self.encoder, document) for document in cold_documents]
        if any(not item.view.strip() for item in prepared):
            return 0  # 원문은 그대로 둡니다.
        embeddings = encode_search_inputs(self.encoder, prepared)
        if should_interrupt and should_interrupt():
            return 0
        # 삭제 대상은 이번에 옮긴 원문 ID다. 꿈의 근거 등 계보(source_ids)는 삭제에 쓰지 않는다.
        cold_metadatas[0] = dict(cold_metadatas[0], move_pending=True, move_ids=json.dumps(ids),
                                 **prepared[0].metadata())
        self._chroma_call(
            lambda: self.cold_storage.upsert(
                ids=cold_ids,
                documents=cold_documents,
                embeddings=embeddings,
                metadatas=cold_metadatas,
            )
        )
        self._finish_archive(cold_ids[0], ids)
        if self.trace is not None:
            self.trace("memory_archived", {"id": cold_ids[0], "source_ids": ids,
                                           **prepared[0].metadata()})
        return len(ids)

    def _finish_archive(self, archive_id: str, ids: list[str]) -> None:
        if not isinstance(ids, list) or not ids or not all(isinstance(key, str) and key for key in ids):
            raise ValueError("Invalid archive IDs. Original memories retained.")
        if archive_id != self._archive_id(ids):
            raise ValueError("Archive and original IDs disagree. Original memories retained.")
        self._chroma_call(lambda: self.hot_storage.delete(ids=ids))
        self._mark_archived(archive_id)

    def _mark_archived(self, archive_id: str) -> None:
        self._chroma_call(
            lambda: self.cold_storage.update(ids=[archive_id], metadatas=[{"move_pending": False, "move_ids": ""}])
        )

    @staticmethod
    def _archive_id(ids: list[str]) -> str:
        if len(ids) == 1:
            return ids[0]
        source_hash = hashlib.sha256("|".join(sorted(ids)).encode("utf-8")).hexdigest()[:20]
        return f"mem_consolidated_{source_hash}"

    @classmethod
    def _record_period(cls, document: str, metadata: dict) -> tuple[str, str] | None:
        # 요약을 만든 시각과 원래 경험의 기간은 다릅니다.
        timestamp = r"\d{8}_\d{6}(?:_\d+)?"
        if metadata.get("kind") == "consolidated":
            match = re.match(
                rf"^(?:{re.escape(cls.DREAM_SOURCE_LABEL)}\s*)?(?:\[CONSOLIDATED\]\s*)?"
                rf"\[records: ({timestamp}) to ({timestamp})\]", document.strip(),
            )
            return (match[1], match[2]) if match and match[1] <= match[2] else None
        recorded = str(metadata.get("time") or "")
        return (recorded, recorded) if re.fullmatch(timestamp, recorded) else None

    def _consolidation_fragment(self, document: str, metadata: dict) -> str:
        source = self._memory_source(document, metadata)
        return (
            f"[recorded={metadata.get('time') or 'unknown'}, source={source}, kind={metadata.get('kind', 'episode')}, "
            f"arousal={self._read_metadata_number(metadata, 'arousal'):.2f}, "
            f"surprise={self._read_metadata_number(metadata, 'surprise'):.2f}, "
            f"valence={self._read_metadata_number(metadata, 'valence'):.2f}, "
            f"{self._format_body_trace(metadata)}] {document}"
        )

    def _consolidate_memories(
            self,
            documents: list[str],
            metadatas: list[dict],
            cortex: Any,
            *,
            source_ids: list[str],
    ) -> tuple[str, dict, str]:
        scored_fragments: list[tuple[float, str, str, dict]] = []
        if not documents or len(documents) != len(metadatas) or len(documents) != len(source_ids):
            return "", {}, ""

        for document, metadata in zip(documents, metadatas, strict=True):
            metadata = metadata or {}
            clean_document = repair_forbidden_han_leaks(
                document.replace("[EPISODE]", "")
                .replace("[TRAUMA]", "")
                .replace("[CONSOLIDATED]", "")
                .strip()
            )
            if has_forbidden_han(clean_document) or self._is_empty_memory(clean_document):
                return "", {}, ""  # 모델이 읽지 못한 원본까지 대체하지 않습니다.

            kind = str(metadata.get("kind", "episode")).lower()
            arousal = self._read_metadata_number(metadata, "arousal", 0.0)
            surprise = self._read_metadata_number(metadata, "surprise", 0.0)
            valence = self._read_metadata_number(metadata, "valence", 0.0)

            priority_score = (
                    0.50 * arousal
                    + 0.70 * surprise
                    + 0.35 * abs(valence)
                    + self.KIND_CONSOLIDATION_BONUS.get(kind, 0.0)
            )

            model_fragment = self._consolidation_fragment(clean_document, metadata)

            scored_fragments.append((priority_score, model_fragment, clean_document, metadata))

        scored_fragments.sort(key=lambda item: item[0], reverse=True)

        model_input = " ".join(fragment for _, fragment, _, _ in scored_fragments).strip()
        fallback_text = " ".join(document for _, _, document, _ in scored_fragments).strip()
        if not model_input or len(model_input) > self.CONSOLIDATED_PREVIEW_CHARS:
            return "", {}, ""

        compressed_text = cortex.compress_memories(
            model_input,
            fallback_text=fallback_text,
        ).strip()

        if self._is_empty_memory(compressed_text):
            return "", {}, ""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        # 검색이나 회상 때 요약을 만든 날과 원래 사건을 기록한 기간을 구별한다.
        periods = [self._record_period(doc, meta or {}) for doc, meta in zip(documents, metadatas, strict=True)]
        known_periods = [item for item in periods if item is not None]
        # 날짜를 알 수 없는 오래된 요약은 생성일을 경험일로 둔갑시키지 않습니다.
        period = (
            f" [records: {min(item[0] for item in known_periods)} to {max(item[1] for item in known_periods)}]"
            if known_periods and len(known_periods) == len(documents) else ""
        )
        consolidated_document = f"[CONSOLIDATED]{period} {compressed_text}"
        source = self._memory_source(documents[0], metadatas[0])
        if source == "dream":
            consolidated_document = f"{self.DREAM_SOURCE_LABEL} {consolidated_document}"
        if len(consolidated_document) > self.MAX_MEMORY_CONTENT_CHARS:
            return "", {}, ""

        divisor = max(1, len(metadatas))
        average_arousal = sum(self._read_metadata_number(m, "arousal", 0.0) for m in metadatas) / divisor
        average_valence = sum(self._read_metadata_number(m, "valence", 0.0) for m in metadatas) / divisor
        average_surprise = sum(self._read_metadata_number(m, "surprise", 0.0) for m in metadatas) / divisor
        average_body_arousal = sum(self._estimate_body_arousal(m) for m in metadatas) / divisor
        body_fatigue_values = [
            self._read_metadata_number(m, "body_fatigue", 0.0)
            for m in metadatas
            if m and "body_fatigue" in m
        ]
        body_pressure_values = [
            self._read_metadata_number(
                m,
                "body_sleep_pressure",
                self._read_metadata_number(m, "body_fatigue", 0.0) - self._estimate_body_arousal(m),
            )
            for m in metadatas
            if m and "body_fatigue" in m
        ]

        last_metadata = metadatas[-1] if metadatas and isinstance(metadatas[-1], dict) else {}
        consolidated_metadata = {
            "emotion": last_metadata.get("emotion", ""),
            "arousal": float(average_arousal),
            "valence": float(average_valence),
            "surprise": float(average_surprise),
            "kind": "consolidated",
            "time": timestamp,
            "body_arousal": float(average_body_arousal),
            "source": source,
            "source_ids": json.dumps(
                list(dict.fromkeys(
                    original_id
                    for source_id, metadata in zip(source_ids, metadatas)
                    for original_id in (self._source_ids(metadata) or [source_id])
                )),
                ensure_ascii=False,
            ),
        }
        if body_fatigue_values:
            consolidated_metadata.update({
                "body_fatigue": float(sum(body_fatigue_values) / len(body_fatigue_values)),
                "body_sleep_pressure": float(sum(body_pressure_values) / len(body_pressure_values)),
                "body_asleep": any(BodyState.coerce_bool(m.get("body_asleep", False)) for m in metadatas if isinstance(m, dict)),
            })

        return consolidated_document, consolidated_metadata, self._archive_id(source_ids)

    def _sample_document(self, collection: Any) -> str:
        collection_count = self._chroma_call(collection.count, fallback=0)
        if collection_count == 0:
            return ""

        offset = random.randint(0, collection_count - 1)
        result = self._chroma_call(
            lambda: collection.get(limit=1, offset=offset, include=["documents", "metadatas"]),
            fallback={},
        )
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if not documents:
            return ""
        document = documents[0]
        if self._memory_source(document, metadatas[0] if metadatas else {}) == "dream":
            return f"{self.DREAM_SOURCE_LABEL} {document}"
        return document

    def _recent_collection_items(self, collection: Any, limit: int, label: str) -> list[tuple[str, str]]:
        collection_count = self._chroma_call(collection.count, fallback=0)
        if collection_count == 0:
            return []

        scan_limit = min(collection_count, max(limit * 4, limit), self.RECENT_MEMORY_SCAN_LIMIT)
        offset = max(collection_count - scan_limit, 0)
        data = self._chroma_call(
            lambda: collection.get(limit=scan_limit, offset=offset, include=["documents", "metadatas"]),
            fallback={},
        )
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        items = []
        for document, metadata in zip(documents, metadatas):
            metadata = metadata or {}
            clean_document = remove_forbidden_han(document).strip()
            if self._is_empty_memory(clean_document):
                continue
            timestamp = metadata.get("time", "unknown") if metadata else "unknown"
            arousal = self._read_metadata_number(metadata, "arousal", 0.0)
            body_trace = self._format_body_trace(metadata)
            source = self._memory_source(clean_document, metadata)
            source_label = "dream hypothesis, not observed" if source == "dream" else source
            items.append((
                timestamp,
                f"{timestamp} [{label}] Source={source_label}, ARO={arousal:.2f} {body_trace} {excerpt(clean_document, 400)}",
            ))
        return items

    @staticmethod
    def _memory_source(document: str, metadata: dict | None) -> str:
        # 새 사건의 출처가 우선입니다. 꿈을 교정하는 실제 대화에 '[Dream]'이라는
        # 인용이 있어도 꿈으로 바꾸지 않고, 출처가 없는 옛 기록만 본문 표지를 참고합니다.
        source = str((metadata or {}).get("source", "") or "").lower()
        if source:
            return source
        return "dream" if "[dream" in document.lower() else "experience"

    @staticmethod
    def _source_ids(metadata: dict) -> list[str]:
        try:
            values = json.loads(metadata.get("source_ids", "[]"))
        except (TypeError, ValueError):
            return []
        return [value for value in values if isinstance(value, str) and value] if isinstance(values, list) else []

    @staticmethod
    def _read_metadata_number(metadata: dict | None, key: str, fallback: float = 0.0) -> float:
        if not metadata:
            return fallback
        return BodyState.coerce_float(metadata.get(key, fallback), fallback)

    @classmethod
    def _estimate_body_arousal(cls, metadata: dict | None) -> float:
        if not metadata:
            return 0.0
        if "body_arousal" in metadata:
            return cls._read_metadata_number(metadata, "body_arousal", 0.0)
        return BodyState.estimate_arousal(
            arousal=cls._read_metadata_number(metadata, "arousal", 0.0),
            valence=cls._read_metadata_number(metadata, "valence", 0.0),
            surprise=cls._read_metadata_number(metadata, "surprise", 0.0),
        )

    @classmethod
    def _format_body_trace(cls, metadata: dict | None) -> str:
        if not metadata:
            return "Body: ARO≈0.00, FAT=n/a, PRESS=n/a"
        body_arousal = cls._estimate_body_arousal(metadata)
        if "body_fatigue" not in metadata:
            return f"Body: ARO≈{body_arousal:.2f}, FAT=n/a, PRESS=n/a"
        body_fatigue = cls._read_metadata_number(metadata, "body_fatigue", 0.0)
        body_pressure = cls._read_metadata_number(metadata, "body_sleep_pressure", body_fatigue - body_arousal)
        return f"Body: ARO={body_arousal:.2f}, FAT={body_fatigue:.2f}, PRESS={body_pressure:+.2f}"

    def _embed_text(self, text: str) -> list[float]:
        return encode_search_inputs(self.encoder, [search_input(self.encoder, text, query=True)])[0]

    @classmethod
    def _open_chroma_client(cls, db_path: str) -> Any:
        return cls._retry_chroma(lambda: chromadb.PersistentClient(path=db_path))

    @classmethod
    def _chroma_call(cls, operation: Callable[[], Any], fallback: Any = _NO_CHROMA_FALLBACK) -> Any:
        return cls._retry_chroma(operation, fallback=fallback)

    @classmethod
    def _retry_chroma(cls, operation: Callable[[], Any], fallback: Any = _NO_CHROMA_FALLBACK) -> Any:
        last_error: Exception | None = None
        for attempt in range(cls.CHROMA_RETRY_COUNT):
            try:
                return operation()
            except Exception as error:
                last_error = error
                if attempt < cls.CHROMA_RETRY_COUNT - 1:
                    time.sleep(cls.CHROMA_RETRY_BASE_DELAY * (2 ** attempt))

        if fallback is not _NO_CHROMA_FALLBACK:
            return fallback
        if last_error:
            raise last_error
        raise RuntimeError("ChromaDB operation failed without an exception.")


    @staticmethod
    def _weighted_choice(weighted_documents: list[tuple[str, float]]) -> str:
        total_weight = sum(weight for _, weight in weighted_documents)
        threshold = random.uniform(0.0, total_weight)
        cumulative_weight = 0.0
        for document, weight in weighted_documents:
            cumulative_weight += weight
            if cumulative_weight >= threshold:
                return document
        return weighted_documents[-1][0]

    @staticmethod
    def _is_empty_memory(content: str) -> bool:
        # ‘N/A는 결측’ 같은 교정이나 실제 도구 결과까지 빈 기록으로 지우지 않는다.
        text = re.sub(r"^\[(?:EPISODE|TRAUMA)\]\s*", "", content.strip(), flags=re.IGNORECASE)
        return not text or all(
            re.fullmatch(r"context:\s*n/a|spoke:\s*n/a|ctx:\s*none", part.strip(), re.IGNORECASE)
            for part in text.split("|")
        )
