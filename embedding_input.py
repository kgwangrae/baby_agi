"""사건 검색과 정서 평가에 쓸 입력을 원본에서 만듭니다."""

from __future__ import annotations

from bisect import bisect_right
import math
import os
import re
from typing import Any, NamedTuple

from tools import parse_emotion_prediction, remove_forbidden_han


def embedding_mode(*, emotion: bool = False) -> str:
    if emotion:
        # 사건 검색만 바꾸는 실험에서 정서 입력 방식까지 따라 바뀌지 않게 한다.
        mode = os.getenv("AGI_EMOTION_VIEW", "").strip().lower()
        return mode if mode in {"raw", "compact", "without_retrieved"} else "blend"
    mode = os.getenv("AGI_EMBEDDING_VIEW", "").strip().lower()
    return mode if mode in {"raw", "compact"} else "split"


def token_count(tokenizer: Any, text: str, *, special: bool = True) -> int:
    # 분할 전 원문도 끝까지 세야 합니다. 길이·위치 측정에서만 경고를 끄고 모델 호출은 그대로 둡니다.
    return len(tokenizer.encode(text, add_special_tokens=special, verbose=False))


def _fits(encoder: Any, text: str) -> bool:
    tokenizer = getattr(encoder, "tokenizer", None)
    limit = getattr(encoder, "max_seq_length", None)
    return (
        tokenizer is not None and type(limit) is int
        and token_count(tokenizer, text) <= limit
    )


def _edge(text: str, count: int, tokenizer: Any, offsets: list | None, *, tail: bool = False) -> str:
    if count <= 0:
        return ""
    if offsets:
        start, end = offsets[-count][0], offsets[count - 1][1]
        return (text[start:] if tail else text[:end]).strip()
    # 느린 토크나이저도 원문에서 발췌합니다. 토큰을 decode해 다시 쓴 문장은 만들지 않습니다.
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        part = text[-mid:] if tail else text[:mid]
        if token_count(tokenizer, part, special=False) <= count:
            lo = mid
        else:
            hi = mid - 1
    return (text[-lo:] if tail else text[:lo]).strip() if lo else ""


def compact_parts(encoder: Any, parts: list[tuple[str, int]]) -> str:
    """실제 토크나이저의 한도 안에서 원문 구간을 발췌합니다."""
    fields = [(text.strip(), weight) for text, weight in parts if text.strip() and weight > 0]
    joined = "\n".join(text for text, _ in fields)
    tokenizer = getattr(encoder, "tokenizer", None)
    limit = getattr(encoder, "max_seq_length", None)
    if tokenizer is None or type(limit) is not int or limit < 8:
        return joined
    if token_count(tokenizer, joined) <= limit:
        return joined

    lengths = [token_count(tokenizer, text, special=False) for text, _ in fields]
    offsets = [None] * len(fields)
    if getattr(tokenizer, "is_fast", False):
        for i, (text, _) in enumerate(fields):
            spans = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
            if len(spans) == lengths[i] and all(start < end for start, end in spans):
                offsets[i] = spans
    special = tokenizer.num_special_tokens_to_add(pair=False)
    budget = max(0, limit - special)
    amounts = [0] * len(fields)
    # 짧은 단서를 먼저 온전히 보존할 여지를 주고, 남은 자리는 가중치에 따라 배분합니다.
    while budget:
        options = [i for i, length in enumerate(lengths) if amounts[i] < length]
        if not options:
            break
        index = min(options, key=lambda i: (amounts[i] / fields[i][1], i))
        amounts[index] += 1
        budget -= 1

    def render() -> str:
        excerpts = []
        for i, ((text, _), length, count) in enumerate(zip(fields, lengths, amounts, strict=True)):
            if count >= length:
                excerpts.append(text)
            elif count >= 6:
                # 생략 위치를 표시해 서로 떨어진 문구를 하나의 사실처럼 연결하지 않습니다.
                head = (count - 1) * 2 // 3
                tail = count - 1 - head
                excerpts.append(
                    _edge(text, head, tokenizer, offsets[i]) + " … "
                    + _edge(text, tail, tokenizer, offsets[i], tail=True)
                )
            elif count:
                excerpts.append(_edge(text, count, tokenizer, offsets[i]) + " …")
        return "\n".join(excerpts)

    result = render()
    # 원문 일부를 떼면 경계의 토큰화가 달라질 수 있으므로 최종 길이를 다시 확인합니다.
    while any(amounts) and token_count(tokenizer, result) > limit:
        index = max(range(len(amounts)), key=lambda i: amounts[i] / fields[i][1])
        amounts[index] -= 1
        result = render()
    return result


_EVENT = re.compile(
    r"^\[(?:EPISODE|TRAUMA)\] (?:Screen observation|What dad is looking at):\s*(.*?) \| Context:\s*(.*?)"
    r" \| Expect:\s*.*? \| Thought:\s*(.*?) \| Spoke:\s*(.*)$",
    re.DOTALL,
)
_MEMORY_HEADER = re.compile(
    r"^\[Memory ID: [^\]\n]+\]\s+\[(?:VIVID|DISTANT)/[^\]\n]+\]\s+"
    r"\(Source: (?P<source>[^\n)]*?), Recency: [^\n)]*\)\s*"
)
# 자율 회상에서 직접 고른 단서의 출처 표지(main.py, memory.py).
RECALL_SEED_HEADER = re.compile(
    r"^\[(?:Dream|Recall)\] \[Remembered source: (?P<memory_id>[^\]\n]+)\]\s+"
)
_VOLATILE_RECENCY = re.compile(
    r"(?m)^(\[Memory ID: [^\]\n]+\]\s+\[(?:VIVID|DISTANT)/[^\]\n]+\]\s+"
    r"\(Source: [^\n)]*?)Recency: [^,\n)]*,\s*"
)


def stable_emotion_context(memories: str) -> str:
    """검색 결과 헤더의 상대적 경과시간만 제외합니다. 사용자의 발화는 이 함수에 넣지 않습니다."""
    return _VOLATILE_RECENCY.sub(r"\1", memories)


def _field(label: str, content: str) -> str:
    return f"{label}: {content.strip()}" if content.strip() else ""


def episode_parts(document: str) -> list[tuple[str, int]]:
    text = document.strip()
    header = _MEMORY_HEADER.match(text)
    source = ""
    if header:
        source = header["source"]
        text = text[header.end():]
    source_prefix = f"Source: {source}\n" if source and source != "experience" else ""
    # 과거에 중첩 저장된 사건은 어느 부분이 실제 외부 입력인지 확정하지 않습니다.
    match = _EVENT.match(text) if text.count("[EPISODE]") + text.count("[TRAUMA]") == 1 else None
    if not match:
        return [(source_prefix + text, 1)]
    visual, context, thought, rest = match.groups()
    response, _, details = rest.partition(" | Experience:")
    tool = details.partition(" | [TOOL ")[2] if details else response.partition(" | [TOOL ")[2]
    if not details and tool:
        response = response.partition(" | [TOOL ")[0]
    return [
        (source_prefix + _field("Context", context), 5),
        (("[TOOL " + tool) if tool else "", 4),
        (_field("Baby said", response), 3),
        (_field("Baby thought", thought), 2),
        (_field("Screen", visual), 1),
    ]


def without_prediction(memory: str) -> str:
    """원문은 보존하고, 확인 가능한 사건 형식의 과거 예측만 제외합니다."""
    event = re.search(r"\[(?:EPISODE|TRAUMA)\] (?:Screen observation|What dad is looking at):", memory)
    if event is None or memory.count("[EPISODE]") + memory.count("[TRAUMA]") != 1:
        return memory
    prefix = memory[:event.start()]
    if prefix and not (
        RECALL_SEED_HEADER.fullmatch(prefix)
        or re.fullmatch(
            r"\[Memory ID: [^\]\n]+\]\s+\[(?:VIVID|DISTANT)/[^\]\n]+\]\s+"
            r"\(Source: [^\n]*\)\s+", prefix,
        )
    ):
        return memory
    document = memory[event.start():]
    # 인용문·옛 중첩 사건·불완전한 발췌는 어느 값이 메타데이터인지 추측해 고치지 않습니다.
    if any(document.count(label) != 1 for label in (" | Context:", " | Expect:", " | Thought:", " | Spoke:")):
        return memory
    before, _, remaining = document.partition(" | Expect: ")
    prediction, separator, after = remaining.partition(" | Thought: ")
    if not separator or " | Context:" not in before or " | Spoke:" not in after:
        return memory
    # 구형 Expect 한 개의 시점은 버전마다 달라 소급해서 붙이지 않습니다.
    pair = re.fullmatch(
        r"next user input = ([^|]+) \| Before (?:user input|screen observation|tool result #[1-9]\d*) = ([^|]+)",
        prediction,
    )
    for forecast in pair.groups() if pair else (prediction,):
        if pair and forecast == "none":
            continue
        values = re.fullmatch(r"JOY=([^,]+), SAD=([^,]+), ANG=([^,]+)", forecast)
        if values is None or parse_emotion_prediction(dict(zip(("JOY", "SAD", "ANG"), values.groups()))) is None:
            return memory
    return prefix + before + " | Thought: " + after


def memory_view(encoder: Any, document: str) -> str:
    mode = embedding_mode()
    if mode == "raw":
        return document
    if mode == "split":
        return without_prediction(document)
    # 새 사건도 예측을 제외하고 한도에 들어오면 Experience 등 나머지 원문을 그대로 쓴다.
    # 옛 기록의 검색 입력은 유지한다.
    view = without_prediction(document) if " | Expect: next user input = " in document else document
    if _fits(encoder, view):
        return view
    return compact_parts(encoder, episode_parts(document))


def query_view(encoder: Any, query: str) -> str:
    # 사용자가 기억 형식을 인용해 검색해도 저장용 필드로 오인하지 않습니다.
    return compact_parts(encoder, [(query, 1)]) if embedding_mode() == "compact" else query


class SearchInput(NamedTuple):
    view: str
    parts: list[tuple[str, int]]  # 원문 구간과 상대 비중. 여러 구간이면 본문 토큰 수를 씁니다.

    def metadata(self) -> dict[str, str | int]:
        return dict(embedding_mode=embedding_mode(), embedding_view=self.view, embedding_chunks=len(self.parts))


_BOUNDARY = re.compile(r"[.!?](?=\s)|\n| \| ")


def search_input(encoder: Any, text: str, *, query: bool = False) -> SearchInput:
    """토큰 한도에 맞춰 원문 전체를 겹치지 않게 나눕니다. 검색어에도 같은 한도를 씁니다."""
    view = query_view(encoder, text) if query else memory_view(encoder, text)
    tokenizer = getattr(encoder, "tokenizer", None)
    limit = getattr(encoder, "max_seq_length", None)
    if embedding_mode() != "split" or tokenizer is None or type(limit) is not int or _fits(encoder, view):
        return SearchInput(view, [(view, 1)])

    special = tokenizer.num_special_tokens_to_add(pair=False)
    budget = limit - special
    if budget <= 0:
        raise ValueError("임베딩 입력에 본문을 담을 공간이 없습니다.")
    ends = []
    if getattr(tokenizer, "is_fast", False) is True:
        spans = tokenizer(view, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
        ends = [end for _, end in spans]

    parts = []
    start = 0
    while start < len(view):
        # 한도에 가까운 문장·항목 경계를 우선합니다. 구간마다 시작 토큰이 달라질 수 있습니다.
        stop = bisect_right(ends, start) + budget
        end = ends[stop - 1] if stop < len(ends) else len(view)
        if not ends or token_count(tokenizer, view[start:end]) > limit:
            lo = start
            while lo < end:
                mid = (lo + end + 1) // 2
                if token_count(tokenizer, view[start:mid]) <= limit:
                    lo = mid
                else:
                    end = mid - 1
        if end < len(view):
            boundaries = _BOUNDARY.finditer(view, (start + end) // 2, end)
            end = max((boundary.end() for boundary in boundaries), default=end)
        piece = view[start:end]
        count = token_count(tokenizer, piece) - special
        if end <= start or not 0 <= count <= budget:
            raise ValueError("기억을 임베딩 입력 한도 안에서 나눌 수 없습니다.")
        if count:
            parts.append((piece, count))
        start = end
    if not parts:
        raise ValueError("임베딩할 본문이 없습니다.")
    return SearchInput(view, parts)


def _pool_parts(vectors: list[list[float]], parts: list[tuple[str, int]]) -> list[float]:
    if len(parts) == 1:
        return vectors[0]
    # 조각 수와 관계없이 비중의 합은 1입니다. 짧은 끝 조각이 지나치게 큰 비중을 갖지 않게 합니다.
    total = sum(count for _, count in parts)
    weights = [count / total for _, count in parts]
    center = [sum(w * x for w, x in zip(weights, axis, strict=True)) for axis in zip(*vectors, strict=True)]
    # 평균만 쓰면 긴 사건의 벡터가 원점에 가까워져 제곱 거리 비교에서 유리해질 수 있습니다.
    # 사건 벡터 길이의 제곱을 각 조각의 벡터 길이 제곱을 가중평균한 값에 맞춥니다.
    length = math.hypot(*center)
    target = math.sqrt(sum(w * math.hypot(*v) ** 2 for w, v in zip(weights, vectors, strict=True)))
    return [x * target / length for x in center] if length else center


def encode_search_inputs(encoder: Any, inputs: list[SearchInput]) -> list[list[float]]:
    """모든 조각을 한꺼번에 계산하고 사건마다 검색 벡터 하나만 반환합니다."""
    texts = [piece for item in inputs for piece, _ in item.parts]
    if len(texts) == 1:
        return [encoder.encode(texts[0]).tolist()]
    vectors = encoder.encode(texts).tolist()
    if len(vectors) != len(texts):
        raise ValueError("모든 조각의 임베딩을 받지 못했습니다.")
    results = []
    start = 0
    for item in inputs:
        end = start + len(item.parts)
        results.append(_pool_parts(vectors[start:end], item.parts))
        start = end
    return results


def emotion_view(
    encoder: Any, raw: str, *, user: str, observation: str, stimulus: str,
    visual: str, thought: str, memories: str,
) -> str:
    # 단순한 현재 자극은 기존 정서 기억과 같은 표현으로 비교합니다.
    if embedding_mode(emotion=True) == "raw" or (not memories.strip() and _fits(encoder, raw)):
        return raw
    parts = [
        (user, 6), (_field("Actual observation", observation), 6),
        (_field("Recall", stimulus), 4), (_field("Thought", thought), 4),
        (_field("Screen", visual), 2),
    ]
    # 기억 한 건을 여러 필드로 나누었다고 현재 자극보다 많은 자리를 주지 않습니다.
    for excerpt in re.split(r"(?m)(?=^\[Memory ID: )", memories):
        if excerpt.strip():
            evidence = " ".join(text for text, _ in episode_parts(excerpt)[:3] if text.strip())
            if evidence:
                parts.append((_field("Past memory", evidence), 1))
    return compact_parts(encoder, [(remove_forbidden_han(text), weight) for text, weight in parts])
