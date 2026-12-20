import ast
import json
import math
import operator
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
import unicodedata


# 자기 기록을 읽은 본문은 회상 문맥에만 넣고 실행 결과에는 출처만 남긴다.
SELF_RECORD_READS = frozenset({"read_diary_file", "list_diary_files", "read_note", "search_notes"})


class SafeMathEvaluator(ast.NodeVisitor):
    """Small AST evaluator for deterministic calculator calls."""

    # 큰 float의 크기보다 정수 연산·출력에 필요한 자원을 제한한다.
    MAX_INTEGER_BITS = 4_096
    MAX_FACTORIAL_INPUT = 20
    MAX_COMBINATORIC_INPUT = 1_000

    BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }
    ALLOWED_NAMES = {
        name: value
        for name, value in math.__dict__.items()
        if not name.startswith("__") and (callable(value) or isinstance(value, (int, float)))
    }
    ALLOWED_NAMES.update({"abs": abs, "round": round})

    def visit_Expression(self, node: ast.Expression) -> float:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> float:
        if isinstance(node.value, bool):
            raise ValueError("Boolean values are not allowed.")
        if isinstance(node.value, (int, float)):
            return self._ensure_safe_number(node.value)
        raise ValueError("Only numeric constants are allowed.")

    def visit_Name(self, node: ast.Name) -> object:
        if node.id in self.ALLOWED_NAMES:
            return self._ensure_safe_number(self.ALLOWED_NAMES[node.id])
        raise NameError(f"Unauthorized name: {node.id}")

    def visit_BinOp(self, node: ast.BinOp) -> float:
        operator_type = type(node.op)
        if operator_type not in self.BINARY_OPERATORS:
            raise ValueError(f"Unsupported operator: {operator_type.__name__}")
        left_value = self.visit(node.left)
        right_value = self.visit(node.right)
        if operator_type is ast.Pow:
            self._validate_power(left_value, right_value)
        return self._ensure_safe_number(self.BINARY_OPERATORS[operator_type](left_value, right_value))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float:
        operator_type = type(node.op)
        if operator_type not in self.UNARY_OPERATORS:
            raise ValueError(f"Unsupported operator: {operator_type.__name__}")
        operand = self.visit(node.operand)
        return self._ensure_safe_number(self.UNARY_OPERATORS[operator_type](operand))

    def visit_Call(self, node: ast.Call) -> float:
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed.")
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct math function calls are allowed.")

        function_name = node.func.id
        function = self.ALLOWED_NAMES.get(function_name)
        if not callable(function):
            raise ValueError("Only approved math functions are allowed.")

        arguments = [self.visit(argument) for argument in node.args]
        self._validate_function_call(function_name, arguments)
        if (
            function_name == "round" and len(arguments) == 2
            and all(isinstance(value, int) for value in arguments)
            and -arguments[1] > arguments[0].bit_length()
        ):
            # 이 자리까지 반올림하면 반드시 0이다. 거대한 10의 거듭제곱을 만들지 않는다.
            return 0
        return self._ensure_safe_number(function(*arguments))

    def generic_visit(self, node: ast.AST) -> float:
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    def _validate_function_call(self, function_name: str, arguments: list[float]) -> None:
        if function_name == "factorial" and arguments and arguments[0] > self.MAX_FACTORIAL_INPUT:
            raise ValueError(f"factorial input exceeds the calculation limit of {self.MAX_FACTORIAL_INPUT}.")
        if function_name in {"comb", "perm"} and any(argument > self.MAX_COMBINATORIC_INPUT for argument in arguments):
            raise ValueError(f"{function_name} inputs exceed the calculation limit of {self.MAX_COMBINATORIC_INPUT}.")

    def _validate_power(self, base: int | float, exponent: int | float) -> None:
        # float 거듭제곱은 고정 크기다. 큰 정수 거듭제곱만 계산 전에 예상 크기를 확인한다.
        if isinstance(base, int) and isinstance(exponent, int) and exponent >= 0 and abs(base) > 1:
            if exponent > self.MAX_INTEGER_BITS / math.log2(abs(base)):
                raise ValueError(
                    f"Integer power exceeds the calculation limit of {self.MAX_INTEGER_BITS} bits. "
                    "Use a smaller exponent or a floating-point base if an approximate result is sufficient."
                )

    def _ensure_safe_number(self, value: object) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("Calculator result must be numeric.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Calculator result is not finite.")
        if isinstance(value, int) and value.bit_length() > self.MAX_INTEGER_BITS:
            raise ValueError(f"Integer result exceeds the calculation limit of {self.MAX_INTEGER_BITS} bits.")
        return value


def calculate_math(expression: str, *, raise_errors: bool = False) -> str:
    """
    Evaluate a small mathematical expression safely.
    Use this tool when precise calculation is needed.
    """
    try:
        clean_expression = expression.strip()
        if not clean_expression:
            raise ValueError("Expression is empty.")
        if len(clean_expression) > 160:
            raise ValueError("Expression is too long for the safe calculator.")

        parsed_expression = ast.parse(clean_expression, mode="eval")
        if sum(1 for _ in ast.walk(parsed_expression)) > 80:
            raise ValueError("Expression is too complex for the safe calculator.")

        result = SafeMathEvaluator().visit(parsed_expression)
        return str(result)
    except OverflowError as error:
        message = "Floating-point range exceeded. Use a scaled expression."
        if raise_errors:
            raise OverflowError(message) from error
        return f"[Calculator Error] {message}"
    except Exception as error:
        if raise_errors:
            raise
        return f"[Calculator Error] {error}"

FORBIDDEN_HAN_PATTERN = r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF\U0002A700-\U0002B73F\U0002B740-\U0002B81F\U0002B820-\U0002CEAF\U0002CEB0-\U0002EBEF\U00030000-\U0003134F]"
FORBIDDEN_HAN_RE = re.compile(FORBIDDEN_HAN_PATTERN)

# VLM/LLM이 한국어 문장 사이에 아주 짧은 중국어 조각을 흘리는 경우가 있습니다.
# 번역기를 흉내 내지 않고, 실제 로그에서 자주 보인 최소 표현만 보존형 치환합니다.
HAN_LEAK_REPAIR_TERMS = (
    ("当前窗口显示代码文件", "현재 창에 코드 파일이 표시됨"),
    ("开发环境", "개발 환경"),
    ("開発環境", "개발 환경"),
    ("개발环境", "개발 환경"),
    ("代码文件", "코드 파일"),
    ("코드文件", "코드 파일"),
    ("源码", "소스 코드"),
    ("代码", "코드"),
    ("文件", "파일"),
    ("环境", "환경"),
    ("環境", "환경"),
)

CJK_PUNCTUATION_TRANSLATION = str.maketrans({
    # 전각 ASCII만 좁혀 쓴다. 일괄 호환 변환은 17¹과 171, ㎥와 m3를 합친다.
    **{chr(code): chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)},
    "\u3000": " ",
    "。": ".",
    "、": ",",
    "“": "\"",
    "”": "\"",
    "‘": "'",
    "’": "'",
})

def normalize_model_punctuation(text: str) -> str:
    """모델이 흘린 전각 ASCII와 CJK 문장부호를 일반 표기로 정리합니다."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", str(text))
    return normalized.translate(CJK_PUNCTUATION_TRANSLATION)

def has_forbidden_han(text: str) -> bool:
    """중국어/한자 계열 Han 문자를 감지합니다."""
    clean_text = normalize_model_punctuation(text)
    return bool(FORBIDDEN_HAN_RE.search(clean_text))

def repair_forbidden_han_leaks(text: str) -> str:
    """자주 보이는 중국어 모델 누수를 짧은 한국어/영어 표현으로 보존형 치환합니다."""
    clean_text = unicodedata.normalize("NFC", str(text or ""))
    for source, replacement in HAN_LEAK_REPAIR_TERMS:
        clean_text = clean_text.replace(source, replacement)
    return clean_text


def clean_record_text(text: str) -> str:
    """대화와 관찰 기록에서는 이름의 전각 문자, 인용 부호와 들여쓰기를 보존한다."""
    clean = repair_forbidden_han_leaks(text).strip()
    if not FORBIDDEN_HAN_RE.search(clean):
        return clean
    # 지원하지 않는 문자만 들어오면 기존처럼 비워 둔다. ‘1億원’을 ‘1원’으로 전달하지 않는다.
    if not FORBIDDEN_HAN_RE.sub("", clean).strip():
        return ""
    return re.sub(FORBIDDEN_HAN_PATTERN + "+", "[한자 생략]", clean)


def remove_forbidden_han(text: str) -> str:
    clean_text = repair_forbidden_han_leaks(text).translate(CJK_PUNCTUATION_TRANSLATION)
    clean_text = FORBIDDEN_HAN_RE.sub("", clean_text)
    clean_text = re.sub(r"[ \t]{2,}", " ", clean_text)
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text)
    return clean_text.strip()


def excerpt(text: str, limit: int, *, marker: str = " ... ") -> str:
    """끝에 붙은 교정이나 결론도 남기고 생략한 곳을 표시한다."""
    if len(text) <= limit:
        return text
    if limit <= len(marker) + 1:
        return text[:max(0, limit)]
    available = limit - len(marker)
    head = available * 2 // 3
    return text[:head] + marker + text[-(available - head):]


def format_emotion_score(score: float) -> str:
    # 사건 기억과 진단 화면에서 작은 예측이 정확히 0으로 보이지 않게 한다.
    rounded = f"{score:.2f}"
    return f"{score:.3g}" if score and rounded == "0.00" else rounded


def emotion_scores(valence: float, arousal: float) -> dict[str, float]:
    """관찰 직전의 각성으로 정서를 예측과 비교할 세 값으로 옮긴다."""
    return {
        "JOY": max(0.0, valence) * arousal,
        "SAD": max(0.0, -valence) * (1.0 - arousal),
        "ANG": max(0.0, -valence) * arousal,
    }


def parse_emotion_prediction(value: Any) -> dict[str, float] | None:
    """빠진 예측을 0으로 채우면 실제로 보고한 세 값이 모두 0인 경우와 구별할 수 없다."""
    if not isinstance(value, dict):
        return None
    scores = {}
    for key in ("JOY", "SAD", "ANG"):
        raw = value.get(key)
        if isinstance(raw, bool):
            return None
        try:
            score = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if not 0.0 <= score <= 1.0:
            return None
        scores[key] = score
    return scores


def parse_complete_json_object(text: str) -> dict[str, Any] | None:
    """Read a complete tool payload without repairing or rewriting its values."""
    if not isinstance(text, str):
        return None

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON number is not finite.")
        return number

    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON constant: {value}")

    clean_text = text.strip()
    candidates = [clean_text]
    fenced = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", clean_text, re.IGNORECASE | re.S)
    if fenced:
        candidates.append(fenced.group(1))

    for candidate in candidates:
        try:
            loaded = json.loads(
                candidate,
                object_pairs_hook=unique_object,
                parse_float=finite_float,
                parse_constant=reject_constant,
            )
            # JSON은 짝이 끊긴 이모지 이스케이프도 읽는다. 도구를 실행한 뒤 저장이 깨지지 않게 한다.
            if re.search(r"\\u[dD][89a-fA-F]|[\ud800-\udfff]", candidate):
                json.dumps(loaded, ensure_ascii=False).encode("utf-8")
        except (ValueError, RecursionError):
            continue
        return loaded if isinstance(loaded, dict) else None
    return None


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a model-emitted JSON object with light tail repair."""
    clean_text = normalize_model_punctuation(str(text or "").strip())
    if not clean_text:
        return None

    clean_text = re.sub(r"<\|.*?\|>", "", clean_text)
    clean_text = re.sub(r"```(?:json|xml)?", "", clean_text, flags=re.IGNORECASE)
    clean_text = clean_text.replace("```", "").strip()

    candidates = [clean_text]

    start = clean_text.find("{")
    end = clean_text.rfind("}")
    if start != -1:
        if end != -1 and end > start:
            candidates.append(clean_text[start:end + 1])
        candidates.append(_close_json_tail(clean_text[start:]))

    candidates.append(_close_json_tail(clean_text))

    for candidate in dict.fromkeys(candidate for candidate in candidates if candidate):
        loaded = parse_complete_json_object(candidate)
        if loaded is not None:
            return loaded

    return None


def _close_json_tail(text: str) -> str:
    clean_text = re.sub(r",\s*$", "", str(text or "").strip())
    stack: list[str] = []
    in_string = False
    escaped = False

    for character in clean_text:
        if escaped:
            escaped = False
            continue
        if character == "\\" and in_string:
            escaped = True
            continue
        if character == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if character in "[{":
            stack.append(character)
        elif character in "]}":
            if stack and (
                (stack[-1] == "[" and character == "]")
                or (stack[-1] == "{" and character == "}")
            ):
                stack.pop()

    if in_string:
        clean_text += '"'

    closing_pairs = {"[": "]", "{": "}"}
    while stack:
        clean_text += closing_pairs[stack.pop()]

    return clean_text


def runtime_fields(data: dict, file_path: Path) -> tuple[dict, list, dict]:
    """복원 직전과 다음 실행에서 직전 판단·설정 이력·미완료 쓰기를 같은 기준으로 읽는다."""
    last_experience = data.get("last_experience", {})
    if not isinstance(last_experience, dict) or not isinstance(last_experience.get("origin", ""), str):
        raise ValueError(f"{file_path}에서 직전 판단과 활동 종류를 읽을 수 없어요.")
    if last_experience.get("model_read") is False:
        # 중단된 도구 결과는 다음 대화에서 이름과 처리 상태를 다시 읽는다.
        result = last_experience.get("tool_result", {})
        if not isinstance(result, dict) or not all(isinstance(result.get(k, ""), str) for k in ("name", "status")):
            raise ValueError(f"{file_path}에서 직전 도구 결과를 읽을 수 없어요.")

    setting_log = data.get("setting_log", [])
    if not isinstance(setting_log, list) or not all(
        isinstance(row, dict) and isinstance(row.get("time"), str)
        and isinstance(row.get("changes"), dict)
        and all(isinstance(pair, list) and len(pair) == 2 for pair in row["changes"].values())
        for row in setting_log
    ):
        raise ValueError(f"{file_path}에서 실험 설정 변경 내역을 읽을 수 없어요.")

    pending_writes = data.get("pending_writes", {})
    if not isinstance(pending_writes, dict) or not all(isinstance(v, str) for v in pending_writes.values()):
        raise ValueError(f"{file_path}에서 완료하지 못한 쓰기 작업 기록을 읽을 수 없어요.")
    return last_experience, setting_log, pending_writes


def replace_state_file(source: Path, destination: Path) -> None:
    """Replace a completed state file without deleting the previous version first."""
    # Windows에서는 진단 화면의 짧은 읽기 작업과 파일 교체가 충돌할 수 있다.
    # 접근 거부(5)도 이때 발생할 수 있으므로 짧게 재시도하고, 계속 실패하면 오류를 알린다.
    for _ in range(3):
        try:
            source.replace(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(0.1)
    source.replace(destination)


def write_fact(notepad: Any, key: str, value: str) -> tuple[str, str]:
    """Write a deterministic fact through the guarded tool layer."""
    clean_key = str(key if key is not None else "").strip()
    clean_value = str(value if value is not None else "").strip()

    if not clean_key or not clean_value:
        raise ValueError("항목 이름과 내용을 모두 적어 주세요.")

    return notepad.add_fact(clean_key, clean_value)
