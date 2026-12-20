"""Baby가 작성한 파이썬을 매번 새 Monty 작업자에서 실행한다."""

from collections.abc import Callable

from play_files import MAX_TEXT_BYTES
from tools import excerpt


MAX_SUSPENSIONS = 32
SOURCE_LINE = "\nSource line: "
_LIMITS = {
    "max_memory": 8_000_000, "max_feed_duration_secs": 0.5, "max_total_sleep_secs": 0,
    # 작업자가 호스트의 응답을 기다리는 시간은 실행 시간에 포함되지 않는다.
    "max_suspensions": MAX_SUSPENSIONS,
}
_OUTPUT_CHARS = 600
_UNAVAILABLE = ("Cannot load a compatible pydantic-monty module. "
                "Update the baby_agi Conda environment from the project YAML for this OS.")


def _runtime():
    try:
        import pydantic_monty as monty

        errors = monty.MontyError, monty.MontySyntaxError, monty.MontyRuntimeError
        compatible = (callable(monty.Monty) and callable(monty.Monty.checkout)
                      and callable(monty.MontySession.feed_run)
                      and all(issubclass(cls, Exception) for cls in errors))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise PermissionError(_UNAVAILABLE) from error

    if not compatible:
        raise PermissionError(_UNAVAILABLE)
    return monty


def runtime_available() -> bool:
    """실행과 같은 모듈·API 검사만 한다. 작업자를 띄우거나 코드를 실행하지 않는다."""
    try:
        _runtime()
    except PermissionError:
        return False
    return True


def run(code: str, data: str, *, functions: dict[str, Callable]) -> str:
    """호스트 디렉터리를 연결하지 않고, 전달받은 함수만 호출할 수 있게 한다."""
    for text in (code, data):
        if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError(f"Use text for code and data, up to {MAX_TEXT_BYTES} UTF-8 bytes each.")
    if not code.strip():
        raise ValueError("Provide Python code and print the result.")

    monty = _runtime()
    output = ""

    def collect(stream: str, text: str) -> None:
        nonlocal output
        # 마지막 줄바꿈과 한도 초과 여부만 확인할 수 있으면 충분하다.
        output += text[:_OUTPUT_CHARS + 2 - len(output)]

    # 코드를 넘긴 뒤 작업자와 연결이 끊기면 파일 저장이나 웹 요청이 이미 끝났을 수 있다.
    submitted = False
    try:
        with monty.Monty(max_processes=1, checkout_timeout=2, request_timeout=2) as pool:
            with pool.checkout(limits=_LIMITS) as session:
                # 마지막 식이 큰 자료 구조여도 호스트 객체로 변환하지 않는다.
                submitted = True
                session.feed_run(code + "\n\nNone", inputs={"data": data}, external_lookup=functions,
                                 print_callback=collect)
    except (monty.MontySyntaxError, monty.MontyRuntimeError) as error:
        frames = error.traceback()
        where = source = ""
        detail = str(error).replace("\n", "\\n")
        if frames:
            frame = frames[-1]
            # 닫히지 않은 식은 실행기가 붙인 None에서야 오류가 난다. 작성한 코드의 끝을 가리킨다.
            lines = code.split("\n")
            if frame.line > len(lines):
                lines = code.rstrip().split("\n")
                line = lines[-1]
                column = len(line) + 1
                where = f" at end of code (line {len(lines)})"
                detail = detail.replace("`None`", "end of code")
            else:
                line = lines[frame.line - 1].rstrip("\r")
                column = frame.column
                where = f" at line {frame.line}, column {column}"
            # 거부된 요청의 주소·본문은 옮기지 않는다.
            blocked = isinstance(error.exception(), (PermissionError, FileExistsError))
            if line and not blocked:
                width = 160
                start = max(0, min(column - 1 - width // 2, len(line) - width))
                end = start + width
                source = SOURCE_LINE + ("…" if start else "") + line[start:end] + ("…" if end < len(line) else "")
        # 600자 안에 먼저 저장한 파일과 오류를 함께 남긴다. 소스 표시 줄은 호스트만 붙인다.
        raise RuntimeError(f"Python error{where}: {excerpt(detail, 220)}{source}") from error
    except (monty.MontyError, OSError, RuntimeError, TypeError, ValueError) as error:
        if not submitted:
            raise PermissionError("Python sandbox session failed to start. Check the Monty worker.") from error
        raise RuntimeError("Python sandbox failed after code submission. "
                           "Check saved files and web requests before retrying.") from error

    return output.removesuffix("\n")


def result(output: str, *, error: str = "") -> str:
    """오류는 저장 목록이 길어도 보존한다. 일반 출력은 저장 내역부터 보여 준다."""
    if error:
        return excerpt(output.rstrip(), _OUTPUT_CHARS - len(error) - 1) + "\n" + error
    if len(output) > _OUTPUT_CHARS:
        suffix = "\n[output truncated]"
        return output[:_OUTPUT_CHARS - len(suffix)] + suffix
    return output
