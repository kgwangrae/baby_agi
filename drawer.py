"""서랍을 열기 전에는 힌트만, 연 뒤에는 실제로 요청할 수 있는 이름과 예시를 보여 준다."""

from __future__ import annotations

from dataclasses import dataclass
import json
import unicodedata


def tool_id(name: str) -> str:
    """한글 자모가 분리된 이름으로도 같은 도구를 찾는다. 코드와 입력 자료는 그대로 둔다."""
    if not isinstance(name, str):
        raise ValueError("Use a text tool id.")
    return unicodedata.normalize("NFC", name)


def example_call(name: str, args: dict) -> str:
    return "Example: " + json.dumps({"name": name, "args": args}, ensure_ascii=False)


@dataclass(frozen=True)
class Tool:
    label: str
    terms: str
    example: dict
    help: str = ""
    unit: str = "calls"
    aliases: tuple[str, ...] = ()
    # 본문이나 코드가 담긴 요청은 다음 판단에 대상만, 정서 평가와 기억에는 실행 결과만 보낸다.
    self_record_keys: tuple[str, ...] | None = None

    def title(self, name: str) -> str:
        return f"{name} · {self.label}"

    def manual(self, name: str) -> str:
        return f"{self.title(name)}\n{example_call(name, self.example)}\n{self.help}".strip()


TOOLS = {
    "calculate_math": Tool("계산기", "math calculator 곱하기 나누기 사칙연산 수식", {"expression": "2 + 2"},
                           "Read the returned value. Never guess a tool result.", aliases=("calculator", "math")),
    "write_fact": Tool("사실 수첩 저장·교체", "기억 사실 기록 notepad fact",
                       {"key": "entry name", "value": "entry text"},
                       "Entries appear in every reasoning step, even in dreams. Reuse a key to replace its value. "
                       "Key up to 80 characters, value up to 300.", aliases=("fact",), self_record_keys=("key",)),
    "write_diary_file": Tool("일기 쓰기", "diary 기록 저장", {"title": "entry title", "content": "diary text"},
                             "Append. Title up to 120 characters, content up to 2000.",
                             aliases=("diary", "write_diary"), self_record_keys=("title",)),
    "read_diary_file": Tool("일기 읽기", "diary 최근 조회", {"date": "latest"},
                            "Date can also be YYYY-MM-DD. Omit offset for last entry or use 0 for first. "
                            "Continue with returned date and next_offset as offset. Text in Past memories.",
                            aliases=("read_diary",)),
    "list_diary_files": Tool("일기 날짜 목록", "diary list", {},
                             "Ten dates. Pass next_before as before (YYYY-MM-DD) for older dates.",
                             aliases=("list_diary",)),
    "write_note": Tool("메모 쓰기·수정", "수첩 저장 note 기록", {"text": "note text"},
                       "Text 1–2000 characters, optional title and group up to 80 each. "
                       "To edit, pass a returned id and changed fields only. Empty title or group clears it.",
                       self_record_keys=("id",)),
    "read_note": Tool("메모 읽기", "수첩 note", {"id": "note id"}, "Use a returned id. Text in Past memories."),
    "search_notes": Tool("메모·일기 검색", "수첩 찾기 diary notes", {"query": "words"},
                         "Omit query to list notes. Query up to 160 characters. Pass next_offset as offset. "
                         "Restart after writing. Matches in Past memories."),
    "discard_note": Tool("메모 버리기", "휴지통 삭제 trash", {"id": "note id"}, "Only use a returned note id.",
                         self_record_keys=("id",)),
    "files": Tool("파일 목록·읽기", "폴더 자료 text xml csv json", {"action": "list"},
                  'Read text with {"action":"read","name":"table.csv"}. Pass next_offset as offset. '
                  "For images use observe with target file and name."),
    "write_file": Tool("파일 새로 저장", "표 쓰기 text csv xml json", {"name": "table.csv", "text": "a,b\n1,2"},
                       "Only new .txt .md .csv .json .xml in playroom. Up to 16384 UTF-8 bytes.", "bytes",
                       self_record_keys=("name",)),
    "python": Tool("파이썬 실행", "코딩 코드 분석 스크립트 실행 script run code csv",
                   {"code": "print(list_files())"},
                   "Fresh Monty: code or saved id. Pass data or load it via file. "
                   "list_files(offset=0), read_file(name), write_file(name,text) (new only). "
                   ".txt .md .csv .json .xml. Code/data/files ≤16 KiB each. "
                   "web_read(url): public HTTPS. URLs leave the device. Keep private data local. "
                   "Use print (600 chars incl. saves). Save code via edit_tool.", self_record_keys=("id", "file")),
    "edit_tool": Tool("자작 도구 편집·서랍 순서 바꾸기",
                      "도구 만들기 코딩 저장 수정 삭제 정리 이동 앞 뒤 python create save edit delete move order",
                      {"id": "count_rows", "code": "print(len(data.splitlines()))"},
                      "Save or replace code (16 KiB, id up to 48 chars). To keep code tested in this activity, "
                      'use e.g. {"id":"count_rows","from_step":2} for a successful inline python call at Step 2. '
                      "Comments are searchable. Inspect via drawer id and offset. Run via python with id. "
                      'Use id with delete=true to discard or position ("front", "back", 1-based index) to move. '
                      "Built-ins can only move.", "bytes", self_record_keys=("id", "from_step")),
    "browser": Tool("웹브라우저", "인터넷 검색 영상 구경 웹페이지 링크 탭 재생 일시정지 중지 중단 닫기 종료 web video watch tab",
                    {"action": "home"},
                    'Offline: home. Public HTTPS page or media: {"action":"open","url":"https://..."}. '
                    'Search: {"action":"search","query":"words"}. URLs and searches leave this device. '
                    'Keep private data local. No scripts. Use value for click (link number) or scroll (pixels). '
                    'read starts at top. For more read or links, pass next_offset or next_links as value. '
                    'Other actions: play, pause, close. Use observe for current view. Closing or replacing stops watches.',
                    "seconds"),
    "observe": Tool("관찰·글자 인식", "보다 보기 시각 이미지 화면 브라우저 캡처 OCR VLM image vision watch",
                    {"target": "screen", "method": "ocr"},
                    "Target screen, browser or file (add name, PNG/JPEG/WebP ≤8 MiB). Method auto, ocr or vlm. "
                    "Optional VLM focus question "
                    'and region [left,top,right,bottom] in 0..1. Once unless repeat_seconds is a number or "auto" '
                    "(at conversation or spontaneous thought). "
                    "For browser text use browser read. Use pace to stop watching."),
    "pace": Tool("관찰·생각 간격", "시간 주기 빈도 기다리기 예약 중지 중단 종료 끄기 interval think watch",
                 {"thought_seconds": 120}, "Optional thought_seconds sets the base interval for spontaneous thought "
                 "(0 resets). Optional watch: off stops automatic capture without pausing playback, "
                 "auto restores default screen checks. "
                 'To retime an existing observe schedule, set repeat_seconds to a number or "auto" without watch. '
                 "Empty args show current settings."),
}

ALIASES = {alias: key for key, spec in TOOLS.items() for alias in spec.aliases}
SELF_RECORD_KEYS = {name: spec.self_record_keys for name, spec in TOOLS.items() if spec.self_record_keys is not None}
SOURCE_LABEL = "Source (edit via edit_tool)"
_PYTHON_SUFFIX = " · Python"


def drawer_exposure(feedback: dict) -> dict:
    """중단 뒤 순서 설정이 바뀔 수 있어 입력에 남은 제목을 기준으로 기록한다."""
    args, result = feedback.get("args"), feedback.get("result")
    if not isinstance(args, dict) or not isinstance(result, str):
        return {}
    titles = {spec.title(name): name for name, spec in TOOLS.items()}
    if isinstance(args.get("id"), str) and args["id"]:
        # 코드 본문에 등장하는 도구명은 목록에 노출된 항목이 아니다.
        name = tool_id(args["id"])
        names = [ALIASES.get(name, name)]
    else:
        names = [titles.get(line, line.split(" · ", 1)[0]) for line in result.splitlines()
                 if line in titles or line.endswith(_PYTHON_SUFFIX)]
    kind = "manual" if args.get("id") else "search" if args.get("query") else "list"
    return {"drawer_input": kind, "drawer_items": names}


def lookup_hint(exposure: dict, feedback: dict, steps: list[dict], *, guide: int, last_action: bool) -> str:
    """검색 결과의 첫 항목을 임의로 추천하거나 이미 받은 설명서를 다시 요청하지 않는다."""
    kind = exposure["drawer_input"]
    names = exposure["drawer_items"]
    if kind == "manual":
        return "Instructions only. The Example is a separate tool call."

    if last_action:
        return "Names only. One action left. Opening a manual would leave no call to run the tool."
    if kind == "search" and "No match. All tools:" not in feedback["result"]:
        words = feedback["args"]["query"].casefold().split()
        choices = names if len(names) == 1 else [name for name in names if name.casefold() in words]
        if len(choices) == 1 and choices[0].isidentifier():
            name = choices[0]
            # 자작 도구는 같은 이름으로 코드를 바꿀 수 있다. 내장 도구 설명서만 다시 가리킨다.
            if name in TOOLS:
                if guide == 2:
                    return f"Names only. The guide already shows how to call {name}."
                for step in reversed(steps):
                    tool = step.get("tool_result", {})
                    if tool.get("name") == "drawer" and tool.get("status") == "completed":
                        key = tool["args"].get("id")
                        if ALIASES.get(key, key) == name:
                            return f"Names only. Step {step['index']} already shows how to call {name}."
            call = json.dumps({"name": "drawer", "args": {"action": "detail", "id": name}}, ensure_ascii=False)
            return f'Names only. For the manual: "tool": {call}.'
    if guide == 2 and all(name in TOOLS for name in names):
        return "Names only. The guide already shows how to call these tools."
    return 'Names only. To see instructions, use drawer with action "detail" and one listed id.'


def ordered_names(custom: dict[str, str], order: list[str], reverse: bool) -> list[str]:
    # 저장한 배치를 우선하고, 이후 생긴 도구도 빠뜨리지 않는다.
    names = list(dict.fromkeys([*order, *TOOLS, *sorted(custom)]))
    return names[::-1] if reverse else names


def instructions(guide: int, *, reverse: bool = False, order: list[str] | None = None) -> str:
    example = " such as a calculator" if guide else ""
    hint = (f'A drawer holds tools{example}. Each call returns one result.\n'
            'List names: {"name":"drawer","args":{"action":"list"}}. Add "query" to filter.\n'
            'Read one manual: {"name":"drawer","args":{"action":"detail","id":"<listed name>"}}.\n'
            'For more, repeat with next_offset as "offset". To run a known tool, use its own name directly.')
    if guide == 2:
        names = ordered_names({}, order or [], reverse)
        return hint + "\n" + "\n".join(TOOLS[name].manual(name) for name in names if name in TOOLS)
    return hint


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).casefold().split())


def drawer(query: str = "", id: str = "", offset: int = 0, *, action: str = "", reverse: bool = False,
           order: list[str] | None = None, custom: dict[str, str] | None = None, conditions: str = "") -> str:
    if action == "":
        action = "detail" if id else "list"
    if not (isinstance(query, str) and isinstance(id, str) and (
            (action == "list" and not id) or (action == "detail" and id and not query))):
        raise ValueError('Use action "list" with optional query, or "detail" with one listed id.')
    if type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative offset.")
    custom = custom or {}
    if id:
        id = ALIASES.get(id, id)
        limits = f"\n{conditions}" if conditions else ""
        if id in TOOLS:
            return TOOLS[id].manual(id) + limits
        if id not in custom:
            raise ValueError("Unknown tool id. Use drawer action 'list' to see the names.")
        code = custom[id]
        if offset >= len(code):
            raise ValueError("Past the end of the source. Request this id with offset 0 to start over.")
        header = f"{example_call('python', {'id': id})}{limits}\n{SOURCE_LABEL}"
        # 모델 입력에서 코드 중간이 잘리지 않게 한도와 다음 위치를 먼저 확보한다.
        stop = offset + 600 - len(header) - len(f" next_offset={len(code)}\n")
        more = f" next_offset={stop}" if stop < len(code) else ""
        return f"{header}{more}\n{code[offset:stop]}"

    # 자작 도구의 설명도 코드 안의 주석에서 찾는다. 소스는 직접 열었을 때만 보여 준다.
    query = unicodedata.normalize("NFC", query).strip()
    words = query.casefold().split()
    term = "".join(words)
    matches = []
    for name in ordered_names(custom, order or [], reverse):
        if name in TOOLS:
            spec = TOOLS[name]
            title = spec.title(name)
            fields = (" ".join((title, *spec.aliases)), spec.terms, spec.manual(name))
        else:
            title = name + _PYTHON_SUFFIX
            fields = (title, "", custom[name])
        # rows를 찾을 때 이름 일부가 겹치는 browser보다 rows를 먼저 보여 준다.
        if query == name:
            matches.append((-2, title))
            continue
        if term == name.casefold() or ALIASES.get(term) == name:
            matches.append((-1, title))
            continue
        for rank in range(len(fields)):
            index = _compact(" ".join(fields[:rank + 1]))
            if term in index or all(word in index for word in words):
                matches.append((rank, title))
                break
    if not matches:
        return "No match. All tools:\n" + drawer(offset=offset, reverse=reverse, custom=custom, order=order)
    if offset >= len(matches):
        raise ValueError("Past the end of this list. Repeat with offset 0 to start over.")
    # 600자 입력 안에 항목을 온전히 담고, 저장한 도구가 늘어도 다음 목록을 찾을 수 있게 한다.
    lines = []
    remaining = 520
    for _, title in sorted(matches, key=lambda pair: pair[0])[offset:]:
        if len(title) > remaining:
            lines.append(f"next_offset={offset + len(lines)}")
            break
        lines.append(title)
        remaining -= len(title) + 1
    if any(line.endswith(_PYTHON_SUFFIX) for line in lines):
        lines.insert(0, "For Python tools, use python with id.")
    return "\n".join(lines)
