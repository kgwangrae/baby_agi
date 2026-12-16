"""로컬 Ollama의 설치 목록과 화면 관찰 여부로 같은 계열의 추론 모델을 고릅니다."""

from __future__ import annotations

import http.client
import json
import os
import platform
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

CHAT_URL = "http://localhost:11434/api/chat"
MODELS = {size: f"qwen2.5:{size}b-instruct-q4_K_M" for size in (7, 14, 32)}
DOWNLOAD_GB = {7: 4.7, 14: 9.0, 32: 19.9}
SLOTS = ("on", "off")  # 화면 관찰을 켤 때와 끌 때. 직접 고른 모델은 상태별로 따로 둔다.


@dataclass(frozen=True)
class Choice:
    """상태 화면에서 권하는 모델. gb는 Ollama 레지스트리에서 받는 전체 용량이다."""

    tag: str
    label: str
    gb: float
    moe: bool = False  # VRAM을 넘는 부분을 RAM에 두고 쓴다. 시각 모델과 함께 올리지 않는다.
    note: str = ""  # 고르면 화면에 보여 줄 안내


def _qwen(size: int, note: str = "") -> Choice:
    return Choice(MODELS[size], f"Qwen2.5 {size}B", DOWNLOAD_GB[size], note=note)


_EXAONE = Choice("exaone3.5:7.8b-instruct-q4_K_M", "EXAONE 3.5 7.8B", 4.8)
_GEMMA_E4B = Choice("gemma4:e4b-it-q4_K_M", "Gemma 4 E4B", 6.6)  # 가중치 5.5GB에 시각·음성 입력부가 더해진다.
_LARGE_MAC = _qwen(32, "통합 메모리 36GB 이상에서 권장")

# 장비 종류별로 견주어 볼 모델(용량은 2026-12-16 레지스트리 기준). 메모리 크기와 상관없이 같은 목록을 보여 주고,
# 그 장비의 기본 모델과 같은 항목에만 '기본'을 붙인다.
CHOICES = {
    # RTX 5070 12GB 기준. 켤 때는 시각 모델과 함께 VRAM에 들어가는 크기, 끌 때는 토큰마다 일부만 읽는 MoE를 둔다.
    "nvidia": {
        "on": (_qwen(7), _EXAONE, _GEMMA_E4B),
        "off": (
            _qwen(14),
            Choice("gemma4:26b-a4b-it-q4_K_M", "Gemma 4 26B-A4B (MoE)", 18.0, moe=True),
            Choice("qwen3:30b-a3b-instruct-2507-q4_K_M", "Qwen3 30B-A3B (MoE)", 18.6, moe=True),
        ),
    },
    # MacBook Pro 24GB 기준. 통합 메모리에는 넘친 부분을 둘 곳이 없어 18GB급 MoE 대신 14B급을 둔다.
    "apple": {
        "on": (_qwen(7), _EXAONE, _GEMMA_E4B, _LARGE_MAC),
        "off": (
            _qwen(14),
            Choice("gemma4:12b-it-q4_K_M", "Gemma 4 12B", 8.0),
            Choice("qwen3:14b-q4_K_M", "Qwen3 14B", 9.3),
            _LARGE_MAC,
        ),
    },
}


@dataclass(frozen=True)
class Profile:
    device: str
    screen_on: int
    screen_off: int
    kind: str = ""  # CHOICES의 장비 종류. 빈 값이면 기본 모델만 보여 준다.

    def target(self, eyes: bool) -> int:
        return self.screen_on if eyes else self.screen_off


def _read(*args: str) -> str:
    return subprocess.check_output(
        args, text=True, stderr=subprocess.DEVNULL, timeout=3,
    ).strip()


# (최소 용량, 화면 켬, 화면 끔). 같은 장비라도 다른 앱·문맥 길이에 따라 여유는 달라진다.
APPLE_GB = ((48, 32, 32), (36, 14, 32), (32, 14, 14), (24, 7, 14))
# 드라이버 예약분 때문에 12GB 카드도 12288MiB보다 작게 보고된다.
NVIDIA_GB = ((40, 32, 32), (31, 14, 32), (19, 14, 14), (11, 7, 14))


def _profile(device: str, gb: float, tiers: tuple[tuple[int, int, int], ...], kind: str) -> Profile:
    for minimum, on, off in tiers:
        if gb >= minimum:
            return Profile(device, on, off, kind)
    return Profile(device, 7, 7, kind)


def detect() -> Profile:
    # 통합 메모리는 운영체제도 쓰며, 외장 GPU 메모리는 여러 장을 합산하지 않는다.
    try:
        if platform.system() == "Darwin":
            chip = _read("sysctl", "-n", "machdep.cpu.brand_string")
            if chip.startswith("Apple "):
                gb = int(_read("sysctl", "-n", "hw.memsize")) // (1024 ** 3)
                return _profile(f"{chip} · 통합 메모리 {gb}GB", gb, APPLE_GB, "apple")
        else:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
            rows = _read("nvidia-smi", "--query-gpu=index,name,memory.total,uuid", "--format=csv,noheader,nounits")
            for row in rows.splitlines():
                index, name, size, uuid = (part.strip() for part in row.split(","))
                if visible != index and not (visible.startswith("GPU-") and uuid.startswith(visible)):
                    continue
                gb = int(size) / 1024
                return _profile(f"{name} · VRAM {gb:.0f}GB", gb, NVIDIA_GB, "nvidia")
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return Profile("장비 미확인", 7, 7)


def local_server(chat_url: str) -> str | None:
    # 별도 서버의 장비·설치 목록·모델 수명은 이 컴퓨터에서 관리하지 않는다.
    url = urlsplit(chat_url)
    if (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
            and url.path == "/api/chat" and not (url.username or url.password or url.query or url.fragment)):
        return f"http://{url.netloc}"
    return None


def _choices(kind: str | None = None) -> list[Choice]:
    """kind 장비에 권하는 모델. 생략하면 모든 장비의 목록이다."""
    groups = CHOICES.values() if kind is None else [CHOICES.get(kind, {})]
    return [item for group in groups for items in group.values() for item in items]


def short_name(name: str) -> str:
    for size, tag in MODELS.items():
        if tag.lower() == name.lower():
            return f"Qwen2.5 {size}B"
    for item in _choices():
        if item.tag.lower() == name.lower():
            return item.label
    return name


def installed_name(name: str) -> str:
    return (name if ":" in name.rsplit("/", 1)[-1] else name + ":latest").lower()


def installed_models(server: str) -> set[str]:
    with urllib.request.urlopen(server + "/api/tags", timeout=3) as response:
        entries = json.load(response)["models"]
    if not isinstance(entries, list):
        raise ValueError("모델 목록의 형식이 올바르지 않습니다.")
    return {str(item.get("name") or item.get("model")).lower() for item in entries if isinstance(item, dict)}


def capabilities(server: str, name: str) -> set[str]:
    """설치된 모델이 지원하는 기능. 설치 목록에 없으면 LookupError를 낸다."""
    data = json.dumps({"model": name}).encode()
    request = urllib.request.Request(server + "/api/show", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            info = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise LookupError(name) from error
        raise
    found = info.get("capabilities") if isinstance(info, dict) else None
    return {item for item in found if isinstance(item, str)} if isinstance(found, list) else set()


def slot_choices(value: object) -> dict[str, str]:
    """저장하거나 요청받은 선택을 켤 때·끌 때 두 칸으로 맞춘다. 빈 값은 장비 기준 선택이다."""
    source = value if isinstance(value, dict) else {}
    return {slot: source[slot] if isinstance(source.get(slot), str) else "" for slot in SLOTS}


def choice_target(profile: Profile, slot: str, name: str) -> tuple[str, bool]:
    """직접 고른 모델의 태그와, 설치돼 있지 않을 때 내려받아도 되는 추천 모델인지를 반환한다."""
    for item in _choices(profile.kind):
        if installed_name(item.tag) == installed_name(name):
            if item.moe and slot == "on":
                raise ValueError("화면 관찰을 끄고 쓰는 모델이에요. ‘끌 때’에서 선택하세요.")
            return item.tag, True
    return name, False


def catalog(profile: Profile, listed: dict[str, bool]) -> dict:
    """화면 관찰 상태별 선택지. listed는 Ollama 설치 목록의 이름과 로컬 GGUF 여부다."""
    names = {installed_name(name): name for name in listed}

    def entry(name: str, tag: str, label: str, gb: float | None, *, moe: bool = False, blocked: str = "",
              note: str = "") -> dict:
        installed = installed_name(tag) in names
        # 빈 이름은 장비 기준 선택이다. 기본 모델이 없으면 설치된 더 작은 크기를 쓰므로 여기서 받지 않는다.
        return dict(name=name, tag=tag, label=label, gb=gb, installed=installed, moe=moe, note=note,
                    download=bool(name) and not installed and not blocked, blocked=blocked)

    choices = CHOICES.get(profile.kind, {})
    slots = {}
    for slot in SLOTS:
        tag = os.getenv("AGI_OLLAMA_MODEL") or MODELS[profile.target(slot == "on")]
        recommended = [
            # 이 장비의 기본 모델은 목록의 제자리에서 장비 기준 선택으로 보여 준다.
            entry("", item.tag, item.label + " · 기본", item.gb) if installed_name(item.tag) == installed_name(tag)
            else entry(names.get(installed_name(item.tag), item.tag), item.tag, item.label, item.gb,
                       moe=item.moe, note=item.note)
            for item in choices.get(slot, ())
        ]
        if all(item["name"] for item in recommended):
            gb = next((DOWNLOAD_GB[size] for size, model in MODELS.items() if model == tag), None)
            recommended.insert(0, entry("", tag, short_name(tag) + " · 기본", gb))
        if slot == "on":
            recommended += [entry(item.tag, item.tag, item.label, item.gb, moe=True,
                                  blocked="화면 관찰을 끄고 사용") for item in choices.get("off", ()) if item.moe]
        shown = {installed_name(item["tag"]) for item in recommended}
        slots[slot] = dict(recommended=recommended, installed=[
            dict(name=name, label=short_name(name))
            for name, local in sorted(listed.items()) if local and installed_name(name) not in shown
        ])
    return dict(device=profile.device, slots=slots)


def runtime_snapshot(chat_url: str, name: str) -> dict:
    """응답 뒤 로컬 서버의 적재 상태를 읽는다. 모델의 학습상 최대 문맥과 구분한다."""
    snapshot = {"requested_model": name, "phase": "after_response"}
    server = local_server(chat_url)
    if not server:
        return {**snapshot, "status": "external_server"}
    try:
        with urllib.request.urlopen(server + "/api/ps", timeout=1) as response:
            data = json.load(response)
        entries = data.get("models") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise ValueError("실행 중 모델 목록의 형식을 읽지 못했습니다.")
        for item in entries:
            if isinstance(item, dict) and any(
                isinstance(item.get(key), str) and installed_name(item[key]) == installed_name(name)
                for key in ("name", "model")
            ):
                return {**snapshot, "status": "loaded", **{
                    key: item.get(key) for key in ("name", "model", "digest", "context_length", "size", "size_vram")
                }}
        return {**snapshot, "status": "not_loaded"}
    except (OSError, http.client.HTTPException, ValueError) as error:
        return {**snapshot, "status": "error", "error": str(error)[:240]}


def select(
    profile: Profile, eyes: bool, server: str, *, current: str = "", other_choice: str = "",
) -> tuple[str, str, str]:
    """요청할 모델명, 대화 화면 표시, 장비와 전환 안내를 반환한다.

    other_choice는 반대쪽 화면 상태에 직접 고른 모델이다. 있으면 그쪽 기본 크기는 설치를 요구하지 않는다.
    """
    limit = profile.target(eyes)
    preferred = MODELS[limit]
    try:
        installed = installed_models(server)
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as error:
        # 설치 직후 목록 조회만 실패해도 쓰던 모델을 내리지 않는다. 화면 관찰 한도는 지킨다.
        fallback = current if any(current.lower() == tag.lower() and size <= limit for size, tag in MODELS.items()) else MODELS[7]
        return fallback, short_name(fallback) + " · 설치 확인 실패", f"{profile.device} · Ollama 설치 목록 확인 실패({error})"

    def available(target: int) -> int | None:
        return max((size for size, tag in MODELS.items() if size <= target and tag.lower() in installed), default=None)

    size = available(limit)
    action = "끄면" if eyes else "켜면"
    note = profile.device
    if other_choice:
        note += f"\n화면 관찰을 {action} {short_name(other_choice)}"
        needed = (limit,)
    else:
        other_limit = profile.target(not eyes)
        if other_limit != limit:
            other = available(other_limit)
            next_size = f"{other}B" if other else "사용 가능한 모델 없음"
            note += f"\n화면 관찰을 {action} {next_size}"
        needed = (limit, other_limit)
    if size is None:
        label = f"{limit}B 설치 필요"
    elif size < limit:
        label = f"{size}B · 기본 {limit}B 미설치"
    else:
        label = short_name(preferred)
    missing = [f"{n}B" for n in dict.fromkeys(needed) if MODELS[n].lower() not in installed]
    if missing:
        if size == limit:
            label += f" · {needed[-1]}B 미설치"
        note += f"\n{'·'.join(missing)} 설치 필요"
    return MODELS[size or limit], label, note


def release(server: str, name: str) -> None:
    data = json.dumps({"model": name, "keep_alive": 0, "stream": False}).encode()
    request = urllib.request.Request(server + "/api/generate", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        response.read()


def preparation_targets(slots: Iterable[str] = SLOTS) -> tuple[str, list[str], str]:
    """slots는 장비 기준 모델을 쓰는 화면 관찰 상태다."""
    server = local_server(os.getenv("AGI_OLLAMA_CHAT_URL", CHAT_URL))
    if not server:
        raise ValueError("별도 추론 서버의 모델은 해당 서버에서 준비하세요.")
    fixed = os.getenv("AGI_OLLAMA_MODEL")
    if fixed:
        return server, [fixed], f"추론 모델 고정 · {fixed}"
    profile = detect()
    names = [MODELS[size] for size in dict.fromkeys(profile.target(slot == "on") for slot in slots)]
    return server, names, f"{profile.device} · 화면 켬 {profile.screen_on}B · 끔 {profile.screen_off}B"


def missing_models(slots: Iterable[str] = SLOTS) -> tuple[str, list[str]]:
    server, names, _ = preparation_targets(slots)
    try:
        installed = installed_models(server)
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as error:
        raise ValueError("설치 목록을 읽지 못했습니다. Ollama를 실행한 뒤 다시 확인하세요.") from error
    return server, [name for name in names if installed_name(name) not in installed]


def pull_model(server: str, name: str, report: Callable[[str], None], stopped: Callable[[], bool]) -> None:
    """Ollama가 설치 성공을 알릴 때까지 진행 상황을 읽는다."""
    data = json.dumps({"model": name, "stream": True}).encode()
    request = urllib.request.Request(server + "/api/pull", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if stopped():
                return
            event = json.loads(line)
            if event.get("error"):
                raise ValueError(str(event["error"]))
            status = event.get("status")
            if status == "success":
                return
            total = event.get("total") or 0
            if total > 0:
                report(f"{short_name(name)} · 파일 다운로드 {event.get('completed', 0) / total:.0%}")
            elif status == "verifying sha256 digest":
                report(f"{short_name(name)} · 파일 확인 중")
    raise ValueError("설치 완료 응답을 받기 전에 연결이 끊겼습니다.")


def prepare() -> None:
    """터미널에서는 Ollama의 다운로드 진행 표시를 그대로 사용한다."""
    try:
        server, names, description = preparation_targets()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(description, flush=True)
    for name in names:
        try:
            subprocess.run(["ollama", "pull", name], env={**os.environ, "OLLAMA_HOST": server}, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(f"Ollama에서 {name}을 준비하지 못했습니다. {error}") from error
