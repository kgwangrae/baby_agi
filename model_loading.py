"""모델 준비와 실행에 공통으로 쓰는 로더."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import config


# 기억을 검색하는 모델을 바꾸면 기존 벡터와 비교할 수 없으므로 실행 중 교체하지 않는다.
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
VLM_MODEL_PATH = "mlx-community/Qwen2-VL-7B-Instruct-4bit"
LOADED_EMBEDDING_REVISION: str | None = None


# MLX-VLM 실행에 필요한 파일 형식만 받는다.
VISUAL_MODEL_PATTERNS = [
    "*.json", "*.jsonl", "*.safetensors", "*.py",
    "*.model", "*.tiktoken", "*.txt", "*.jinja",
]


def _is_commit_hash(value: str) -> bool:
    return len(value) == 40 and all(character in "0123456789abcdef" for character in value)


def _snapshot_revision(path: Path) -> str | None:
    return path.name if path.parent.name == "snapshots" and _is_commit_hash(path.name) else None


def _cached_revision(repo_id: str, *, cache_dir: str | None = None) -> str | None:
    from huggingface_hub.constants import HF_HUB_CACHE

    # 모델 파일이 일부 없어도 refs/main에 남은 버전 정보는 활용할 수 있다.
    repo_dir = Path(cache_dir or HF_HUB_CACHE).expanduser() / ("models--" + repo_id.replace("/", "--"))
    try:
        revision = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        snapshots = repo_dir / "snapshots"
        if snapshots.is_dir() and any(
            path.is_dir() and _is_commit_hash(path.name) for path in snapshots.iterdir()
        ):
            raise RuntimeError(
                f"Cached snapshots exist for '{repo_id}', but refs/main is missing. "
                "Set the corresponding model revision in config.py to the intended commit hash "
                f"from '{snapshots}'."
            ) from None
        return None

    if not _is_commit_hash(revision):
        raise RuntimeError(
            f"Invalid cached revision for '{repo_id}' in '{repo_dir / 'refs' / 'main'}'. "
            "Set the corresponding model revision in config.py to the intended commit hash."
        )
    return revision


def _report_model(kind: str, path: Path) -> None:
    revision = _snapshot_revision(path)
    suffix = f" (revision {revision})" if revision else ""
    print(f"[Model] {kind}: {path}{suffix}", flush=True)


def _embedding_repo_id() -> str:
    name = EMBEDDING_MODEL_NAME
    return name if "/" in name else f"sentence-transformers/{name}"


def _load_embedding_model(
    *, local_files_only: bool, revision: str | None = None, device: str | None = None,
) -> tuple[Any, Path]:
    from huggingface_hub.errors import LocalEntryNotFoundError

    model_path = Path(EMBEDDING_MODEL_NAME).expanduser()
    kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    try:
        # modules.json 누락 시 다른 pooling 모델로 자동 대체되는 것을 막는다.
        if model_path.is_dir():
            manifest = model_path / "modules.json"
            if not manifest.is_file():
                raise FileNotFoundError(f"Embedding model '{model_path}' is missing modules.json.")
            model_name = str(model_path)
        else:
            if model_path.exists():
                raise NotADirectoryError(f"Embedding model path is not a directory: {model_path}")
            from huggingface_hub import hf_hub_download

            manifest = Path(hf_hub_download(
                repo_id=_embedding_repo_id(),
                filename="modules.json",
                cache_dir=os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
                revision=revision,
                local_files_only=local_files_only,
            ))
            model_name = EMBEDDING_MODEL_NAME
            kwargs["revision"] = _snapshot_revision(manifest.parent) or revision

        from sentence_transformers import SentenceTransformer

        if device is not None:
            kwargs["device"] = device
        return SentenceTransformer(model_name, **kwargs), manifest.parent
    except LocalEntryNotFoundError as error:
        raise RuntimeError(
            f"Embedding model files are unavailable for '{EMBEDDING_MODEL_NAME}'. "
            "상태 → 모델 파일 → 임베딩 준비에서 받거나 'python prepare_models.py embedding'을 실행하세요. "
            f"Original error: {error}"
        ) from error


def load_embedding_model() -> Any:
    global LOADED_EMBEDDING_REVISION
    config.apply_model_cache_policy()
    encoder, path = _load_embedding_model(
        local_files_only=True,
        revision=config.EMBEDDING_MODEL_REVISION,
    )
    _report_model("Embedding model", path)
    LOADED_EMBEDDING_REVISION = _snapshot_revision(path)
    return encoder


def prepare_embedding_model() -> None:
    config.apply_model_cache_policy(local_files_only=False)
    revision = config.EMBEDDING_MODEL_REVISION
    if revision is None and not Path(EMBEDDING_MODEL_NAME).expanduser().is_dir():
        revision = _cached_revision(
            _embedding_repo_id(), cache_dir=os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
        )
    # 필요한 파일만 내려받고 준비 과정에서는 GPU 메모리를 점유하지 않도록 CPU에서 적재한다.
    _, path = _load_embedding_model(local_files_only=False, revision=revision, device="cpu")
    _report_model("Embedding model ready", path)


def _resolve_visual_model_path(
    path: str, *, local_files_only: bool, revision: str | None = None,
) -> str:
    model_path = Path(path).expanduser()
    if model_path.is_dir():
        return str(model_path)
    if model_path.exists():
        raise NotADirectoryError(f"Visual model path is not a directory: {model_path}")

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(
            repo_id=path,
            revision=revision,
            local_files_only=local_files_only,
            allow_patterns=VISUAL_MODEL_PATTERNS,
        )
    except LocalEntryNotFoundError as error:
        raise RuntimeError(
            f"Visual model files are unavailable for '{path}'. "
            "상태 → 모델 파일 → 시각 모델 준비에서 받거나 'python prepare_models.py vision'을 실행하세요. "
            f"Original error: {error}"
        ) from error


def resolve_visual_model_path(path: str) -> str:
    # MLX-VLM의 load()가 local_files_only를 항상 전달하는 것은 아니므로 경로를 먼저 확인한다.
    config.apply_model_cache_policy()
    revision = config.VLM_MODEL_REVISION if path == VLM_MODEL_PATH else None
    model_path = _resolve_visual_model_path(
        path, local_files_only=True, revision=revision,
    )
    _report_model("Visual model files", Path(model_path))
    return model_path


def prepare_visual_model() -> None:
    config.apply_model_cache_policy(local_files_only=False)
    path = VLM_MODEL_PATH
    revision = config.VLM_MODEL_REVISION
    if revision is None and not Path(path).expanduser().is_dir():
        revision = _cached_revision(path)
    model_path = Path(_resolve_visual_model_path(path, local_files_only=False, revision=revision))
    if not any((model_path / name).is_file() for name in ("config.json", "params.json")):
        raise FileNotFoundError(f"Visual model at '{model_path}' is missing config.json or params.json.")

    # 준비 단계에서는 파일 유무만 확인한다. GPU 적재와 추론은 실제 장비에서 확인한다.
    weight_files = [
        file for file in model_path.glob("*.safetensors")
        if file.name != "consolidated.safetensors" and file.is_file()
    ]
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as index_file:
            weight_map = json.load(index_file).get("weight_map", {})
        if weight_map:
            weight_files = [model_path / name for name in sorted(set(weight_map.values()))]
            missing = [file.name for file in weight_files if not file.is_file()]
            if missing:
                raise FileNotFoundError(f"Visual model at '{model_path}' is missing weight files: {', '.join(missing)}")
    if not weight_files:
        raise FileNotFoundError(f"Visual model at '{model_path}' has no safetensors weight files.")
    _report_model("Visual model files ready", model_path)
