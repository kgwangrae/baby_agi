from __future__ import annotations

import os

# 모델 파일이 없을 때는 python prepare_models.py로 준비한다.
USE_LOCAL_MODEL_CACHE_ONLY = True

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
VLM_MODEL_PATH = "mlx-community/Qwen2-VL-7B-Instruct-4bit"

# 다른 장비에서 모델을 재현할 때 시작 로그의 revision을 지정한다.
# None이면 캐시에 기록된 버전을, 최초 다운로드 시에는 최신 버전을 사용한다.
EMBEDDING_MODEL_REVISION: str | None = None
VLM_MODEL_REVISION: str | None = None


def apply_model_cache_policy(*, local_files_only: bool | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    if local_files_only is None:
        local_files_only = USE_LOCAL_MODEL_CACHE_ONLY
    if local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
