from __future__ import annotations

import os

# 시작 화면에서 공개 웹을 허용할 수 있는지 정한다. 브라우저와 자작 도구에 함께 적용한다.
ALLOW_PUBLIC_WEB = True

# 다른 장비에서 모델을 재현할 때 시작 로그의 revision을 지정한다.
# None이면 캐시에 기록된 버전을, 최초 다운로드 시에는 최신 버전을 사용한다.
EMBEDDING_MODEL_REVISION: str | None = None
VLM_MODEL_REVISION: str | None = None


def apply_model_cache_policy(*, local_files_only: bool = True) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    if local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
