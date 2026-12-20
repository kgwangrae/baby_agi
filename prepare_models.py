"""아기와 기억 DB를 실행하지 않고 모델이나 놀이방 브라우저를 준비합니다."""

from __future__ import annotations

import argparse
import subprocess

import model_profiles
from model_loading import prepare_embedding_model, prepare_visual_model
from play_browser import BrowserUnavailable, prepare_browser
from technical_log import configure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", choices=("embedding", "vision", "reasoning", "browser", "all"), default="all",
        help="기본 all은 임베딩과 시각을 준비합니다. 추론 모델은 reasoning, 놀이방 브라우저는 browser로 준비합니다.",
    )
    args = parser.parse_args(argv)
    if args.model == "browser":
        configure()
        print("놀이방 브라우저를 확인합니다. Chromium이 없으면 내려받습니다.", flush=True)
        try:
            prepare_browser()
        except BrowserUnavailable as error:
            raise SystemExit(error.hint) from error
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(
                "Chromium을 받지 못했습니다. 연결과 저장 공간을 확인한 뒤 "
                "앱의 상태 → 모델 파일과 브라우저 → 브라우저 준비에서 다시 시도하세요."
            ) from error
        print("놀이방 브라우저에서 기본 페이지를 열었습니다. 이제 앱을 실행하세요.")
        return
    if args.model == "reasoning":
        model_profiles.prepare()
    if args.model in ("embedding", "all"):
        prepare_embedding_model()
    if args.model in ("vision", "all"):
        prepare_visual_model()


if __name__ == "__main__":
    main()
