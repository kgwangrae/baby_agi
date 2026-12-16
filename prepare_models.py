"""아기와 기억 DB를 실행하지 않고 모델 파일을 준비합니다."""

from __future__ import annotations

import argparse

import model_profiles
from model_loading import prepare_embedding_model, prepare_visual_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", choices=("embedding", "vision", "reasoning", "all"), default="all",
        help="기본 all은 임베딩과 시각을 준비합니다. 추론 모델은 reasoning으로 따로 받습니다.",
    )
    args = parser.parse_args(argv)
    if args.model == "reasoning":
        model_profiles.prepare()
    if args.model in ("embedding", "all"):
        prepare_embedding_model()
    if args.model in ("vision", "all"):
        prepare_visual_model()


if __name__ == "__main__":
    main()
