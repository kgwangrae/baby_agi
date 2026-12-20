#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ "$CONDA_DEFAULT_ENV" = baby_agi ] && [ "$#" -eq 0 ]; then
    exec python app.py
fi
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/miniforge3/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin"
if ! command -v conda >/dev/null; then
    echo "Conda를 찾지 못했습니다. 필요하면 Miniforge를 설치한 뒤 이 폴더에서 새 터미널을 열어 주세요."
    echo "처음 설치하려면 bash Baby.command install, 업데이트하려면 bash Baby.command update, 실행하려면 bash Baby.command를 입력하세요."
    exit 1
fi
case "$1" in
    install) conda env create -f environment.yml || exit 1 ;;
    update) conda env update -n baby_agi -f environment.yml || exit 1 ;;
    "") exec conda run --no-capture-output -n baby_agi python app.py ;;
    *) echo "사용법: bash Baby.command [install|update]"; exit 1 ;;
esac
exec conda run --no-capture-output -n baby_agi python prepare_models.py browser
