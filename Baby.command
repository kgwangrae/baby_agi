#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ "$CONDA_DEFAULT_ENV" = baby_agi ]; then
    exec python app.py
fi
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/miniforge3/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin"
if command -v conda >/dev/null; then
    exec conda run --no-capture-output -n baby_agi python app.py
fi
echo "Conda를 찾지 못했습니다. 프로젝트 폴더에서 conda activate baby_agi 후 python app.py를 실행해 주세요."
exit 1
