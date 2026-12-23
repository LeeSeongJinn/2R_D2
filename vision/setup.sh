#!/usr/bin/env bash
# Ubuntu / Python 3.12, CPU 전용 개발 환경
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu' 'torchvision==0.23.0+cpu' 'numpy==1.26.4'
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models
file=models/yolo11n-seg.pt
if [[ ! -f "$file" ]]; then
    curl -fL --retry 2 "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt" -o "$file.part"
    echo "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
fi
echo "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152  $file" | sha256sum -c -
.venv/bin/python -m pip check
