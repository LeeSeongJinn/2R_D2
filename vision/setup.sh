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
# 2단계 검출기 비교용 (tools/probe/compare_detectors.py). 확인함: 2026-12-23 이 해시로 비교 실행
fetch() {
    local name=$1 sum=$2 out=models/$1
    if [[ ! -f "$out" ]]; then
        curl -fL --retry 2 "https://github.com/ultralytics/assets/releases/download/v8.3.0/$name" -o "$out.part"
        echo "$sum  $out.part" | sha256sum -c -
        mv "$out.part" "$out"
    fi
    echo "$sum  $out" | sha256sum -c -
}
fetch yoloe-11s-seg.pt 8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3
fetch yoloe-11m-seg.pt 785199b7cc75a5f4041dec15782a4b8a4105e5a34d7ffb287a0a10781724c5bd
fetch yolov8s-worldv2.pt 9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792
fetch mobileclip_blt.ts a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54
.venv/bin/python -m pip check
