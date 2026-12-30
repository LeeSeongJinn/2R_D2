#!/usr/bin/env bash
# GPU PC에서 한 번만 실행: 시선용 파이썬 환경(~/gaze_gpu_env)을 만든다.
#   backend/gaze/setup_gpu.sh
# 지금 쓰는 환경과 같은 torch 2.0.1 (CUDA 11.8), 파이썬 3.11.
set -euo pipefail
cd "$(dirname "$0")"
ENV="${GAZE_ENV:-$HOME/gaze_gpu_env}"

if ! nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA 드라이버가 안 보여요. 먼저 설치하고 재부팅하세요: sudo ubuntu-drivers install"
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

if ! command -v uv >/dev/null 2>&1; then
  echo "== uv(파이썬 패키지 도구) 설치"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== 파이썬 3.11 환경 만들기: $ENV"
uv venv --python 3.11 "$ENV"
source "$ENV/bin/activate"

echo "== PyTorch 2.0.1 + CUDA 11.8"
uv pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

echo "== 나머지 패키지"
uv pip install "numpy<2" timm==1.0.32 scikit-image==0.26.0 eyetrax==0.4.0 opencv-python pillow pyyaml   # timm은 1.x여야 GazeTorch ViT가 켜진다

echo "== 확인"
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
import cv2, eyetrax, mediapipe, skimage, timm  # noqa: F401
print("불러오기 OK")
PY

echo
echo "설치 끝. 카메라 확인: v4l2-ctl --list-devices  (없으면 sudo apt install v4l-utils)"
echo "실행: tools/robot/gaze.sh (저거 줘) 또는 환자 화면의 [눈으로 고르기]"
