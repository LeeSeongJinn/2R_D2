#!/usr/bin/env bash
# RTX 4080 우분투 PC에서 한 번만 실행: GPU용 파이썬 환경(~/gaze_gpu_env)을 만든다.
#   ./setup_gpu.sh
# UniGaze 가 torch 2.0.1 (CUDA 11.8) 를 요구해서 파이썬 3.11 환경을 따로 만든다.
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

echo "== PyTorch 2.0.1 + CUDA 11.8 (UniGaze 권장 버전)"
uv pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

echo "== 나머지 패키지"
uv pip install "numpy<2" "timm==0.3.2" unigaze huggingface_hub safetensors \
  "onnxruntime-gpu[cuda,cudnn]" eyetrax flask opencv-python scikit-learn pillow \
  einops pyyaml                     # GazeTorch, Gaze3D (모델과 코드는 처음 고를 때 내려받음)

echo "== timm 0.3.2 를 torch 2.x 에서 쓸 수 있게 고치기 (필요할 때만)"
python - <<'PY'
import importlib.util, pathlib
try:
    import timm  # noqa: F401
    print("timm 그대로 사용")
except ImportError as e:
    if "_six" not in str(e) and "container_abcs" not in str(e):
        raise
    p = pathlib.Path(importlib.util.find_spec("timm").origin).parent / "models/layers/helpers.py"
    p.write_text(p.read_text().replace("from torch._six import container_abcs",
                                       "import collections.abc as container_abcs"))
    import timm  # noqa: F401
    print("timm 패치 완료")
PY

echo "== 확인"
python - <<'PY'
import torch, onnxruntime as ort
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
print("onnxruntime", ort.__version__, "|", ort.get_available_providers())
import unigaze, eyetrax, mediapipe  # noqa: F401
print("unigaze / eyetrax / mediapipe 불러오기 OK")
PY

echo
echo "설치 끝. 카메라 확인: v4l2-ctl --list-devices  (없으면 sudo apt install v4l-utils)"
echo "실행: ./run_web.sh  (장치 검사 후 자동으로 엔진을 고름. 대시보드 '엔진 비교'에서 다른 엔진으로 바꿀 수 있음)"
