#!/usr/bin/env bash
# 웹 화면으로 실행. 브라우저가 열리고 http://127.0.0.1:5000 에서 모든 기능을 씁니다. 끝낼 때 Ctrl+C
# 시작할 때 장치를 검사해서 GPU(CUDA)면 kkrausse, CPU면 eyetrax로 진행합니다 (--engine 으로 직접 고를 수도 있음).
# 가상환경: GAZE_ENV 가 있으면 그것, 없으면 GPU 환경(~/gaze_gpu_env, setup_gpu.sh) → CPU 환경(~/gaze_env) 순서로 찾음
ENV="${GAZE_ENV:-}"
if [ -z "$ENV" ]; then
  if [ -x "$HOME/gaze_gpu_env/bin/python" ]; then ENV="$HOME/gaze_gpu_env"; else ENV="$HOME/gaze_env"; fi
fi
source "$ENV/bin/activate"
python "$(dirname "$0")/web/app.py" "$@"
