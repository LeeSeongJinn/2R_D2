#!/usr/bin/env bash
# 시선으로 고른 물건을 로봇(ACT)이 건네주는 웹 화면 (web/fetch_app.py). 인자 그대로 전달. 기본은 모의 (장비 안 움직임)
#   ./run_fetch.sh                                   화면 안의 가짜 로봇
#   ./run_fetch.sh --robot http://127.0.0.1:8765     로봇 서버(tools/act/fetch_server.py, 기본 모의 / --real이면 실제 팔)
# 먼저 한 번: ./run_real.sh --engine gazetorch_vit --setup --calib --grid 45 45 --eye 55 60  (이 화면과 동시에 켜지 마세요)
# 가상환경: GAZE_ENV, 없으면 GPU 환경(~/gaze_gpu_env) → CPU 환경(~/gaze_env) 순서 (run_real.sh와 같음)
ENV="${GAZE_ENV:-}"
if [ -z "$ENV" ]; then
  if [ -x "$HOME/gaze_gpu_env/bin/python" ]; then ENV="$HOME/gaze_gpu_env"; else ENV="$HOME/gaze_env"; fi
fi
source "$ENV/bin/activate"
python "$(dirname "$0")/web/fetch_app.py" "$@"
