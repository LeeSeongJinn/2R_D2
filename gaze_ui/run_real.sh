#!/usr/bin/env bash
# 책상 위 실제 물건(휴지 등)을 3초 바라봐서 고르고, 예/아니오 카드를 봐서 답한다. 인자 그대로 전달
#   ./run_real.sh --setup --calib --test   처음 (책상 점 클릭, 시선 보정, 정확도)
#   ./run_real.sh                          고르기만 (로봇 없음). 시선 엔진 기본 mobilegaze(실제 물건용), --engine eyetrax 로 예전 방식
#   GAZE_ROBOT_URL=http://127.0.0.1:8765 ./run_real.sh    "예"면 로봇 서버로 보냄 (다른 PC면 GAZE_ROBOT_TOKEN도)
# 물건은 웹 화면(run_web.sh → 물건 등록)에서 등록한 것을 쓴다. 웹 화면과 동시에 켜지 마세요 (카메라를 같이 못 씀)
# 가상환경: GAZE_ENV, 없으면 GPU 환경(~/gaze_gpu_env) → CPU 환경(~/gaze_env) 순서 (run_web.sh와 같음)
ENV="${GAZE_ENV:-}"
if [ -z "$ENV" ]; then
  if [ -x "$HOME/gaze_gpu_env/bin/python" ]; then ENV="$HOME/gaze_gpu_env"; else ENV="$HOME/gaze_env"; fi
fi
source "$ENV/bin/activate"
python "$(dirname "$0")/gaze/gaze_real.py" "$@"
