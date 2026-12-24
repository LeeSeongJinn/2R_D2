#!/usr/bin/env bash
# 4080 PC에서 실행 (setup_gpu.sh 를 먼저 한 번 실행). 인자는 그대로 서버에 전달.
#   ./run_gpu.sh                    # 장치 검사 후 GPU면 kkrausse, 아니면 eyetrax
#   ./run_gpu.sh --engine eyetrax | unigaze | kkrausse
# 카메라가 다르면: GAZE_FACE_CAM=0 GAZE_DESK_CAM=2 ./run_gpu.sh --engine kkrausse
# 로봇 연결: GAZE_ROBOT_URL=http://127.0.0.1:8765 ./run_gpu.sh  (다른 PC면 GAZE_ROBOT_TOKEN도)
source "${GAZE_ENV:-$HOME/gaze_gpu_env}/bin/activate"
python "$(dirname "$0")/web/app.py" "$@"
