#!/usr/bin/env bash
# 눈으로 물건을 얼마나 맞게 고르는지 20번 잰다. 로봇을 움직이지 않는다: 화면이 보기 전용이라 아무것도 보내지 못한다
#   tools/robot/eye_test.sh [eyetrax|gazetorch_vit]      끝낼 때는 Ctrl+C
cd "$(dirname "$0")/../.." || exit 1
source tools/robot/camera_env.sh || exit 1
source ros2_ws/install/setup.bash
(sleep 3; xdg-open "http://127.0.0.1:8000/#eyetest" >/dev/null 2>&1) &
exec venvs/bedside/bin/python backend/app/main.py --engine "${1:-eyetrax}"
