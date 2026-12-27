#!/usr/bin/env bash
# ⚠ 팔을 움직이는 프로그램을 켤 때 쓴다. 사람이 비상정지 옆에서 직접 실행한다. 새 터미널에서도 이 한 줄이면 된다 (드라이버 설정을 대신 한다, 도메인 60):
#   ~/leash_arm/tools/robot/arm_run.sh tools/act/real_trial.py --smolvla --slow --go
cd "$(dirname "$0")/../.." || exit 1
[ -f "${1:-}" ] || { echo "쓰는 법: $0 tools/act/<프로그램>.py [옵션]" >&2; exit 1; }
source tools/robot/camera_env.sh >/dev/null || exit 1                     # 도메인 60과 드라이버와 같은 통신 방식(cyclonedds). 다르면 드라이버가 응답하지 않는다
source "$HOME/cobot2_ws/install/setup.bash"
source ros2_ws/install/local_setup.bash
export PYTHONPATH="$HOME/cobot2_ws/install/dsr_common2/lib/dsr_common2/imp:$PYTHONPATH"
exec "$HOME/leash_venv/bin/python" "$@"
