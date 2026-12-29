#!/usr/bin/env bash
# ⚠ 팔을 움직이는 프로그램을 노트북에서 켤 때 쓴다 (로봇 PC는 arm_run.sh). 사람이 비상정지 옆에서 직접 실행한다.
#   tools/robot/arm_run_laptop.sh tools/act/plug_push.py --check
# 드라이버는 켜지 않는다. 로봇 PC에서 이미 켜져 있어야 한다. 유선(192.168.1.x)이 꽂혀 있어야 한다.
# 두산 작업 공간 위치가 다르면 DSR_WS=<경로>
cd "$(dirname "$0")/../.." || exit 1
[ -f "${1:-}" ] || { echo "쓰는 법: $0 tools/act/<프로그램>.py [옵션]" >&2; exit 1; }
ws="${DSR_WS:-$HOME/ws_cobot_pjt/ws_dsr}"
[ -f "$ws/install/setup.bash" ] || { echo "두산 작업 공간이 없어요: $ws" >&2; exit 1; }
unset PYTHONPATH CYCLONEDDS_URI
source tools/robot/camera_env.sh >/dev/null                               # 도메인 60과 드라이버와 같은 통신 방식
[ -n "${CYCLONEDDS_URI:-}" ] || { echo "유선랜(192.168.1.x)을 확인하세요" >&2; exit 1; }
source "$ws/install/setup.bash"
export PYTHONPATH="$ws/install/dsr_common2/lib/dsr_common2/imp:$PYTHONPATH"
exec vision/.venv/bin/python "$@"
