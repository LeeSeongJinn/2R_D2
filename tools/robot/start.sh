#!/usr/bin/env bash
# 실물에서 켤 것을 한 번에: 손목 카메라, VLA(휴지), robot, manager, 시선. **사람이 직접 실행한다** (CLAUDE.md 하드웨어 안전 규칙).
#   tools/robot/start.sh               모두 켜기. 끝낼 때는 Ctrl+C (모두 꺼진다)
#   tools/robot/start.sh --check       이미 켜진 것만 보기
# 켜는 것만으로 팔이 움직이지 않는다. 로봇 드라이버와 로봇 서버(fetch_server.py --real)는 따로 켠다. 음성과 물체 인식은 pm2.
# 사람 감시와 간호사 화면은 켜지 않는다. 사람 감시가 없으면 robot 노드가 전달을 거부한다: 뒤에 human:=true camera:=번호
# 이미 켜진 것이 있으면 멈춘다: manager가 두 개면 질문도 전달 명령도 두 번 나간다 (2026-12-26)
cd "$(dirname "$0")/../.." || exit 1
on=0
while IFS='|' read -r name pat; do
  p="$(pgrep -f "$pat" | tr '\n' ' ')"
  [ -n "$p" ] && { echo "이미 켜져 있음: $name ($p)"; on=1; }
done <<'LIST'
손목 카메라|realsense2_camera_node.*wrist_camera
VLA 모델|policy_server\.py --port 8790
robot|^[^ ]*python3? [^ ]*lib/bedside_robot/robot
manager|^[^ ]*python3? [^ ]*lib/bedside_manager/manager
시선|^[^ ]*python3? [^ ]*lib/bedside_gaze/gaze
LIST
[ "${1:-}" = --check ] && { [ $on = 0 ] && echo "켜진 것 없음"; exit 0; }
[ $on = 1 ] && { echo "두 개씩 뜨지 않게 멈춥니다. 켠 터미널에서 Ctrl+C로 끄고 다시 하세요."; exit 1; }
source tools/robot/camera_env.sh || exit 1
[ "${ROS_DOMAIN_ID:-}" = 60 ] && [ -n "${CYCLONEDDS_URI:-}" ] || exit 1
source ros2_ws/install/setup.bash
exec ros2 launch bedside_bringup real.launch.py human:=false backend:=false llm:=fake wrist:=true \
  vla:="$PWD/ros2_ws/src/bedside_robot/handover/data/act/runs/smolvla1/checkpoints/010000/pretrained_model" "$@"
