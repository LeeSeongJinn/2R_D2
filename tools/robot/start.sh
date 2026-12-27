#!/usr/bin/env bash
# ⚠ 실물에서 켤 것을 한 번에: 손목 카메라, VLA(휴지), robot, manager, 시선, 로봇 서버. **사람이 직접 실행한다** (CLAUDE.md 하드웨어 안전 규칙).
#   tools/robot/start.sh               모두 켜기. 끝낼 때는 Ctrl+C (모두 꺼진다)
#   tools/robot/start.sh --check       이미 켜진 것만 보기
# 묻지 않는다 (2026-12-26 사용자 결정): 몇 초 뒤 홈이 아니면 홈으로 가고, 그때부터 말로 팔이 움직인다. 이 명령을 치는 것이 비상정지 옆에 서고 팔 근처를 비웠다는 확인이다. 로봇 드라이버는 따로 켠다. 음성과 물체 인식은 pm2.
# "휴지 갖다줘" → "드릴까요?" → "응"이면 VLA가 뽑는다 (묻지 않으려면 뒤에 direct:=true). **사람 감시 없이 움직인다** (watch_people:=false, 2026-12-26 사용자 결정):
# 팔 근처에 아무도 없고 비상정지 옆에 사람이 있을 때만 쓴다. 환자가 있으면 뒤에 watch_people:=true human:=true camera:=번호
# 손목 카메라와 VLA는 이미 켜져 있으면 그대로 쓴다. robot·manager·시선이 이미 켜져 있으면 멈춘다: manager가 두 개면 질문도 전달 명령도 두 번 나간다 (2026-12-26)
cd "$(dirname "$0")/../.." || exit 1
on=0; server=false; wrist=true; vla="$PWD/ros2_ws/src/bedside_robot/handover/data/act/runs/smolvla1/checkpoints/010000/pretrained_model"
while IFS='|' read -r name pat; do
  p="$(pgrep -f "$pat" | tr '\n' ' ')"
  [ -n "$p" ] || continue
  echo "이미 켜져 있음: $name ($p)"
  case "$name" in "손목 카메라") wrist=false;; "VLA 모델") vla="";; "로봇 서버") server=true;; *) on=1;; esac
done <<'LIST'
손목 카메라|realsense2_camera_node.*wrist_camera
로봇 서버|fetch_server\.py --real
휴지 집기 시험|tools/act/real_trial\.py
VLA 모델|policy_server\.py --port 8790
robot|^[^ ]*python3? [^ ]*lib/bedside_robot/robot
manager|^[^ ]*python3? [^ ]*lib/bedside_manager/manager
시선|^[^ ]*python3? [^ ]*lib/bedside_gaze/gaze
LIST
[ "${1:-}" = --check ] && exit 0
[ $on = 1 ] && { echo "robot·manager·시선이 두 개씩 뜨지 않게 멈춥니다. 켠 터미널에서 Ctrl+C로 끄고 다시 하세요."; exit 1; }
source tools/robot/camera_env.sh || exit 1
[ "${ROS_DOMAIN_ID:-}" = 60 ] && [ -n "${CYCLONEDDS_URI:-}" ] || exit 1
source ros2_ws/install/setup.bash
launch=(ros2 launch bedside_bringup real.launch.py human:=false llm:=fake watch_people:=false direct:=false wrist:=$wrist ${vla:+vla:="$vla"} "$@")
[ $server = true ] && exec "${launch[@]}"             # 로봇 서버를 다른 터미널에서 이미 켰으면 나머지만 켠다

# 로봇 서버는 멈춘 뒤의 답을 터미널에서 받아야 해서 launch에 넣지 않고 앞에서 켠다. 나머지의 글은 logs/start.log로 간다
mkdir -p logs
set -m; "${launch[@]}" < /dev/null > logs/start.log 2>&1 & pid=$!; set +m      # 따로 묶어 Ctrl+C가 서버에 먼저 간다: 팔을 세운 뒤 나머지를 끈다
stop() { trap - EXIT; kill -INT $pid 2>/dev/null && echo "나머지를 끄는 중"; for _ in $(seq 100); do kill -0 $pid 2>/dev/null || break; sleep 0.1; done; kill -TERM $pid 2>/dev/null; }
trap stop EXIT; trap : INT; trap 'exit 1' HUP TERM
sleep 4
kill -0 $pid 2>/dev/null || { echo "robot, manager를 켜지 못했습니다:"; tail -15 logs/start.log; exit 1; }
echo "robot, manager, 시선을 켰습니다 (글 보기: tail -f ~/leash_arm/logs/start.log)"
# 모델을 읽는 데 13초쯤 걸린다. 로봇 서버는 켤 때 한 번만 접속하므로 포트가 열릴 때까지 기다린다 (2026-12-27: 먼저 접속해 거절당하고 모두 꺼졌다)
trap 'exit 130' INT; end=$((SECONDS + 60)); said=""
until [ -n "$(ss -Hltn 'sport = :8790')" ]; do
  why=""
  pgrep -f 'policy_server\.py --port 8790' > /dev/null || why="VLA 모델 서버가 꺼졌습니다"
  [ $SECONDS -lt $end ] || why="VLA 모델 서버가 60초 안에 준비되지 않았습니다"
  [ -z "$why" ] || { echo "$why. 로봇 서버를 켜지 않습니다:"; tail -15 logs/start.log; exit 1; }
  [ -n "$said" ] || { echo "VLA 모델 서버를 기다리는 중 (최대 60초, 그만두기: Ctrl+C)"; said=1; }
  sleep 0.5
done
trap : INT
tools/robot/arm_run.sh tools/act/fetch_server.py --real --smolvla --go
