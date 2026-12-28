#!/usr/bin/env bash
# ⚠ AMP1 실물 시험을 한 번에 켠다: (손목 카메라), 물체 인식, VLA 모델, robot, manager(gpt), 시선, 로봇 서버, 글자 입력. **사람이 비상정지 옆에서 직접 실행한다.**
#   tools/robot/amp1.sh            끝낼 때는 이 터미널에서 Ctrl+C
# 로봇 드라이버는 먼저 따로 켠다. **사람 감시 없이, 마이크 없이** 움직인다: 팔 근처를 비우고, 멈춤은 글자 창의 "멈춰" 또는 비상정지.
cd "$(dirname "$0")/../.." || exit 1
here="$PWD"
model="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/ros2_ws/src/bedside_robot/handover/data/act/runs/smolvla1/checkpoints/010000/pretrained_model"   # git에 없어 원래 폴더의 것을 쓴다
[ -d "$model" ] || { echo "VLA 모델이 없어요: $model" >&2; exit 1; }
running="$(pgrep -af 'fetch_server\.py --real|policy_server\.py --port 8790|lib/bedside_(robot/robot|manager/manager|gaze/gaze)|perception_node|voice_node' | grep -v pgrep)"
[ -z "$running" ] || { echo "이미 켜진 것이 있어요. 그 터미널에서 Ctrl+C로 끄고 다시 하세요:" >&2; echo "$running" | cut -c1-150 >&2; exit 1; }
pkill -f 'tools/robot/text_input\.py' && echo "전에 띄운 글자 입력을 끕니다"     # 로봇 노드가 없을 때만 여기까지 온다
pgrep -f 'ros2_control_node' > /dev/null || { echo "로봇 드라이버가 안 켜져 있어요" >&2; exit 1; }
wrist=true
pgrep -f 'realsense2_camera_node.*wrist_camera' > /dev/null && { wrist=false; echo "손목 카메라는 켜져 있는 것을 씁니다 (30장이어야 합니다)"; }

ws="$HOME/cobot2_ws"; [ -f "$ws/install/setup.bash" ] || ws="$HOME/project/cobot2_ws"     # PC마다 위치가 다르다 (.envrc와 같게)
[ -f "$ws/install/setup.bash" ] || { echo "두산 작업 공간(cobot2_ws)이 없어요" >&2; exit 1; }
env_setup="cd '$here' && source tools/robot/camera_env.sh && source '$ws/install/setup.bash' && source ros2_ws/install/local_setup.bash && export PYTHONPATH=$ws/install/dsr_common2/lib/dsr_common2/imp:\$PYTHONPATH"
eval "$env_setup" || exit 1
[ "${ROS_DOMAIN_ID:-}" = 60 ] || exit 1

mkdir -p logs
set -m
ros2 launch bedside_bringup real.launch.py llm:=gpt voice:=false human:=false watch_people:=false perception:=true wrist:=$wrist vla:="$model" < /dev/null > logs/amp1.log 2>&1 & pid=$!
set +m                                   # 따로 묶어 Ctrl+C가 로봇 서버에 먼저 간다: 팔을 세운 뒤 나머지를 끈다
stop() { trap - EXIT; kill -INT $pid 2>/dev/null && echo "나머지를 끄는 중"; for _ in $(seq 100); do kill -0 $pid 2>/dev/null || break; sleep 0.1; done; kill -TERM $pid 2>/dev/null; }
trap stop EXIT; trap 'exit 130' INT HUP TERM

echo "VLA 모델을 기다리는 중 (최대 90초). 나머지의 글: tail -f $here/logs/amp1.log"
end=$((SECONDS + 90))
until [ -n "$(ss -Hltn 'sport = :8790')" ]; do
  kill -0 $pid 2>/dev/null && [ $SECONDS -lt $end ] || { echo "켜지 못했습니다:"; tail -20 logs/amp1.log; exit 1; }
  sleep 0.5
done
gnome-terminal --title="AMP1 글자 입력 (멈춰 = 정지)" -- bash -c "$env_setup && python3 tools/robot/text_input.py; exec bash"
trap : INT
venvs/bedside/bin/python tools/act/fetch_server.py --real --smolvla
