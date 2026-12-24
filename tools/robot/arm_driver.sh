#!/usr/bin/env bash
# ⚠ 실제 로봇과 그리퍼에 연결한다 (--check 제외). 사람이 비상정지 옆에서 직접 실행한다.
#   tools/robot/arm_driver.sh --check    켜지 않는다: 이미 로봇을 쓰는 곳이 있는지만 본다
#   tools/robot/arm_driver.sh            아무도 안 쓰고 있을 때만 팔 드라이버와 그리퍼 서버를 켠다. 끌 때는 Ctrl+C
# 유선에 공개한다 (2026-12-24 사용자 결정, 전에는 이 PC 안에서만): 같은 유선에서 도메인 60을 쓰는 PC는 로봇에 명령도 할 수 있다.
# 그리퍼 서버(OnRobot, /onrobot/sendCommand)도 같이 켠다 (2026-12-24 사용자 결정, 전에는 켜지 않았다). 같은 유선의 PC는 그리퍼에도 명령할 수 있다.
# real_trial.py, fetch_server.py, pick.py는 그리퍼에 직접 접속한다. 같이 떠 있어도 되지만 그리퍼에 명령하는 것은 한 번에 한 프로그램만.
# 폭은 따로 읽어 /dsr01/gripper/joint_states로도 낸다.
# 확인하는 이유: 두 PC가 한 로봇에 명령하면 위험하다. 2026-12-24 17:15 다른 PC가 드라이버와 집기 프로그램을 쓰는 중이었다.
# 자기 PC 안에서만 통신하게 켠 다른 PC의 드라이버는 여기서 보이지 않는다. 같이 쓰는 사람에게도 물어본다.
cd "$(dirname "$0")/../.." || exit 1
nodes="$(env -u CYCLONEDDS_URI bash -c '
  source tools/robot/camera_env.sh >&2
  case "${CYCLONEDDS_URI:-}" in *address=\"192.168.1.*) ;; *) exit 1;; esac
  timeout 15 ros2 node list --no-daemon --spin-time 4')" || { echo "로봇을 쓰는 곳이 있는지 확인하지 못해 켜지 않습니다. 유선랜(192.168.1.x)을 확인하세요" >&2; exit 1; }
used="$(echo "$nodes" | grep -E '^/(dsr01/|grasp_pick|act_trial|OnRobot)' | sort -u)"
if [ -n "$used" ]; then
  echo "이미 로봇을 쓰는 곳이 있어 켜지 않습니다. 그쪽 프로그램과 드라이버를 끈 뒤 다시 실행하세요 (이 PC에서 방금 껐다면 10초 뒤):" >&2
  echo "$used" | sed 's/^/  /' >&2
  exit 1
fi
echo "로봇을 쓰는 다른 프로그램이 보이지 않습니다"
[ "${1:-}" = --check ] && exit 0
# 유선망 설정 (SUBNET: 드라이버를 이 PC와 유선랜(192.168.1.x)에 함께 연다. 다른 PC에서 /dsr01 토픽과 서비스가 모두 보인다)
addr="$(ip -4 -o addr show | grep -o 'inet 192\.168\.1\.[0-9]*' | cut -d' ' -f2 | head -1)"
ws="${COBOT_WS:-}"
for d in "$HOME/cobot2_ws" "$HOME/project/cobot2_ws"; do
  [ -z "$ws" ] && [ -f "$d/install/setup.bash" ] && ws="$d"
done
[ -n "$addr" ] || { echo "이 PC에 192.168.1.x 주소가 없어요. 유선을 꽂고 주소를 설정하세요" >&2; exit 1; }
[ -n "$ws" ] || { echo "두산 작업 공간(cobot2_ws)이 없어요. COBOT_WS=<경로>를 먼저 지정하세요" >&2; exit 1; }
source /opt/ros/jazzy/setup.bash
source "$ws/install/setup.bash"
export ROS_DOMAIN_ID=60 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROBOT_LAN_ADDR="$addr" CYCLONEDDS_URI="file://$PWD/tools/robot/cyclonedds_lan.xml"
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTRTPS_DEFAULT_PROFILES_FILE
export PYTHONPATH="${PYTHONPATH:-}:$ws/install/dsr_common2/lib/dsr_common2/imp"
[ "${ROS_AUTOMATIC_DISCOVERY_RANGE:-}" = SUBNET ] && [ -n "${ROBOT_LAN_ADDR:-}" ] || exit 1
python3 tools/robot/gripper_values.py &      # 그리퍼 폭도 토픽으로 낸다 (읽기만, 그리퍼를 움직이지 않는다). 드라이버가 꺼지면 스스로 끝난다
# 그리퍼 서버. ros2 run을 거치지 않고 실행 파일을 직접 켜야 드라이버가 꺼질 때 함께 꺼진다 (setpriv)
server="$ws/install/onrobot_rg_control/lib/onrobot_rg_control/OnRobotRGControllerServer"
if [ -x "$server" ]; then
  setpriv --pdeathsig TERM "$server" --ros-args -r __ns:=/dsr01 -r /joint_states:=/onrobot_joint_states \
    -p /onrobot/control:=modbus -p /onrobot/ip:=192.168.1.1 -p /onrobot/port:=502 \
    -p /onrobot/changer_addr:=65 -p /onrobot/gripper:=rg2 -p /onrobot/offset:=5 &
else
  echo "그리퍼 서버가 없어 팔만 켭니다: $server" >&2
fi
exec ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609
