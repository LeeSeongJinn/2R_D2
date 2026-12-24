# 카메라 토픽을 다른 PC와 주고받는 터미널 설정. 보내는 PC와 받는 PC에서 똑같이:
#   source tools/robot/camera_env.sh          유선망(192.168.1.x)으로만
#   source tools/robot/camera_env.sh wifi     와이파이로도. 같은 와이파이에서 도메인 60을 쓰는 사람은 누구나 화면을 볼 수 있다
# 이 터미널에만 적용된다. net_env.sh와 같은 도메인인데, 두산 작업 공간(cobot2_ws)이 없는 PC에서도 되고 이 PC 안의 다른 터미널에서도 보인다.
# 로봇 드라이버는 이 설정으로 켜지 않는다: 와이파이로 열면 누구나 로봇에 명령할 수 있다.
# 주의: 로봇 드라이버도 같은 도메인 60이다. 드라이버가 유선망에 공개돼 있으면(roboton, roboton_net) 유선 설정을 한 PC에서 로봇에도 명령할 수 있다.
# 카메라만 받는 PC에서는 /dsr01 서비스를 부르지 않는다 (docs/ROBOT_REMOTE.md).
_addrs="$(ip -4 -o addr show | grep -o 'inet 192\.168\.1\.[0-9]*' | cut -d' ' -f2 | head -1)"
if [ "${1:-}" = wifi ]; then
  for _d in /sys/class/net/*/wireless; do
    [ -d "$_d" ] && _addrs="$_addrs $(ip -4 -o addr show dev "$(basename "$(dirname "$_d")")" | grep -o 'inet [0-9.]*' | cut -d' ' -f2 | head -1)"
  done
fi
_addrs="$(echo $_addrs)"
if [ -z "$_addrs" ]; then
  echo "이 PC에 유선 주소(192.168.1.x)가 없어요. 유선을 꽂거나, 와이파이로 보내려면 뒤에 wifi를 붙이세요" >&2
elif [ ! -d /opt/ros/jazzy/share/rmw_cyclonedds_cpp ]; then
  echo "통신 부품이 없어요: sudo apt install ros-jazzy-rmw-cyclonedds-cpp" >&2
else
  source /opt/ros/jazzy/setup.bash
  export ROS_DOMAIN_ID=60 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  # AllowMulticast spdp: 서로 찾을 때만 여러 곳에 뿌리고, 영상은 받겠다는 PC에만 보낸다 (와이파이에 영상을 뿌리면 망 전체가 느려진다)
  # ParticipantIndex auto: 뿌리기가 막힌 와이파이에서도 받는 PC가 주소(ROS_STATIC_PEERS)로 찾아올 수 있게 한다
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"lo\" multicast=\"true\"/>$(for a in $_addrs; do printf '<NetworkInterface address="%s"/>' "$a"; done)</Interfaces><AllowMulticast>spdp</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>60</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>"
  unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTRTPS_DEFAULT_PROFILES_FILE
  echo "카메라 토픽 설정: 도메인 60, $_addrs"
fi
unset _addrs _d
