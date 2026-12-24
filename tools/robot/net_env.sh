# 유선망(192.168.1.x)의 다른 PC와 두산 드라이버를 주고받는 터미널 설정. 로봇 PC와 조작하는 PC에서 똑같이:
#   source tools/robot/net_env.sh
# 이 터미널에만 적용된다. 설명은 docs/ROBOT_REMOTE.md
_addr="$(ip -4 -o addr show | grep -o '192\.168\.1\.[0-9]*' | grep -v '\.255$' | head -1)"
_ws="${COBOT_WS:-}"
for _d in "$HOME/cobot2_ws" "$HOME/project/cobot2_ws"; do
  [ -z "$_ws" ] && [ -f "$_d/install/setup.bash" ] && _ws="$_d"
done
if [ -z "$_addr" ]; then
  echo "이 PC에 192.168.1.x 주소가 없어요. 유선을 꽂고 주소를 설정하세요" >&2
elif [ -z "$_ws" ]; then
  echo "두산 작업 공간(cobot2_ws)이 없어요. COBOT_WS=<경로>를 먼저 지정하세요" >&2
else
  source /opt/ros/jazzy/setup.bash
  source "$_ws/install/setup.bash"
  export ROS_DOMAIN_ID=60 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface address=\"$_addr\"/></Interfaces></General></Domain></CycloneDDS>"
  unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTRTPS_DEFAULT_PROFILES_FILE
  export PYTHONPATH="${PYTHONPATH:-}:$_ws/install/dsr_common2/lib/dsr_common2/imp"
  echo "로봇 네트워크 설정: 도메인 60, $_addr (유선망에 공개)"
fi
unset _addr _ws _d
