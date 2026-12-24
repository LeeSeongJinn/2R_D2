# 카메라 토픽을 유선망(192.168.1.x)으로 주고받는 터미널 설정. 보내는 PC와 받는 PC에서 똑같이:
#   source tools/robot/camera_env.sh
# 이 터미널에만 적용된다. net_env.sh와 같은 도메인인데, 두산 작업 공간(cobot2_ws)이 없는 PC에서도 되고 이 PC 안의 다른 터미널에서도 보인다.
# 주의: 로봇 드라이버도 같은 도메인 60이다. 드라이버가 유선망에 공개돼 있으면(roboton, roboton_net) 이 설정을 한 PC에서 로봇에도 명령할 수 있다.
# 카메라만 받는 PC에서는 /dsr01 서비스를 부르지 않는다 (docs/ROBOT_REMOTE.md).
_addr="$(ip -4 -o addr show | grep -o '192\.168\.1\.[0-9]*' | grep -v '\.255$' | head -1)"
if [ -z "$_addr" ]; then
  echo "이 PC에 192.168.1.x 주소가 없어요. 유선을 꽂고 주소를 설정하세요" >&2
elif [ ! -d /opt/ros/jazzy/share/rmw_cyclonedds_cpp ]; then
  echo "통신 부품이 없어요: sudo apt install ros-jazzy-rmw-cyclonedds-cpp" >&2
else
  source /opt/ros/jazzy/setup.bash
  export ROS_DOMAIN_ID=60 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"lo\" multicast=\"true\"/><NetworkInterface address=\"$_addr\"/></Interfaces></General></Domain></CycloneDDS>"
  unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTRTPS_DEFAULT_PROFILES_FILE
  echo "카메라 토픽 설정: 도메인 60, $_addr"
fi
unset _addr
