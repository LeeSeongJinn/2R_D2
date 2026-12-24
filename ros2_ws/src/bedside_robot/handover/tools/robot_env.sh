# 로봇 터미널 설정. 터미널 1과 3에서 똑같이:  source tools/robot_env.sh
# ROS 도메인 60 (2026-12-23 팀 규칙, 전에는 61) + 이 PC 안에서만 통신(lo).
# 다른 컴퓨터의 R_D2 백엔드·HMI도 도메인 60이다. 통신 범위를 lo 밖으로 열면 우리 드라이버를 보거나 움직일 수 있다.
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash      # 2026-12-23: 이 PC의 두산 작업 공간
export ROS_DOMAIN_ID=60 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI="file://$HOME/.config/cyclonedds/cyclonedds.xml"   # lo만 사용
unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT ROS_STATIC_PEERS
source ~/leash_venv/bin/activate
echo "로봇 터미널 준비됨 (ROS_DOMAIN_ID=$ROS_DOMAIN_ID, 이 PC 안에서만 통신)"
