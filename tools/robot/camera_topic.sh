#!/usr/bin/env bash
# 손목 리얼센스를 ROS 토픽으로 다른 PC에 보낸다. 로봇을 움직이지 않는다. 카메라가 꽂힌 PC에서 실행하고, 끝낼 때는 Ctrl+C
#   tools/robot/camera_topic.sh          유선망으로만
#   tools/robot/camera_topic.sh wifi     와이파이로도 (같은 와이파이의 누구나 볼 수 있다)
# 켜 둔 채로 이 PC의 real_trial.py, act_look.py, yolo_look.py를 같이 쓸 수 있다 (토픽으로 받는다). 카메라를 직접 여는 다른 프로그램은 같이 못 쓴다.
# 초당 15장: 로봇 제어기도 같은 유선망에 있어 통신을 덜 차지하게 한다. 받는 쪽은 되도록 압축 토픽을 쓴다.
# 시연을 녹화할 때(tools/act/record_pick.py)는 앞에 CAM_FPS=30을 붙여 켠다. 15장이면 0.1초 간격으로 고르게 저장할 수 없다.
net="${1:-}"; [ "$net" = wifi ] && shift
source "$(dirname "$0")/camera_env.sh" "$net"
[ -n "${CYCLONEDDS_URI:-}" ] && [ "${ROS_DOMAIN_ID:-}" = 60 ] || exit 1
exec ros2 launch realsense2_camera rs_launch.py camera_namespace:=/ camera_name:=wrist_camera \
  align_depth.enable:=true enable_infra1:=false enable_infra2:=false enable_gyro:=false enable_accel:=false \
  rgb_camera.color_profile:="848x480x${CAM_FPS:-15}" depth_module.depth_profile:="848x480x${CAM_FPS:-15}" "$@"
