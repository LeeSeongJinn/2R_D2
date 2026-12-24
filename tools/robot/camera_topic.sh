#!/usr/bin/env bash
# 손목 리얼센스를 ROS 토픽으로 유선망에 보낸다. 로봇을 움직이지 않는다. 카메라가 꽂힌 PC에서 실행하고, 끝낼 때는 Ctrl+C
#   tools/robot/camera_topic.sh
# 카메라는 한 프로그램만 쓸 수 있다: 로봇 시험(real_trial.py)이나 카메라 창을 켜기 전에 끈다.
# 초당 15장: 로봇 제어기도 같은 유선망에 있어 통신을 덜 차지하게 한다. 받는 쪽은 되도록 압축 토픽을 쓴다.
source "$(dirname "$0")/camera_env.sh"
[ -n "${CYCLONEDDS_URI:-}" ] && [ "${ROS_DOMAIN_ID:-}" = 60 ] || exit 1
exec ros2 launch realsense2_camera rs_launch.py camera_namespace:=/ camera_name:=wrist_camera \
  align_depth.enable:=true enable_infra1:=false enable_infra2:=false enable_gyro:=false enable_accel:=false \
  rgb_camera.color_profile:=848x480x15 depth_module.depth_profile:=848x480x15 "$@"
