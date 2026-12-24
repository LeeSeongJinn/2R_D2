#!/usr/bin/env bash
# ⚠ 실제 로봇에 연결한다. 로봇 PC에서만, 사람이 직접 실행한다.
# 유선망의 다른 PC에서도 조작할 수 있게 드라이버를 켠다. 켜져 있는 드라이버는 먼저 끈다.
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/net_env.sh"
[ "${ROS_AUTOMATIC_DISCOVERY_RANGE:-}" = SUBNET ] || exit 1
exec ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 "$@"
