#!/usr/bin/env bash
# 위에서 보는 웹캠의 사람 감시. 로봇을 움직이지 않는다. 결과는 human_state 토픽으로 나간다 (유선망의 로봇 PC가 받는다).
# 먼저 backend의 cam_stream(192.168.1.5:8770)이 켜져 있고, tools/probe/fixed_camera.py로 카메라 자리를 재 두어야 한다.
cd "$(dirname "$0")/.."
export GAZE_CAM_TOKEN="$(sed -n 's/^CAM_TOKEN=//p' .env)"
exec direnv exec . venvs/human/bin/python -m bedside_gaze.human_node --ros-args -p root:="$PWD" -p camera:=http://192.168.1.5:8770/desk.mjpg
