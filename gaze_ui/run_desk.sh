#!/usr/bin/env bash
# 책상 화면에서 물건 응시로 고르기. 인자 그대로 전달 (--setup, --calib)
source ~/gaze_env/bin/activate
python "$(dirname "$0")/gaze/desk_select.py" "$@"
