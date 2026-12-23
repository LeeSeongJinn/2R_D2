#!/usr/bin/env bash
# 저장된 보정으로 물건 고르기 (ESC로 종료)
source ~/gaze_env/bin/activate
python "$(dirname "$0")/gaze/gaze_select.py"
