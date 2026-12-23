#!/usr/bin/env bash
# 보정하고 정확도 재기 (끝에 "정확도: ?/20" 출력)
source ~/gaze_env/bin/activate
python "$(dirname "$0")/gaze/gaze_select.py" --calib --test
