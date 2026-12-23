#!/usr/bin/env bash
# 웹 화면으로 실행. 브라우저가 열리고 http://127.0.0.1:5000 에서 모든 기능을 씁니다. 끝낼 때 Ctrl+C
source ~/gaze_env/bin/activate
python "$(dirname "$0")/web/app.py" "$@"
