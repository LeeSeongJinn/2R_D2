#!/usr/bin/env bash
# 이 PC에서: 책상 카메라(C270) 영상을 GPU 노트북으로 보낸다. 시선 추적·계산은 GPU 노트북에서.
#   CAM_TOKEN=<정한값> ./run_cam_stream.sh --host 0.0.0.0      # 같은 망의 GPU 노트북이 받음 (토큰 필수)
#   ./run_cam_stream.sh                                         # 이 PC 안에서만 (SSH 터널로 이을 때)
#   --cams desk,face 를 붙이면 얼굴 카메라도 보냄
# 자세한 순서는 gaze_ui/README.md "GPU 노트북에서 시선 계산". 영상은 저장하지 않는다.
source "${GAZE_ENV:-$HOME/gaze_env}/bin/activate"
python "$(dirname "$0")/cam_stream.py" "$@"
