#!/usr/bin/env bash
# 책상 카메라로 과자 학습 사진 찍기 (vision/tools/desk_photos.py). 로봇은 움직이지 않는다. 끝내기: 창에서 q
cd "$(dirname "$0")/../.." || exit 1
main="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"      # 가상환경은 원래 저장소에 있다 (git worktree)
exec env -u PYTHONPATH "$main/venvs/human/bin/python" vision/tools/desk_photos.py "$@"
