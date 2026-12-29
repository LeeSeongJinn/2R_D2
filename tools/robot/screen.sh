#!/usr/bin/env bash
# 통합 프로그램(tools/integrated)과 이어진 환자 화면. http://127.0.0.1:8000  start.sh가 함께 켠다. 끝내기: Ctrl+C
# --touch safe: 멈춤, 취소, 아니오만 누를 수 있다. 물건을 눌러 팔을 출발시키지 못한다. --plug: [충전기 꽂기] 칸도 보인다 (보기만).
cd "$(dirname "$0")/../.." || exit 1
[ -n "$(ss -Hltn "sport = :8000")" ] && { echo "8000번이 이미 쓰이고 있습니다 (다른 환자 화면이 켜져 있음)" >&2; exit 1; }
source tools/robot/camera_env.sh > /dev/null || exit 1
source ros2_ws/install/setup.bash
ns="$(PYTHONPATH="tools:ros2_ws/src/bedside_core:$PYTHONPATH" venvs/bedside/bin/python -c 'from integrated.voice import NAMESPACE; print(NAMESPACE)')" || exit 1
store="$(sed -n 's/^  store: *\([a-z0-9]*\).*/\1/p' tools/integrated/config.yaml)"      # 카드를 통합 프로그램과 같은 곳에서 읽는다
exec venvs/bedside/bin/python backend/app/main.py --touch safe --plug --store "$store" --ros-args -r "__ns:=$ns"
