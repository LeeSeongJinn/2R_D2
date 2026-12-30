#!/usr/bin/env bash
# 통합 프로그램(tools/integrated)과 이어진 환자 화면. http://127.0.0.1:8000  start.sh가 함께 켠다. 끝내기: Ctrl+C
# ⚠ --touch all: 물건 칸을 누르면 팔이 출발한다 (2026-12-29 사용자 결정). 이 PC 안에서만 열린다 (backend.yaml host).
# ⚠ --eyes: 눈으로 고르기에서 물건을 3초 보면 팔이 출발한다 (2026-12-29 사용자 결정. 얼마나 맞게 고르는지는 재지 않았다). --plug, --feed: [충전기 꽂기], [과자] 칸. 눈으로는 멀티탭을 보면 꽂기, 과자를 보면 먹여주기, 과자는 눈으로도 고르고, 둘 다 옆 사람이 화면에서 확인해야 움직인다.
cd "$(dirname "$0")/../.." || exit 1
[ -n "$(ss -Hltn "sport = :8000")" ] && { echo "8000번이 이미 쓰이고 있습니다 (다른 환자 화면이 켜져 있음)" >&2; exit 1; }
source tools/robot/camera_env.sh > /dev/null || exit 1
source ros2_ws/install/setup.bash
ns="$(PYTHONPATH="tools:ros2_ws/src/bedside_core:$PYTHONPATH" venvs/bedside/bin/python -c 'from integrated.voice import NAMESPACE; print(NAMESPACE)')" || exit 1
store="$(sed -n 's/^  store: *\([a-z0-9]*\).*/\1/p' tools/integrated/config.yaml)"      # 카드를 통합 프로그램과 같은 곳에서 읽는다
exec venvs/bedside/bin/python backend/app/main.py --touch all --eyes --plug --feed --store "$store" --ros-args -r "__ns:=$ns"
