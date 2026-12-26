#!/usr/bin/env bash
# ⚠ 팔이 움직인다. 휴지 집기 기본 세팅: SmolVLA, 느린 속도, 묻지 않음 (2026-12-26 사용자 결정). 사람이 비상정지 옆에서 직접 실행한다.
#   ~/leash_arm/tools/robot/tissue.sh          5초 뒤 홈 → 휴지 집기 → 홈
#   ~/leash_arm/tools/robot/tissue.sh --check  움직이지 않고 연결과 상자만 본다
# VLA 모델 서버(8790)를 먼저 켠다. 로봇 서버(fetch_server.py --real)와 같이 켜지 않는다.
if pgrep -f 'fetch_server\.py --real' >/dev/null; then echo "로봇 서버가 켜져 있습니다. 그 터미널에서 Ctrl+C로 끄고 다시 하세요." >&2; exit 1; fi
if pgrep -f 'tools/act/real_trial\.py' >/dev/null; then echo "휴지 집기가 이미 켜져 있습니다." >&2; exit 1; fi
ss -ltn | grep -q ':8790 ' || { echo "VLA 모델 서버(8790)가 꺼져 있습니다." >&2; exit 1; }
exec "$(dirname "$0")/arm_run.sh" tools/act/real_trial.py --smolvla --slow --go "$@"
