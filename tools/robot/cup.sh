#!/usr/bin/env bash
# ⚠ 팔이 움직인다. 컵 집기 시험: 느린 속도, 묻지 않음. 집어 올렸다가 제자리에 놓고 홈으로 (건네지 않는다). 사람이 비상정지 옆에서 직접 실행한다.
#   ~/leash_arm/tools/robot/cup.sh          5초 뒤 출발
#   ~/leash_arm/tools/robot/cup.sh --check  움직이지 않고 컵 찾기와 길 검사만
# side.yaml의 cup이 approved: true여야 움직인다. start.sh(로봇 서버)와 같이 켜지 않는다.
[ "${1:-}" = --check ] && exec "$(dirname "$0")/arm_run.sh" tools/act/record_pick.py --thing cup --check
pgrep -f 'fetch_server\.py --real' >/dev/null && { echo "로봇 서버가 켜져 있습니다. start.sh 터미널에서 Ctrl+C로 끄고 다시 하세요." >&2; exit 1; }
pgrep -f 'tools/act/(real_trial|record_pick)\.py' >/dev/null && { echo "집기 시험이 이미 켜져 있습니다." >&2; exit 1; }
cd "$(dirname "$0")/../.." || exit 1
exec tools/robot/arm_run.sh tools/act/record_pick.py --thing cup --test --go 2> logs/cup_err.log
