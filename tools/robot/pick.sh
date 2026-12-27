#!/usr/bin/env bash
# ⚠ 팔이 움직인다. 집기 시험: 느린 속도, 묻지 않음. 집어 올렸다가 제자리에 놓고 홈으로 (건네지 않는다). 사람이 비상정지 옆에서 직접 실행한다.
#   bash ~/leash_arm/tools/robot/pick.sh bottle          5초 뒤 출발 (bottle | cup | charger)
#   bash ~/leash_arm/tools/robot/pick.sh bottle --check  움직이지 않고 물건 찾기와 길 검사만
# 승인하지 않은 물건(approved: false)은 움직이지 않는다. start.sh(로봇 서버)와 같이 켜지 않는다.
thing=${1:-}
case "$thing" in bottle|cup|charger) ;; *) echo "물건을 적어 주세요: pick.sh bottle (또는 cup, charger)" >&2; exit 1;; esac
cd "$(dirname "$0")/../.." || exit 1
[ "${2:-}" = --check ] && exec tools/robot/arm_run.sh tools/act/record_pick.py --thing "$thing" --check
[ -n "${2:-}" ] && { echo "모르는 옵션입니다: $2" >&2; exit 1; }
pgrep -f 'fetch_server\.py --real' >/dev/null && { echo "로봇 서버가 켜져 있습니다. start.sh 터미널에서 Ctrl+C로 끄고 다시 하세요." >&2; exit 1; }
pgrep -f 'tools/act/(real_trial|record_pick)\.py' >/dev/null && { echo "집기 시험이 이미 켜져 있습니다." >&2; exit 1; }
exec tools/robot/arm_run.sh tools/act/record_pick.py --thing "$thing" --test --go 2> logs/pick_err.log
