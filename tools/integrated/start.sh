#!/usr/bin/env bash
# ⚠ 통합 프로그램에 필요한 것을 한 번에 켠다: 로봇 드라이버, 손목 카메라, 모델 서버, 환자 화면(말로든 글로든), 그리고 run.py. 사람이 비상정지 옆에서 직접 실행한다.
# 기본은 하나씩: 준비되면 할 일 목록에 [✓]를 채우고 묻지 않고 다음으로 간다. 준비가 안 되면 [✗]와 이유를 보이고 멈춘다 (2026-12-29 사용자).
#   tools/integrated/start.sh              하나씩 켜고 전부 말로 (run.py --voice)
#   tools/integrated/start.sh --text       하나씩 켜고 글로
#   tools/integrated/start.sh --check      하나씩 켜고 재기만 (안 움직임). 그 밖의 옵션은 run.py로 간다: --heard, 컵 …
#   tools/integrated/start.sh --steps      단계마다 Enter로 넘어간다. 다른 옵션과 같이 쓴다
#   tools/integrated/start.sh --all        목록 없이 한 번에 켠다. 다른 옵션과 같이 쓴다
#   tools/integrated/start.sh --prepare    run.py만 빼고 켠다 (안 움직임)
#   tools/integrated/start.sh --status     무엇이 켜져 있는지만 본다
#   tools/integrated/start.sh --stop       이것으로 켠 것을 끈다
# 이미 켜져 있는 것은 그대로 쓴다. run.py를 끄면(q) 이것으로 켠 나머지도 모두 끈다 (2026-12-29 사용자).
# 오류로 끝나거나 죽어도, 터미널을 닫아도: 팔에 정지를 보내 선 것을 확인하고 모두 끈다 (2026-12-30 사용자. 전에는 켜 두었다). 확인이 안 되면 드라이버를 남긴다. --prepare와 --check 뒤에는 켜 둔다.
# ros2 launch로 묶지 않은 까닭: Ctrl+C가 드라이버에도 한꺼번에 가서, 움직이는 팔을 세우기 전에 드라이버가 꺼질 수 있다.
cd "$(dirname "$0")/../.." || exit 1
runs="$PWD/ros2_ws/src/bedside_robot/handover/data/act/runs"
model="${CUP_MODEL:-$runs/all_1230_v1/checkpoints/020000/pretrained_model}"         # cup-pour-smolvla v3 (8792, 실물 시험 중. bedside_robot/config/act.yaml smolvla_pour와 같아야 한다). 휴지, 컵, 물을 모두 이것으로 (2026-12-29). 다른 PC는 MLflow에서 받아 경로를 지정한다
mix=""; for o in "$@"; do [ "$o" = --mix ] && mix=1; done      # 일마다 전에 배운 모델 (act.yaml mix): 휴지 ACT(8791), 컵만 배운 SmolVLA(8793), 붓기 SmolVLA v1(8792) (2026-12-31 사용자)
tissue_model="$runs/first/checkpoints/050000/pretrained_model"; cup_model="$runs/cup_v1/checkpoints/010000/pretrained_model"
[ -n "$mix" ] && model="${CUP_MODEL:-$runs/cup_pour_v1/checkpoints/020000/pretrained_model}"
logs="$PWD/logs/integrated"; pids="$logs/pids"; new="$logs/pids.new"; mkdir -p "$logs"      # new: 이번에 켠 것만

port() { [ -n "$(ss -Hltn "sport = :$1")" ]; }
# [r]: 동시에 도는 다른 확인 명령을 드라이버로 착각하지 않게
driver() { pgrep -f '[r]os2_control_node .*__ns:=/dsr01' > /dev/null; }
linked() { [ -n "$(ss -Htn state established "dst 192.168.1.100 and dport = :12345")" ]; }      # 드라이버가 로봇과 이어져 있는지 (arm_driver.sh의 주소)
camera() { pgrep -f '[r]ealsense2_camera_node.*wrist_camera' > /dev/null; }
program() { pgrep -f '[p]ython[^ ]* tools/integrated/run\.py' > /dev/null; }
screen() { pgrep -f '[b]ackend/app/main\.py .*__ns:=/integrated_' > /dev/null; }      # 통합 프로그램과 이어진 환자 화면 (tools/robot/screen.sh)
state() { if "${@:2}"; then echo "  켜짐  $1"; else echo "  꺼짐  $1"; fi; }

stop_all() {      # stop_all [목록 파일]: 이것으로 켠 것만 끈다. 못 끈 것이 있으면 1
  local pids="${1:-$pids}"
  [ -s "$pids" ] || { echo "이것으로 켠 것이 없습니다"; return 0; }
  local pid began name left
  while read -r pid began name; do      # 번호가 다른 프로그램에 다시 쓰였으면 건드리지 않는다
    [ "$(ps -o lstart= -p "$pid" 2>/dev/null | tr -d ' ')" = "$began" ] && kill -INT -- "-$pid" 2>/dev/null && echo "끄는 중: $name"
  done < "$pids"
  for _ in $(seq 30); do      # 다 꺼질 때까지 최대 15초
    left=""; while read -r pid began name; do [ "$(ps -o lstart= -p "$pid" 2>/dev/null | tr -d ' ')" = "$began" ] && left="$left $name($pid)"; done < "$pids"
    [ -z "$left" ] && { rm -f "$pids"; echo "모두 껐습니다"; return 0; }; sleep 0.5
  done
  echo "아직 안 꺼졌습니다:$left   다시 끄기: tools/integrated/start.sh --stop"; return 1
}
steps=1; enter=""; rest=()
for o in "$@"; do case "$o" in --mix) ;; --all) steps="";; --steps) enter=1;; *) rest+=("$o");; esac; done
set -- "${rest[@]}"
case "${1:-}" in
  --status) if driver && ! linked; then echo "  끊김  로봇 드라이버 (켜져 있지만 로봇과 이어져 있지 않음. start.sh를 켜면 껐다 켠다)"; else state "로봇 드라이버" driver; fi; state "손목 카메라" camera; state "모델 (8792)" port 8792; port 8791 && state "휴지 모델 (8791)" port 8791; port 8793 && state "컵 모델 (8793)" port 8793; state "환자 화면 (8000)" screen; state "통합 프로그램" program; exit 0;;
  --stop)
    program && { echo "통합 프로그램이 켜져 있습니다. 먼저 그 터미널에서 q로 끝내세요"; exit 1; }
    stop_all; exit $?;;
esac
program && { echo "통합 프로그램이 이미 켜져 있습니다"; exit 1; }
for o in "$@"; do      # 잘못 친 옵션으로 드라이버가 켜지지 않게 먼저 본다
  case "$o" in --text|--mix|--check|--prepare|--voice|--heard|--measured|--step|휴지|컵|물|충전기) ;; *) echo "모르는 옵션입니다: $o (아무것도 켜지 않았습니다)"; exit 2;; esac
done

: > "$new"
todo=("로봇 드라이버" "손목 카메라" "모델"); mark=(); now=0      # 할 일 목록과 표시: ▶ 지금, ✓ 됨, ✗ 안 됨
alone=""; for o in "$@"; do case "$o" in --check|휴지|컵|물|충전기) alone=1;; esac; done
case " $* " in
  *" --prepare "*) ;;
  *" --check "*) todo+=("물건 자리 재기 (안 움직임)");;
  *) [ -n "$alone" ] || todo+=("환자 화면"); todo+=("통합 프로그램 (⚠ 팔이 움직임)");;
esac
board() {
  [ -n "$steps" ] || return 0
  echo; local i; for i in "${!todo[@]}"; do echo "  [${mark[$i]:- }] $((i + 1)). ${todo[$i]}"; done
}
tick() { mark[$1]="${2:-✓}"; }
pause() {      # pause <목록의 몇 번째(0부터)> <다음에 할 일> [ask]: 목록을 보인다. --steps이거나 ask면 Enter를 기다린다. 미리 눌린 Enter는 버린다 (그것이 '예'가 되지 않게)
  [ -n "$steps" ] || return 0
  now=$1; tick "$now" ▶; board
  [ -n "$enter${3:-}" ] || { echo "  $2"; return 0; }
  local a; if [ -t 0 ]; then while read -r -s -t 0.05 -n 1000 a; do :; done; fi
  read -rp "  다음: $2 (Enter = 계속, q = 그만) " a && [ -z "$a" ] && return 0
  echo; echo "여기서 그만둡니다. 켠 것은 켜 둡니다. 이어서: tools/integrated/start.sh   모두 끄기: tools/integrated/start.sh --stop"; exit 0
}
# 뒤에서 켜면 Ctrl+C 신호를 무시하는 채로 시작해 --stop이 듣지 않는다. env --default-signal로 되돌린다 (2026-12-29)
begin() {      # begin <이름> <기록 파일> <명령...>: 따로 묶어 켠다 (이 터미널의 Ctrl+C가 가지 않는다)
  echo "켜는 중: $1"
  setsid env --default-signal=INT,QUIT "${@:3}" < /dev/null > "$logs/$2.log" 2>&1 &
  sleep 0.3; echo "$! $(ps -o lstart= -p $! | tr -d ' ') $1" | tee -a "$new" >> "$pids"
}
ready() {      # ready <이름> <기록 파일> <최대 초> <확인 명령...>
  local end=$((SECONDS + $3))
  until "${@:4}"; do
    [ $SECONDS -lt $end ] || { tick "$now" ✗; board; echo "$1: $3초 안에 준비되지 않았습니다. 기록의 끝 ($logs/$2.log):"; tail -n 12 "$logs/$2.log"; [ -s "$new" ] && { echo "이번에 켠 것을 끕니다"; stop_all "$new"; }; exit 1; }
    sleep 0.5
  done
  echo "  준비됨: $1"
}
[ -f "$model/model.safetensors" ] || { echo "모델이 없습니다: $model (CUP_MODEL로 폴더를 지정하세요)"; exit 1; }
[ -z "$mix" ] || for m in "$tissue_model" "$cup_model"; do [ -f "$m/model.safetensors" ] || { echo "모델이 없습니다: $m"; exit 1; }; done
serve=(env -u PYTHONPATH venvs/smolvla/bin/python ros2_ws/src/bedside_vla/bedside_vla/policy_server.py)
env_ros() { bash -c 'source tools/robot/camera_env.sh > /dev/null 2>&1; '"$1"; }
stop_service() { env_ros 'timeout 8 ros2 service list --no-daemon 2>/dev/null | grep -q "^/dsr01/.*move_stop$"'; }
# 서비스 이름은 로봇과 끊긴 드라이버도 그대로 보인다. 진짜로 물어서 답이 와야 준비된 것이다 (2026-12-30: 전날 끊긴 드라이버를 "준비됨"으로 넘겨 run.py가 죽었다)
answers() { env_ros 'source "$HOME/cobot2_ws/install/setup.bash" > /dev/null 2>&1; timeout 8 ros2 service call /dsr01/dsr_controller2/motion/check_motion dsr_msgs2/srv/CheckMotion 2>/dev/null | grep -q "success=True"'; }
driver_ready() { stop_service && answers; }
picture() { env_ros 'timeout 6 ros2 topic echo --once --field width /wrist_camera/color/camera_info > /dev/null 2>&1'; }
gap=10      # 끈 드라이버가 망에서 사라질 때까지 (arm_driver.sh는 남아 있으면 켜지 않는다)
revive() {      # 켜져 있지만 로봇과 끊긴 드라이버는 끈다 (boot가 새로 켠다). 이어져 있으면 답이 늦어도 끄지 않는다: 팔이 움직이는 중일 수 있다
  driver && ! linked || return 0
  sleep 2; driver && ! linked || return 0      # 막 켜지는 중일 수 있어 한 번 더 본다
  answers && return 0
  local pid began name mine=""
  while read -r pid began name; do
    [ "$name" = "로봇 드라이버" ] && [ "$(ps -o lstart= -p "$pid" 2>/dev/null | tr -d ' ')" = "$began" ] && mine=$pid
  done < <(cat "$pids" 2>/dev/null)
  [ -n "$mine" ] || { tick 0 ✗; board; echo "로봇 드라이버가 켜져 있지만 로봇과 끊겼습니다. 여기서 켠 것이 아니라 끄지 않습니다. 켠 터미널에서 Ctrl+C로 끄고 다시 실행하세요"; exit 1; }
  echo "  로봇 드라이버가 로봇과 끊겨 있어 껐다 켭니다 (랜선과 로봇 전원도 확인하세요)"
  cp "$logs/driver.log" "$logs/driver.lost.log" 2>/dev/null      # 끊긴 까닭을 볼 수 있게
  kill -INT -- "-$mine" 2>/dev/null
  for _ in $(seq 30); do driver || { sleep "$gap"; return 0; }; sleep 0.5; done
  tick 0 ✗; board; echo "끊긴 로봇 드라이버가 꺼지지 않습니다. 다시 끄기: tools/integrated/start.sh --stop"; exit 1
}
boot() {
  case "$1" in
    driver) revive; driver || begin "로봇 드라이버" driver tools/robot/arm_driver.sh;;
    camera) camera || begin "손목 카메라" camera env CAM_FPS=30 tools/robot/camera_topic.sh;;
    model) port 8792 || begin "모델" model "${serve[@]}" --port 8792 --model "$model"
      [ -z "$mix" ] || { port 8791 || begin "휴지 모델" model_tissue "${serve[@]}" --port 8791 --model "$tissue_model"; port 8793 || begin "컵 모델" model_cup "${serve[@]}" --port 8793 --model "$cup_model"; };;
  esac
}
await() {
  case "$1" in
    driver) ready "로봇 드라이버" driver 60 driver_ready;;
    camera) ready "손목 카메라" camera 40 picture;;
    model) ready "모델" model 90 port 8792
      [ -z "$mix" ] || { ready "휴지 모델" model_tissue 90 port 8791; ready "컵 모델" model_cup 90 port 8793; };;
  esac
}
if [ -n "$steps" ]; then
  pause 0 "로봇 드라이버 켜기 (팔은 안 움직임)"; boot driver; await driver; tick 0
  pause 1 "손목 카메라 켜기"; boot camera; await camera; tick 1
  pause 2 "모델 켜기"; boot model; await model; tick 2
else      # 함께 켜고 기다린다
  for k in driver camera model; do boot $k; done
  for k in model camera driver; do await $k; done
fi
[ "${1:-}" = --prepare ] && { board; echo "다 켜졌습니다. 이어서: tools/integrated/start.sh"; exit 0; }
case "${1:-}" in --text) shift;; ""|--heard) set -- --voice "$@";; esac
[ -z "$mix" ] || set -- "$@" --mix      # 자리가 어디든 받게 위에서 빼 두었다가 여기서 넘긴다
if [ -z "$alone" ] && ! screen; then      # 재기만 하거나 하나만 하고 끝날 때는 화면과 이어지지 않는다
  port 8000 && { echo "8000번에 다른 환자 화면이 켜져 있습니다. 그것을 끄고 다시 켜세요 (그 화면의 [멈춤]은 이 프로그램에 닿지 않습니다)"; exit 1; }
  pause 3 "환자 화면 켜기"
  begin "환자 화면" screen tools/robot/screen.sh
  ready "환자 화면 http://127.0.0.1:8000" screen 30 port 8000
fi
if [ -n "$steps" ] && [ -z "$alone" ]; then
  tick 3
  pause 4 "⚠ 통합 프로그램 시작 (홈이 아니면 켜지자마자 홈으로 간다. 그다음 물건 자리를 재고, 못 하는 일을 알린다). 그 뒤로도 시키면 팔이 움직인다. 비상정지 옆에 있고, 팔 근처를 비웠는지 확인"
elif [ -n "$steps" ] && [[ " $* " != *" --check "* ]]; then
  pause 3 "⚠ 바로 팔이 움직인다: $*. 비상정지 옆에 있고, 팔 근처를 비웠는지 확인" ask      # 시키지 않아도 켜자마자 움직이는 것은 늘 묻는다
fi
trap : INT HUP TERM                                                  # Ctrl+C는 run.py가 받아 팔을 세운다
tools/robot/arm_run.sh tools/integrated/run.py "$@"; code=$?
trap '' INT HUP TERM                                                # 끄는 동안 Ctrl+C를 또 눌러도 끊기지 않게
if [[ " $* " == *" --check "* ]]; then      # 움직이지 않는다. 코드 1은 "할 수 없는 자리"이기도 하다
  echo "나머지는 켜 둡니다. 이어서: tools/integrated/start.sh   모두 끄기: tools/integrated/start.sh --stop"
else
  if [ $code != 0 ]; then
    echo "팔이 도중에 멈췄거나 오류로 끝났습니다 (코드 $code). 팔에 정지를 보내고 나머지도 끕니다"
    if ! tools/robot/arm_run.sh tools/robot/arm_halt.py && linked; then      # 로봇과 끊겼으면 남겨 둬도 정지를 보낼 수 없으니 끈다
      echo "⚠ 비상정지 버튼을 누르세요. 팔이 섰는지 몰라 드라이버를 끄지 않았습니다. 팔이 선 것을 눈으로 본 뒤: tools/integrated/start.sh --stop"; exit $code
    fi
  else
    echo "통합 프로그램이 끝나서 나머지도 끕니다"
  fi
  stop_all && for k in "로봇 드라이버:driver" "손목 카메라:camera" "모델:port 8792" "휴지 모델:port 8791" "컵 모델:port 8793" "환자 화면:screen"; do ${k#*:} && echo "  그대로 둠 (따로 켠 것): ${k%%:*}"; done
  [ $code = 0 ] || echo "  팔은 선 자리에 있습니다. 쥔 것이 있으면 받으세요. 팔과 홈 사이를 비우고 다시 켜면 바로 홈으로 갑니다 (⚠ 움직임): tools/integrated/start.sh"
fi
exit $code
