#!/usr/bin/env bash
# 시작 번호를 바꿔 3번 학습하고, 매번 학습에 안 쓴 500번으로 채점한다 (시뮬, CPU). 로봇을 움직이지 않는다.
#   tools/rl/plug/repeat.sh <이름> [누르기 횟수]      결과: logs/rl/plug/<이름>_s0, _s1, _s2 와 같은 이름의 .jsonl
set -eu
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
P="env -u PYTHONPATH venvs/rl/bin/python"
for s in 0 1 2; do
  n="$1_s$s"
  echo "=== $n $(date +%H:%M)"
  $P tools/rl/plug/train.py --name "$n" --steps "${2:-150000}" --seed "$s"
  $P tools/rl/plug/score.py --n 500 --model "logs/rl/plug/$n/best.zip" --out "logs/rl/plug/$n.jsonl"
done
echo "=== 끝 $(date +%H:%M)"
