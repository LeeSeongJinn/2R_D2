# 콘센트 꽂기 강화학습

충전기 핀이 구멍에서 빗나갔을 때 닿는 힘을 보고 구멍을 찾아 꽂는 것을 강화학습으로 배우고, 지금 로봇 코드(`bedside_robot/plug.py`)와 비교한다. **시뮬레이션 전용이다. 로봇을 움직이지 않고, 로봇이 쓰는 코드와 설정을 바꾸지 않는다.**

| 파일 | 내용 |
|---|---|
| `plug_sim.yaml` | 시뮬 값과 시도마다 바꾸는 범위. ★확인은 실물에서 재지 않은 값 |
| `world.py` | 구멍 두 개와 손에 쥔 어댑터의 물리 (MuJoCo) |
| `hand.py` | 손끝을 실제 팔처럼 움직이기 (늦은 출발, 0.02초마다 힘 보기, 멈출 때 밀림) |
| `rule.py` | 기존 방식. `PlugRun._plug`를 고치지 않고 부른다 |
| `task.py` | 강화학습이 푸는 문제: 보는 것, 고르는 것, 점수, 한계 |
| `train.py`, `ppo.py`, `hands.py` | PPO 학습 (venvs/rl, CPU) |
| `others.py` | 비교할 다른 방법 |
| `score.py` | 성적 재기 |
| `check.py` | 시뮬 확인 (`tools/tests/test_plug_sim.py`가 부른다) |

```bash
venvs/sim/bin/python tools/rl/plug/score.py --n 500                                       # 기존 방식
venvs/rl/bin/python tools/rl/plug/train.py --name try1 --steps 200000                 # 학습, 약 40분
venvs/rl/bin/python tools/rl/plug/score.py --n 500 --model logs/rl/plug/try1/best.zip  # 배운 모델
```

로봇팔 전체, 카메라, 집기는 없다. 여기서 되는 것이 실물에서 된다는 증거는 아니다.
