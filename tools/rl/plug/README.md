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
| `repeat.sh` | 시작 번호를 바꿔 3번 학습하고 채점 |
| `show.py` | 결과 그래프와 비교 영상 |
| `check.py` | 시뮬 확인 (`tools/tests/test_plug_sim.py`가 부른다) |

```bash
venvs/sim/bin/python tools/rl/plug/score.py --n 500                                       # 기존 방식
venvs/rl/bin/python tools/rl/plug/train.py --name try1 --steps 200000                 # 학습, 약 40분
venvs/rl/bin/python tools/rl/plug/score.py --n 500 --model logs/rl/plug/try1/best.zip  # 배운 모델
tools/rl/plug/repeat.sh v2 150000                                                         # 3번 학습과 채점, 약 1시간 50분
```

## 결과 (2026-12-28, 시뮬)

학습에 안 쓴 같은 500가지 조건. 구멍이 잰 자리에서 0~3mm 벗어나 있다.

| 방법 | 성공 | 성공했을 때 평균 시간 |
|---|---|---|
| 기존 방식 (`plug.py` 그대로) | 92.4% | 30.8초 |
| 기존 순서 + 막히면 옆으로 옮기기 | 99.2% | 32.3초 |
| 아무 데나 | 94.8% | 35.5초 |
| **강화학습 (3번)** | **99.6 / 99.6 / 99.2%** | **12.2 / 13.1 / 12.1초** |

![학습 곡선과 비교](result.png)

모델은 MLflow `plug-ppo` v1 (로봇 사용 승인 전).

성공률이 오른 것은 막혔을 때 옆으로 옮기는 동작 덕분이고, 강화학습의 이득은 시간이다. 꽂는 데 드는 힘은 1~6N으로 어림한 값이다 (실물에서 재지 않음).

로봇팔 전체, 카메라, 집기는 없다. 여기서 되는 것이 실물에서 된다는 증거는 아니다.
