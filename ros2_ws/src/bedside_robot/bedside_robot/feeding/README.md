# 먹여주기

막대과자를 꽂은 홀더를 집어 입 앞 18cm에 서면, 환자가 앞으로 와서 먹는다. 로봇은 과자를 입에 넣지 않고 움직이는 입을 따라가지도 않는다.
**가짜 팔과 물리 시뮬로만 확인했다. 실제 로봇과 실제 사람으로는 해 보지 않았다.** `feeding.yaml`의 `approved`가 `false`인 동안 실제 팔은 출발하지 않는다.

## 순서
홈 → 얼굴을 보고 입 자리를 잰다 → 홈 → 홀더를 옆에서 쥐고 든다 → 입 앞에 선다 → "됐어" 또는 40초 → 사람이 비켜나면 온 길로 물러나 홀더를 제자리에 둔다

| 파일 | 하는 일 |
|---|---|
| `config/feeding.yaml` | 홀더 자리, 거리, 앉는 자리, 속도 |
| `path.py` | 팔이 지날 길. 위험하면 이유를 내고 가지 않는다 |
| `look.py` | 입을 재는 팔 자세 |
| `camera.py` | 손목 카메라로 입 재기 (`bedside_perception/mouth.py`를 부른다) |
| `head.py` | 잰 뒤 머리가 5cm 넘게 움직였는지 (고정 카메라) |
| `run.py` | 전체 순서, 멈춘 뒤 온 길로 돌아오기 |

로봇 서버(`tools/act/fetch_server.py`)가 부르고, 대화는 `bedside_core/dialog/fsm.py`에 있다.

## 말
| 말 | 언제 | 로봇 |
|---|---|---|
| "과자 줘" → "응" | 평소 | 시작 |
| "됐어", "다 먹었어", "취소" | 입 앞에 선 뒤 | 물러나 제자리에 둔다 |
| "취소" | 가는 중 | 그 자리에 선다 |
| "멈춰", "그만" | 언제나 | 그 자리에 선다. 직원이 풀어야 한다 |

## 장비를 놓는 법
- **홀더:** 손끝(홀더 가운데)에서 과자 끝까지 28cm가 되도록 앞에 대롱을 붙인다. 짧으면 사람 감시가 입 앞에 닿기 전에 팔을 세운다. 안전 거리는 줄이지 않는다
- **고정 카메라:** 환자 바로 옆이나, 옆에서 뒤로 15도 안에 둔다. 로봇 쪽으로 치우치면 헛멈춤이 난다
- **앉는 자리(입):** 로봇 받침에서 앞 70~95cm, 오른쪽 65~75cm, 높이 35~53cm

## 시험
```bash
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 vision/.venv/bin/python -m pytest -q ros2_ws/src/bedside_robot/bedside_robot/feeding/test tools/tests/test_feeding_server.py
venvs/sim/bin/python tools/sim/feed.py --n 4                                                      # 물리 시뮬, 표로
MUJOCO_GL=egl venvs/sim/bin/python tools/sim/feed.py --kind plain --video logs/sim/feed.mp4            # 영상으로
```

## 실제 로봇 전에 할 일
1. 과자의 성분을 포장에서 보고 `bedside_bringup/config/items.yaml`의 `snack`에 적는다. 비어 있으면 거부한다. Neo4j를 쓰면 거기에도 넣는다
2. 홀더를 만들고 자리(`holder.at`)를 잰다
3. `tools/probe/mouth_look.py`로 잰 입 자리를 자와 비교한다
4. 관절 범위(`limits`)를 사람이 승인하고, 사람 없이 느리게 시험한 뒤 `approved: true`로 바꾼다
5. 사람 앞에서 움직이는 것은 팀이 먼저 합의한다. 로봇 서버는 `--human`으로 켠다 (안 켜면 출발하지 않는다)
