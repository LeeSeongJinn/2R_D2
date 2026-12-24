# 집기·건네주기 (이전 프로그램을 그대로 옮긴 것)

시선 웹(`gaze_ui`)이 쓰는 로봇 서버 `tools/serve_robot.py`와 음성 컵 집기 `tools/pick_by_voice.py`.
2026-12-24에 `legacy/`에서 **코드를 바꾸지 않고 복사**했다. `robot` 노드와는 따로 도는 프로그램이고, ROS 패키지 빌드에 들어가지 않는다.

**상태: 모의 시험만 통과. 이 위치에서 실제 로봇으로는 아직 돌려 보지 않았다.** 확인되면 `legacy/`의 원본을 지운다.

## ⚠ 실행
`serve_robot.py`와 `pick_by_voice.py`는 **로봇을 움직인다.** 사람이 비상정지 옆에서 직접 실행한다.
사람을 보지 못하므로 작업 공간에 사람이 없어야 한다.

```
cd ros2_ws/src/bedside_robot/handover
source tools/robot_env.sh
python tools/pick_by_voice.py --slow   # 처음 한 번은 느리게 (serve_robot에는 --slow가 없다)
python tools/serve_robot.py --pick-only   # --dry-run 은 장비를 안 움직인다
```

## 원본에서 옮겨 와야 하는 것
파일 위치가 바뀌면서 `logs/`가 새로 생긴다. **전환하는 날의 섭취 기록을 복사하지 않으면 하루 음수 한도를 적게 센다.**

```
mkdir -p logs && cp ../../../../legacy/logs/fluid.jsonl ../../../../legacy/logs/nurse_calls.jsonl logs/
```

복사가 실패하면(파일 없음) 그날 섭취 기록이 정말 없는지 확인한다. 로봇 PC에만 있는 파일(가중치, 기록, 보정값)은 먼저 확인한다.

```
git status --short --ignored legacy/
```

환자 카드는 `config/patient_card.yaml`을 본다. 옮긴 뒤에는 `legacy/` 쪽 카드를 고쳐도 반영되지 않는다.
YOLO 가중치(`yolov8s-worldv2.pt`)는 git에 없다. 로봇 PC의 `legacy/`에 있으면 이 폴더로 복사한다 (없으면 처음 실행 때 내려받는다).

## 테스트 (장비 없이)
```
cd ros2_ws/src/bedside_robot/handover
env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m pytest -q tests
```
