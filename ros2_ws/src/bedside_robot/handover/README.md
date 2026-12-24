# 집기·건네주기 (이전 프로그램을 그대로 옮긴 것)

시선 웹(`gaze_ui`)이 쓰는 로봇 서버 `tools/serve_robot.py`와 음성 컵 집기 `tools/pick_by_voice.py`.
2026-12-24에 `legacy/`를 없애면서 이전 코드를 **바꾸지 않고 전부** 여기로 옮겼다 (집기 프로그램, 모의 데모 `leash_arm.run`, 점검 도구, 테스트). `robot` 노드와는 따로 도는 프로그램이고, ROS 패키지 빌드와 `colcon test`에 들어가지 않는다.

**상태: 모의 시험만 통과. 이 위치에서 실제 로봇으로는 아직 돌려 보지 않았다.** 문제가 있으면 git 이력에서 `legacy/`를 되살릴 수 있다.

## ⚠ 실행
`serve_robot.py`와 `pick_by_voice.py`는 **로봇을 움직인다.** 사람이 비상정지 옆에서 직접 실행한다.
사람을 보지 못하므로 작업 공간에 사람이 없어야 한다.

```
cd ros2_ws/src/bedside_robot/handover
source tools/robot_env.sh
python tools/pick_by_voice.py --slow   # 처음 한 번은 느리게 (serve_robot에는 --slow가 없다)
python tools/serve_robot.py --pick-only   # --dry-run 은 장비를 안 움직인다
```

## 옛 `legacy/`에 남은 로컬 파일 옮기기
git에 없는 파일(섭취 기록, 가중치, 녹화)은 pull해도 옛 `legacy/` 폴더에 남는다. 파일 위치가 바뀌면서 `logs/`가 새로 생긴다. **전환하는 날의 섭취 기록을 복사하지 않으면 하루 음수 한도를 적게 센다.**

**`serve_robot`·`pick_by_voice`를 끈 상태에서** 한다. 대상 파일이 이미 있으면 덮어쓰지 않는다(덮어쓰면 섭취 기록이 사라져 한도를 적게 센다). `-n`은 있는 파일을 건너뛰므로, 양쪽에 다 있으면 비교해서 빠진 줄만 손으로 합친다.

```
mkdir -p logs && cp -n ../../../../legacy/logs/*.jsonl logs/
```

복사가 실패하면(파일 없음) 그날 섭취 기록이 정말 없는지 확인한다. 로봇 PC에만 있는 파일(가중치, 기록, 보정값)은 먼저 확인한다.

```
git status --short --ignored legacy/
```

환자 카드는 `config/patient_card.yaml`을 본다.
YOLO 가중치(`yolov8s-worldv2.pt`)는 git에 없다. 로봇 PC의 `legacy/`에 있으면 이 폴더로 복사한다 (없으면 처음 실행 때 내려받는다).

녹화와 학습 결과가 `legacy/data`에 있으면 **녹화·학습이 돌고 있지 않을 때** 이 폴더의 `data/`로 옮긴다.

```
mkdir -p data && mv -n ../../../../legacy/data/* data/
```

## 테스트 (장비 없이)
```
cd ros2_ws/src/bedside_robot/handover
env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m pytest -q tests
```
