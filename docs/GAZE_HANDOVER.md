# 시선으로 고르면 로봇이 집어서 손에 건네주기

> 2026-12-30: 이 문서의 시선 웹 `gaze_ui`는 지웠다. 지금 눈으로 고르는 화면은 `frontend/patient`이다 (docs/SETUP.md "눈으로 고르기 모드"). 아래는 기록이다.

> 2026-12-24: 로봇 서버는 `ros2_ws/src/bedside_robot/handover/`에서 실행한다 (그 폴더의 README). 아래 `tools/...` 경로는 그 폴더 기준이다.

> 2026-12-23: 저장소 구조가 바뀌어 이 문서의 `tools/`, `leash_arm/`, `tests/`, `config.yaml` 경로는 `ros2_ws/src/bedside_robot/handover/` 폴더 안에 있다. 로봇 쪽 명령은 `cd ros2_ws/src/bedside_robot/handover` 후 실행한다.


환자가 시선 웹(`gaze_ui/`)에서 물건을 3초 보고 "예"를 고르면, 로봇이 손목 카메라로 그 물건을 찾아 집은 뒤 손에 건네준다.

```
시선 PC (gaze_ui/web/app.py)  ──HTTP──▶  로봇 PC (tools/serve_robot.py)  ──ROS 2──▶  M0609 + RG2 + D435
   POST /fetch {"item": "컵"}              찾기 → 잡기 → 건네줄 곳 → 위로 3N 들면 열기 → 홈
   POST /stop  (멈춤 버튼)                  움직이는 중이면 바로 멈춤
   GET  /state (0.4초마다)                  환자 화면에 진행 상황 표시
```

## 정한 것 (2026-12-23, LeeSeongJinn)
- 환자의 "예"만으로 출발한다. 시작할 때의 조작자 확인 질문(비상정지, 홈)은 그대로 묻는다
- 건네줄 곳: `config.yaml`의 `wrist.handover_xyz` (베이스 기준 +x와 +y 사이). 속도 `wrist.vel_handover` 50mm/s
- 사람이 물체를 위로 `wrist.handover_lift_n` 3N 이상을 `handover_hold_s` 0.2초 동안 주면 연다. 아래로 누르거나 순간 튀는 값은 무시
- `handover_timeout_s` 20초 안에 안 받으면 집었던 자리에 돌려놓는다
- 웹 멈춤 버튼: 빨간 버튼을 0.8초 보거나, 클릭하거나, Space를 누른다
- 움직인 뒤 멈추거나 오류가 나면 웹 요청을 더 받지 않는다. 로봇 터미널에서 사람이 Enter → y를 눌러야 정리(내려놓기·홈)하고 다시 받는다
- 환자 판단(금식 카드, `--patient`)은 아직 연결하지 않았다

## 안전 (꼭 읽기)
- 손목 카메라라 **움직이는 동안 손을 보지 못한다**. 기존 파이프라인은 이 때문에 건네주기를 거부한다(`pipeline.py`). 이 경로는 그 규칙을 끄지 않고 따로 만든 것이다
- 막는 것: 규칙 게이트(TaskGate), 계획 검사(ActionGate: 작업 공간·금지 구역·속도), 이동 중 힘 감지 정지(`robot.place_force_n`), 웹 멈춤, Ctrl+C
- 막지 못하는 것: 가는 길에 손이 들어오는 것. **비상정지 버튼 옆에 사람이 항상 있어야 한다**
- 처음에는 `wrist.vel_handover`를 더 낮추고, 빈 그리퍼로 건네줄 곳 위치만 먼저 확인한다

## 장비에서 확인할 것 (★확인)
1. 위로 들 때 힘의 부호 (로봇을 움직이지 않는다):
   ```bash
   python3 tools/probe/lift_sign.py
   ```
   결과대로 `wrist.handover_up_sign`을 1 또는 -1로
2. `wrist.handover_xyz`: 환자 손이 닿는 곳. 금지 구역(x ≥ 920)과 작업 공간 안이어야 설정 검사를 통과한다
3. 노이즈: `tools/check_force.py`의 표준편차보다 3N이 충분히 큰지

## 실행
로봇 PC (사람이 비상정지 옆에서 직접):
```bash
source ~/leash_venv/bin/activate && source tools/robot_env.sh
python tools/serve_robot.py                       # 같은 PC의 시선 웹만 받는다 (127.0.0.1:8765)
ROBOT_TOKEN=정한글자 python tools/serve_robot.py --host 0.0.0.0   # 시선 PC가 따로 있을 때
```
시선 PC:
```bash
GAZE_ROBOT_URL=http://127.0.0.1:8765 ./gaze_ui/run_gpu.sh --engine kkrausse
GAZE_ROBOT_URL=http://로봇PC:8765 GAZE_ROBOT_TOKEN=정한글자 ./gaze_ui/run_gpu.sh --engine kkrausse
```
웹 물건 이름은 로봇에 등록된 이름(`wrist.targets`)을 포함해야 한다. 대시보드의 로봇 표시에 "로봇에 없는 물건"이 나오면 맞춘다.

장비 없이 연결만 시험 (모의 로봇, 직접 실행해도 됨):
```bash
python tools/serve_robot.py --dry-run
python -m pytest -q tests/test_serve_robot.py
```

## 기록
`logs/serve_robot.jsonl`: 작업마다 물건, 결과(handed, returned, missed, refused, cancelled, stopped, error, recovered), 걸린 시간, 안내문.

## 아직 없는 것
- 휴지 등 새 물체 등록 (YOLO-World `wrist.classes`/`targets` 또는 학습 모델). 컵은 실물 검출을 아직 확인하지 않았다
- 환자 판단 연결
- 이동 중 손 감시 (고정 카메라)
