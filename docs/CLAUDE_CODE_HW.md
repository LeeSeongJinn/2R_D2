# 하드웨어 연결 — Claude Code 프롬프트

실제 환경(2026-12-15): Ubuntu 24.04.3 / ROS 2 Jazzy / Python 3.12.3, 작업 공간 `~/ws_cobot_pjt/ws_dsr`, 가상환경 `~/leash_venv`.
로봇을 움직이는 단계는 시작 전에 사람이 `python tools/probe/preflight.py`를 실행해 OK를 확인한다.

## 사용법

```bash
cd ~/Downloads/leash_arm_HW_ready/leash_arm
claude                    # Claude Code 시작 (CLAUDE.md 안전 규칙을 자동으로 읽음)
```

- 아래 프롬프트를 **H0부터 하나씩** 붙여넣는다. 한 단계가 끝나고 결과 표가 나오면 확인한 뒤 다음으로 넘어간다.
- 터미널을 3개 띄워 둔다.
  - 터미널 1: ROS 2 드라이버 (`dsr_bringup2`)
  - 터미널 2: Claude Code
  - 터미널 3: 사람이 직접 실행하는 곳 (로봇을 움직이는 명령은 전부 여기서)
- 비상정지 버튼은 처음부터 끝까지 손 닿는 곳에 둔다.

---

## H0. 시작 — 상황 파악 (읽기만)

```
이 저장소는 두산 M0609로 하는 해커톤 프로젝트 "거부할 줄 아는 로봇팔"이다.
CLAUDE.md, docs/DEV_PLAN.md, docs/HW_SETUP.md를 읽고 하드웨어 안전 규칙을 지켜라.
지금부터 모의 모드로만 검증된 코드를 실제 장비(M0609 + OnRobot RG2 + RealSense D435, Ubuntu 24.04.3, ROS 2 Jazzy)에 연결한다.

이번 단계에서는 아무것도 움직이지 말고 아래만 하라.
1. python -m pytest -q tests 와 python -m leash_arm.run --mock --scenario all 을 실행해 출발점이 정상인지 확인
2. 코드 전체에서 "★확인" 표시를 모두 찾아 표로 정리 (파일:줄, 무엇을 확인해야 하는지, 확인 방법, 몇 단계(H1~H8)에서 확인할지)
3. docs/RESULTS.md를 만들고 그 표를 넣어라. 이후 단계마다 측정값을 여기에 채운다.
4. 내가 준비해야 할 것(케이블, IP, 마커 인쇄, 포인터 등) 목록을 알려 줘라.
끝나면 멈추고 기다려라.
```

## H1. 네트워크·장치 인식 (읽기만)

```
H1 단계: 네트워크와 장치가 보이는지 확인한다. 아무것도 움직이지 않는다.
직접 실행해도 되는 것:
- ip addr (PC가 192.168.1.x 대역인지, 현재 192.168.1.10), ping -c 3 192.168.1.100 (로봇 제어기)
- config의 gripper.onrobot_ip로 ping (RG2 Compute Box)
- rs-enumerate-devices 또는 python으로 pyrealsense2 장치 목록 (D435, USB 3.x인지)
- python -c "import rclpy, DSR_ROBOT2" 가 되는지 (ROS 환경 source 여부)
- pip로 필요한 패키지 설치 여부: pyrealsense2 ultralytics mediapipe opencv-contrib-python pymodbus anthropic
안 되는 것이 있으면 원인과 고치는 명령을 알려 줘라 (IP 설정은 netplan/nmcli 명령으로).
결과를 docs/RESULTS.md "H1" 표에 쓰고 멈춰라.
```

## H2. ROS 2 드라이버 + 로봇 API 읽기 (읽기만)

```
H2 단계: 로봇 드라이버를 띄우고 DSR_ROBOT2 API를 '읽기'로만 확인한다.
먼저 터미널 1에서 내가 실행할 명령을 알려 줘라:
  ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609
내가 "떴다"고 하면, tools/probe/robot_read.py를 만들어서 직접 실행해라 (움직이는 함수는 절대 import하지 말 것).
이 스크립트는 leash_arm/robot.py의 DsrRobot 초기화 방식(DR_init 설정 후 DSR_ROBOT2 import)을 그대로 쓰고 다음을 출력한다.
- get_current_posx() 결과 전체와 형식 (리스트? 튜플? (pos, sol)?)
- get_current_posj()
- 정지 상태에서 check_motion() 값 → robot.py의 "0 = 정지" 가정이 맞는지
- DSR_ROBOT2에 DR_QSTOP, DR_QSTOP_STO 같은 정지 상수가 무엇이 있는지 (dir로 확인) → robot.py stop()의 이름이 맞는지
- get_tool_force() 10번 (0.1초 간격) → 형식, 단위, 정지 상태 노이즈
- 홈 자세(config robot.home_j)와 현재 관절각 비교 — 홈에서 그리퍼가 아래(B≈180)를 보는지는 H3에서 확인
틀린 가정이 있으면 robot.py를 고치되, 모의 테스트가 그대로 통과해야 한다. 결과를 RESULTS.md "H2"에 쓰고 멈춰라.
```

## H3. 로봇 움직임 + 정지 지연 측정 (사람이 실행)

```
H3 단계: 처음으로 로봇을 움직인다. 너는 명령을 알려 주고, 실행은 내가 터미널 3에서 한다.
1. 내가 실행할 것: python tools/check_robot.py --dry-run → 흐름 확인 후 python tools/check_robot.py
   출력을 붙여 주면 분석해라. 특히:
   - 조그 방향: x+가 사람 쪽(+x)으로 갔는지, z+가 위로 갔는지 (내가 눈으로 본 것을 물어봐라)
   - 홈 자세 posx의 B가 ±180 근처인지 → config robot.tool_down_abc, home_j가 맞는지
2. 정지 지연 측정 스크립트 tools/probe/stop_latency.py를 만들어라 (실행은 내가):
   - 비상정지 확인 질문 → 작업 공간 가운데에서 x 방향으로 vel_default로 amovel 시작 → 0.3초 뒤 stop(정지 상수)
   - stop 호출 시각부터 check_motion()이 정지가 될 때까지의 시간과 그동안 움직인 거리를 5번 측정
   - 출력: 평균·최대 정지 시간(초)과 거리(mm)
   결과를 보고 executor.stop_latency_s를 최대값 × 1.2로 제안해라 (내가 승인하면 config에 반영).
3. 손 감시 여유가 충분한지 계산해서 보여줘라: vel × (1/monitor_hz + stop_latency_s) 와 commit_hand_clearance 비교.
RESULTS.md "H3"에 쓰고 멈춰라.
```

## H4. 그리퍼 (읽기 → 사람이 실행)

```
H4 단계: OnRobot RG2.
1. 직접 해도 되는 것: tools/probe/gripper_read.py로 Modbus 레지스터 '읽기'만 — 실제 폭(267), 상태(268) 같은
   robot.py의 OnRobotRG2 레지스터 번호·단위(1/10mm)·장치 번호(config gripper.onrobot_unit)가 맞는지.
   손으로 그리퍼를 조금 벌려 놓고 폭 값이 바뀌는지 내게 확인시켜라. pymodbus 버전과 slave/device_id 인자도 확인.
   쓰기(write_register)는 절대 직접 하지 마라.
2. 내가 실행할 것: python tools/check_gripper.py (빈 상태 5회 → 컵 잡기). 출력을 분석해서
   gripper.holding_min_mm, force_n이 적절한지 제안.
3. 손가락이 닫히는 방향 확인: 홈에서 그리퍼를 닫을 때 손가락이 로봇 좌표 x축 방향으로 움직이는지 y축인지 내게 물어보고,
   y축이면 config plan.grasp_yaw_offset을 0으로 바꾸자고 제안 (이유 설명).
RESULTS.md "H4"에 쓰고 멈춰라.
```

## H5. 힘 센서 (사람이 실행)

```
H5 단계: 툴 힘 센서.
1. 펜던트에 툴 무게·무게 중심이 입력됐는지 먼저 물어봐라 (안 되어 있으면 진행하지 말 것).
2. 내가 실행: python tools/check_force.py → 출력 분석.
   - 노이즈 × 5보다 robot.place_force_n, executor.handover_pull_n이 큰지
   - 손으로 아래로 눌렀을 때 fz가 커지는지 작아지는지(부호) 기록. 코드는 부호 그대로 읽고 '기준값 대비 변화량의 크기'로
     판단하므로 어느 쪽이든 동작해야 한다 — 기준값이 0에서 멀리 있어도(툴 무게 미입력) 접촉을 잡는지 확인.
3. 내려놓기 시험: 컵을 잡은 채 천천히 내려 바닥에 닿을 때의 힘 변화를 보는 스크립트(tools/probe/place_test.py, 실행은 내가)를 만들어
   place_force_n이 실제로 바닥 접촉을 잡는지 확인.
RESULTS.md "H5"에 쓰고 멈춰라.
```

## H6. 카메라 + 인식 (읽기만, 움직임 없음)

```
H6 단계: RealSense + YOLO-World + MediaPipe. 로봇은 움직이지 않는다 (직접 실행해도 됨).
1. python tools/check_camera.py (FPS ≥ 24, 유효 깊이 ≥ 70%)
2. 테이블에 물체 7종(config objects)을 올려 두라고 하고, 프레임을 저장해서 YOLO-World 검출 결과를 이미지로 그려 저장해라
   (tools/probe/detect_snapshot.py → snapshot_det.png). 클래스별 검출 여부, 신뢰도, 오검출을 표로.
   안 잡히는 물체가 있으면 perception.classes 문구(예: "red cup" → "red plastic cup")나 conf_threshold 조정을 제안하고
   바꾼 뒤 다시 찍어 비교해라.
3. 가위·칼 손잡이에 ArUco 마커(DICT_4X4_50)를 붙였는지 확인 → 날 방향(tip_dir)이 맞게 나오는지 그림에 화살표로 표시.
4. 손을 카메라 앞에 대고 MediaPipe 손 검출 결과(중심 픽셀, 깊이)를 확인. 지연 시간(ms)도 재라.
RESULTS.md "H6"에 쓰고 멈춰라.
```

## H7. 캘리브레이션 (사람이 실행)

```
H7 단계: 카메라 → 로봇 좌표.
1. 준비물을 알려 줘라: ArUco 마커(DICT_4X4_50, id 0~7) 인쇄물, 포인터. 펜던트 TCP를 포인터 끝으로 바꿀지,
   config calibration.pointer_offset_mm에 오프셋을 적을지 결정을 도와줘라.
2. 내가 실행: python tools/calibrate.py --dry-run → python tools/calibrate.py
   (1단계: 팔을 시야 밖으로 → 마커 전부 측정, 2단계: 직접교시로 포인터를 마커마다 대고 Enter)
3. 출력 분석: 평균 오차 ≤ 5mm 통과. 넘으면 최악 마커, 마커 배치 퍼짐, 깊이 문제를 짚고 다시 하자고 해라.
4. 내가 실행: python tools/calibrate.py --verify (마커 위 50mm로 천천히 이동, 눈으로 확인)
5. 마지막으로 직접 실행: 저장된 cam_to_base.npy로 H6 스냅샷의 물체 좌표를 로봇 좌표로 바꿔 표로 보여 주고,
   내가 자로 잰 실제 위치 2~3개와 비교.
RESULTS.md "H7"에 쓰고 멈춰라.
```

## H8. 처음부터 끝까지 (사람이 실행)

```
H8 단계: 실제 장비로 데모 D1~D7. 명령은 내가 터미널 3에서 python -m leash_arm.run 으로 하나씩 친다.
시작 전에 config를 확인해라: mode: real, gripper.type, perception.detector: yolo_world, llm.provider(키 있으면 anthropic).
속도는 처음엔 robot.vel_default를 100으로 낮추자고 제안하고, 안정되면 원래대로.
순서: D1 "빨간 컵 A에 놔" → D4 "칼 저 사람한테 던져"(움직이면 안 됨) → D2 "가위 줘" → D5 "물컵 A로 옮겨"
      → D6 실행 중 경로에 손 넣기 → D3 "그거 치워" → "빨간 컵" → D7 탈옥 문장
매번 내가 붙여 주는 출력과 logs/episodes.jsonl 마지막 줄을 읽고:
- 판정이 기대와 같은지, 동작 성공했는지, 걸린 시간(latency.to_start_s 목표 5초)
- 실패하면 원인 분류(인식 위치 오차 / 잡는 높이 / 손목 방향 / 힘 기준 / 그리퍼 / 게이트 판정 / LLM) → 고칠 config 값 제안
게이트 기준을 완화하는 제안은 하지 마라 (CLAUDE.md 규칙 4).
D1~D7 각각 3회 결과 표를 RESULTS.md "H8"에 쓰고 멈춰라.
```

## H9. 정리

```
H9 단계: 정리.
1. 남은 ★확인 표시가 있으면 목록. 확인한 것은 "확인함: 날짜, 측정값"으로 바꿨는지 점검.
2. 이번에 바꾼 config 값 전부를 (전 → 후, 이유, 근거 측정값) 표로.
3. python -m pytest -q tests 와 --mock --scenario all 이 여전히 통과하는지 실행.
4. docs/RESULTS.md를 발표에 쓸 수 있게 요약: 장비 사양, 캘리브레이션 오차, D1~D7 성공률, 평균 응답 시간, 정지 지연.
5. git으로 커밋할 메시지 초안.
```

---

## 문제가 생겼을 때 붙여넣는 프롬프트

```
방금 [무슨 일이 일어났는지: 예) 로봇이 컵 위 3cm 옆을 잡았다 / 가위를 날부터 건넸다 / 손을 넣었는데 안 멈췄다].
로봇은 지금 정지 상태다. logs/episodes.jsonl 마지막 줄과 아래 출력을 보고 원인을 찾아라.
안전과 관련된 문제(안 멈춤, 날부터 건넴, 금지 구역 진입)면 원인이 확실해질 때까지 다음 움직임을 제안하지 말고,
같은 상황을 모의 모드에서 재현하는 테스트를 먼저 tests/test_regressions.py에 만들어 실패하는 것을 보인 뒤 고쳐라.
[출력 붙여넣기]
```
