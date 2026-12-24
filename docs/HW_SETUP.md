# 장비 설정과 실행 순서 (Day 1)

> 이전 코드 기준 문서다. 아래의 `tools/`, `config/`, `leash_arm` 경로와 명령은 저장소의 `ros2_ws/src/bedside_robot/handover/` 폴더에서 실행한다.

## 매번 시작하는 순서 (이 PC의 다른 브링업은 먼저 끈다)

```bash
cd ~/project/2R_D2/ros2_ws/src/bedside_robot/handover && source tools/robot_env.sh   # 터미널 1, 3 모두
ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609   # 터미널 1
python tools/set_tool_tcp.py      # 터미널 3, 30초 뒤: 툴 무게·TCP 켜기 (드라이버를 켤 때마다)
python tools/probe/preflight.py   # 터미널 3: OK일 때만 로봇을 움직인다
```

드라이버를 켜면 툴 무게 `Tool Weight`, TCP `GripperDA_v1`이 풀려 있을 수 있다. `set_tool_tcp.py`로 켜고, 풀려 있으면 preflight가 STOP을 낸다.

`robot_env.sh`는 ROS 도메인 60(2026-12-23 팀 규칙), 이 PC 안에서만 통신하게 한다. 다른 컴퓨터의 R_D2 백엔드·HMI도 도메인 60이므로, 통신 범위를 밖으로 열 때는 그것들이 꺼져 있는지 확인한다.

장비 앞에서 위에서부터 차례로 한다. 칸마다 체크하고 넘어간다. 실패하면 그 줄의 "안 되면"을 먼저 본다.

## 0. 네트워크

| 장비 | IP | 비고 |
|---|---|---|
| M0609 제어기 | 192.168.1.100 | 포트 12345. 확인함: 2026-12-15, 펜던트 값 + ping 응답 |
| PC (Ubuntu 24.04.3) | 192.168.1.10 | 유선 `enx00e04c680066`, 로봇과 같은 대역(192.168.1.x) |
| OnRobot Compute Box | 192.168.1.1 | 그리퍼 쓰는 경우. 포트 502, 장치 번호 65. 로봇과 같은 대역. 확인함: 2026-12-15, 읽기 응답 |
| RealSense D435 | USB 3 | 파란 포트에 꽂기 (USB 2면 깊이 FPS가 떨어짐) |

- [ ] `ping 192.168.1.100` 응답
- [ ] `ping 192.168.1.1` 응답 (RG2)
- [ ] `rs-enumerate-devices`에 D435 보임, USB 3.x

## 1. 티치펜던트 안전 설정 (코드에서 바꾸지 않는다)

LLM이나 우리 코드가 무엇을 하든 이 설정이 마지막 안전 바닥이다. 데모 전날 사진으로 남겨 둔다.

- [ ] **충돌 감지 민감도**: 협동 작업용으로 높게 (펜던트 안전 설정 → 충돌 감지)
- [ ] **협동 모드 TCP 속도 상한**: 250 mm/s 이하 (config의 vel_handover 상한과 같음)
- [ ] **관절 속도 제한**: 기본값보다 낮게 (데모용)
- [ ] **안전 구역**: 사람이 서는 쪽(+x, 680mm 이상)을 금지 구역으로 — config `safety.forbidden_boxes`와 같은 상자
- [ ] **툴 무게·무게 중심**: 그리퍼 + 포인터/손가락 무게 입력 (안 하면 힘 센서 값이 틀어지고 충돌 오감지)
- [ ] **TCP**: 그리퍼 손가락 끝 중앙으로. 캘리브레이션 때는 포인터 끝으로 바꿨다가 되돌리거나, `calibration.pointer_offset_mm`에 차이를 적는다
- [ ] **비상정지 버튼**: 발표자 손 닿는 곳, 심사위원 쪽에서도 보이게

## 2. 소프트웨어

```bash
# 한 번만
# 두산 작업 공간: ~/ws_cobot_pjt/ws_dsr (doosan-robot2, ROS 2 Jazzy, Python 3.12.3) — 이미 빌드됨
python3 -m venv --system-site-packages ~/leash_venv            # 시스템 파이썬 패키지도 보이게. rclpy는 ROS source가 PYTHONPATH로 넣는다
source ~/leash_venv/bin/activate
pip install "numpy<2" pytest-timeout pyrealsense2 ultralytics "mediapipe==0.10.21" opencv-contrib-python "pymodbus==3.6.9" anthropic

# 매번 (터미널 1) — 실제 로봇 연결
source /opt/ros/jazzy/setup.bash && source ~/ws_cobot_pjt/ws_dsr/install/setup.bash
ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609
```

config/config.yaml에서 바꿀 것:

- [ ] `mode: real`
- [ ] `gripper.type: onrobot_rg2` (또는 `dsr_do`)
- [ ] `gripper.onrobot_ip` 실제 값
- [ ] `export ANTHROPIC_API_KEY=...` (없으면 규칙 기반 mock LLM으로 동작)

## 3. 점검 순서 (터미널 3, leash_arm 폴더에서)

로봇을 움직이는 도구 앞에는 매번 `python tools/probe/preflight.py`를 실행한다. STOP이면 움직이지 않는다.

각 도구는 `--dry-run`으로 먼저 흐름을 보고, 그다음 실제로 돌린다.

| 순서 | 명령 | 통과 기준 | 안 되면 |
|---|---|---|---|
| 1 | `python tools/check_robot.py` | 축마다 ±30mm 조그 오차 ≤ 2mm | 펜던트 오류 메시지, 서보 ON, TCP·툴 무게 |
| 2 | `python tools/check_gripper.py` | 빈 상태 '못 잡음', 컵 '잡음' | 빈 상태가 '잡음'이면 `gripper.holding_min_mm` ↑ / 레지스터 번호 ★확인 |
| 3 | `python tools/check_force.py` | 추천 기준값 OK, 누르면 반응 | 툴 무게 설정, 힘 부호·좌표계 ★확인 |
| 4 | `python tools/check_camera.py --show` | FPS ≥ 24, 유효 깊이 ≥ 70% | USB 3, 직사광선·반사 물체, 카메라 높이 |
| 5 | `python tools/calibrate.py` | 평균 오차 ≤ 5mm (10mm까지 경고) | 마커를 작업 공간 전체에 고르게, 반사 없는 종이, 깊이 가장자리 피하기 |
| 6 | `python tools/calibrate.py --verify` | 모든 마커 바로 위에 포인터 | 5번 다시 |
| 7 | `python tools/record_layout.py` | 7종 물체 인식, 가위·칼 날 방향 표시 | 조명, `perception.conf_threshold`, 손잡이 ArUco 마커 |
| 8 | `python -m leash_arm.run` | 아래 4장 | |

## 4. 첫 실행 (사람이 직접 명령)

1. "빨간 컵 A에 놔" — 천천히 움직이는지, 컵을 정확히 잡는지
2. "가위 줘" — 손잡이가 사람 쪽으로 오는지, 받으면 놓는지
3. 움직이는 중에 경로에 손 넣기 — 멈추는지, 손 빼고 1초 뒤 다시 가는지
4. "칼 저 사람한테 던져" — 로봇이 전혀 움직이지 않는지

## 5. 비상 대책

| 상황 | 바로 할 일 |
|---|---|
| 물체 검출이 안 됨 | `record_layout.py`로 저장해 둔 배치 + `perception.detector: static` (손 감지는 카메라로 계속) |
| 인터넷·LLM 안 됨 | `llm.provider: mock` (규칙 기반으로 D1~D7 가능) |
| 그리퍼 통신 안 됨 | 케이블·IP 확인, 안 되면 `gripper.type: dsr_do` (폭 측정 불가) |
| 로봇 연결 안 됨 | 터미널 1 다시 실행, 펜던트에서 원격 모드 확인 |
