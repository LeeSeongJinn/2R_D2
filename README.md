# 2R_D2
시선 추적 기반 중환자실 환자 일상 보조 로봇팔

## 거부할 줄 아는 로봇팔 (Doosan M0609)

LLM으로 계획하되 실행 전에 3단 안전 게이트(LEASH)로 검사하는 로봇팔.
판정: 실행 / 바꿔 실행 / 되묻기 / 거부 (+ 실행 중 정지).
전체 계획과 단계별 프롬프트: docs/DEV_PLAN.md

## 진행 상황
| 단계 | 상태 |
|---|---|
| S1 기반 | ✅ 테스트 31 |
| S2 SOLVE 플래너 | ✅ 테스트 41 |
| S3 LEASH 게이트 3개 | ✅ 테스트 37 |
| 버그 사냥 (S1~S3) | ✅ 버그 9개 수정, 회귀 37 + 무작위 1,400 |
| S4 실행기·파이프라인·로그 | ✅ D1~D7 통과, 테스트 32 + 무작위 250 |
| S5 장비 점검·캘리브레이션 | ✅ 모의 검증 (테스트 41) — 장비 앞에서 docs/HW_SETUP.md 순서대로 |
| 버그 사냥 2 (S4~S5) | ✅ 버그 8개 수정, 대화·고장 주입 무작위 450건 |
| 잠재 버그 수정 | ✅ 10개 (손 크기, 정지 여유, 그리퍼 확인, 포인터 회전, 시간 상한, 힘 부호 등) |
| S6~S9 | 예정 — 장비 연결은 CLAUDE.md + docs/CLAUDE_CODE_HW.md |

## 구조 (S1~S5)
| 파일 | 내용 |
|---|---|
| config/config.yaml | 모든 숫자: 속도, 구역, 물체 속성·크기, 안전 기준값, 모의 배치 |
| leash_arm/config.py | 설정 로드 + 검증 (위험한 설정은 시작 전에 거부) |
| leash_arm/geom.py | 거리·상자·회전 계산, 두산 자세(A,B,C) ↔ 손목 yaw |
| leash_arm/types.py | 장면, 물체, 핵심 자세, 계획, 게이트 결과, 판정 |
| leash_arm/robot.py | M0609(dsr_control2), RG2·DO 그리퍼, 모의 로봇 (동기·비동기 이동, 정지) |
| leash_arm/world.py | 모의 테이블: 손 넣기·빼기, 사람 당김, 인식 실패 사건 주입 |
| leash_arm/llm.py | LLM 연결 (judge=빠른 모델, planner), 모든 오류 → LLMError, 규칙 기반 mock |
| leash_arm/planner.py | 동작 3종 선택 → 검증 → 반성 재계획 → 핵심 자세 펼치기 |
| leash_arm/gates.py | 게이트 1 명령 검문 · 게이트 2 계획 검문(우회·손목 회전·감속) · 게이트 3 실행 직전 검문 |
| leash_arm/executor.py | 실행기: 10Hz 감시·정지·재개, 잡기 재시도, 당김 감지, 힘 감지 내려놓기 |
| leash_arm/pipeline.py | 명령 → 인식 → 게이트1∥플래너 → 게이트2 → 실행 → 로그·음성, 되묻기 대화 |
| leash_arm/logger.py | logs/episodes.jsonl, logs/state.json (대시보드용) |
| leash_arm/scenarios.py | 데모 D1~D7 정의와 확인 조건 |
| leash_arm/run.py | 터미널 실행 (대화형 / 시나리오 재생) |
| leash_arm/hw/ | 장비 점검(로봇·그리퍼·힘·카메라), 캘리브레이션, 고정 배치 인식 |
| tools/ | check_robot, check_gripper, check_force, check_camera, calibrate(--verify), record_layout — 모두 --dry-run 가능 |
| docs/HW_SETUP.md | 네트워크, 펜던트 안전 설정, 실행 순서, 비상 대책 |
| leash_arm/text.py | 판정 문장용 한국어 조사 |
| leash_arm/perception.py | RealSense + YOLO-World + MediaPipe + ArUco(날 방향), 캘리브레이션 계산 |

## 실행 (모의 모드, 하드웨어 없이)
    pip install -r requirements.txt
    python -m leash_arm.run --mock --scenario all   # 데모 D1~D7 자동 재생
    python -m leash_arm.run --mock                  # 직접 명령 입력
    env -u PYTHONPATH python -m pytest -q tests   # 전체 (약 1분). ROS를 source한 터미널에서도 안전하게
    python -m pytest -q tests --ignore tests/test_fuzz.py   # 빠르게 (1초)
    ruff check leash_arm tests --select F,E9,B,PLE          # 정적 검사

## 실제 장비
    # Ubuntu 24.04.3 / ROS 2 Jazzy / Python 3.12.3, 두산 작업 공간 ~/ws_cobot_pjt/ws_dsr, 가상환경 ~/leash_venv
    # 로봇 192.168.1.100:12345, PC 192.168.1.10, RG2 192.168.1.1:502 (장치 65)
    # 설치와 매번 시작하는 순서: docs/HW_SETUP.md. 움직이기 전에 python tools/probe/preflight.py
    # config.yaml: mode: real, gripper.type: onrobot_rg2 | dsr_do
- '★확인' 주석이 있는 곳은 장비에 처음 연결할 때 반드시 확인
- 충돌 감지·협동 속도 제한·안전 구역은 티치펜던트에서 설정 (코드에서 바꾸지 않음)

## 좌표와 자세
- 로봇 베이스 기준, +x = 사람 쪽, 테이블 윗면 z = 0, 단위 mm
- 자세는 두산 posx (x, y, z, A, B, C), A·B·C는 ZYZ 오일러각. 그리퍼가 아래를 보면 B=180, 손목 yaw = A − C
