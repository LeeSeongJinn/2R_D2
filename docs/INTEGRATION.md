# 코드 통합 계획

통합 담당: choongman.choi. 목표: 모든 코드가 새 패키지에서 돌고 `ros2_ws/src/bedside_robot/handover/`가 없어진다.

**2026-12-24:** `legacy/` 폴더는 없앴다. 남은 코드는 바꾸지 않고 `handover/`로 옮겼다 (사용자 결정, 모의 시험 통과, 실물 미확인). 아래 표의 "지금" 열의 파일은 `handover/` 안에 있다.
구조의 기준은 `docs/superpowers/specs/2026-12-23-bedside-architecture-design.md`. 이 문서는 옮기는 순서만 다룬다.

## 규칙
- **영역 하나씩 옮긴다.** 옮기는 동안 그 영역의 담당자는 이전 파일을 고치지 않는다 (시작과 끝을 팀에 알린다).
- 옮긴 것은 새 위치에서 테스트가 통과하고, 장비를 쓰는 것은 사람이 실물에서 확인한 뒤에 이전 파일을 지운다.
- 로봇·그리퍼 명령은 `bedside_robot`만 낸다. 환자 상태 검사를 거치지 않는 경로를 새로 만들지 않는다.
- 새 기능은 `handover/`에 만들지 않는다. 이미 하던 작업은 끝낸 뒤 옮긴다.
- 팀원 브랜치는 자주 `main`에 합친다. 늦을수록 충돌이 커진다.

## 옮길 곳

| 영역 | 지금 | 옮길 곳 | 지금 작업자 | 상태 |
|---|---|---|---|---|
| 음성 | `leash_arm/voice.py`, `hw/listen.py` | `bedside_voice` | - | 옮김. 실제 마이크 미확인 |
| 긴급·정지, 대화 | `llm.py`, `patient.py` | `bedside_core`, `bedside_manager` | choongman.choi | 일부. `patient.py` 규칙은 일부만 |
| 경로·사람 거리 검사 | `gates.py`, `executor.py` | `bedside_core/safety`, `bedside_robot` | choongman.choi | 일부 (가짜 팔). 잡기 확인, 손 근처 감속은 안 옮김 |
| 팔·그리퍼 | `robot.py` | `bedside_robot/real_arm.py`, `rg2.py` | choongman.choi | 바라보기만. 전달은 `fetch_arm.py`가 로봇 서버(`tools/act/fetch_server.py`)에 맡긴다. 실물 미확인 |
| 집기·건네주기 | `hw/wrist.py`, `tools/serve_robot.py`, `tools/pick_by_voice.py` | `bedside_robot` | Kim Seon Woo | `bedside_robot/handover/`로 코드 그대로 복사 (2026-12-24, 모의 시험만). 원본은 삭제함 (2026-12-24). 실물 확인 필요 |
| 물체 인식 | `perception.py`, `vision/` | `bedside_perception` | WooSeung00 | 손목 카메라의 컵 위치 계산만 옮김(`locate.py`, choongman.choi). 노드·검출 모델은 안 옮김 |
| 보정값 | `config/flange_to_cam.npy`, `geom.py` | `bedside_perception/config` | - | 보정값 파일 옮김 (2026-12-24). `geom.py`는 handover 안에서만 씀. `vision/`은 `leash_arm`을 더 안 씀 |
| 시선 | `gaze_ui/gaze` | `backend/gaze`, `bedside_gaze` | LeeSeongJinn, Kim Seon Woo | 옮김 (2026-12-30, 실물 미확인). 계산은 `backend/gaze`에서 하고 HTTP로 입구 노드에 보낸다 |
| 카메라 보내기 | `gaze_ui/cam_stream.py` | `backend/cam_stream.py` | choongman.choi | 옮김 (2026-12-26). 카메라 고르기는 `backend/gaze/cams.py` |
| 환자 화면 | `gaze_ui/web` | `backend`, `frontend` | LeeSeongJinn, Kim Seon Woo | 환자 화면은 `frontend/patient`에 새로 만듦. `gaze_ui`는 지움 (2026-12-30). 간호사 화면은 만들었다가 지움 (2026-12-26) |
| VLA 녹화 | `hw/record.py`, `hw/stream.py`, `tools/vla_data.py`, `tools/probe/record_check.py` | `bedside_vla` | Kim Seon Woo | 안 옮김. 지금도 개발 중 |
| VLA 변환·학습·채점 | `tools/act/`, `config/act.yaml` | `tools/act/`, `tools/config/act.yaml` | Kim Seon Woo | 옮김 (2026-12-24). 녹화와 학습 결과 파일은 `ros2_ws/src/bedside_robot/handover/data`에 둔다. 녹화 점검 기준은 녹화 도구를 옮길 때까지 두 곳에 있다 |
| 장비 점검 도구 | `tools/check_*.py`, `tools/probe/`, `calibrate.py` | `tools/` | - | 안 옮김 |
| 옮기지 않고 버릴 후보 | `pipeline.py`, `planner.py`, `run.py`, `scenarios.py`, `selftest.py`, `replay.py`, `topdown.py`, `dash.py`, `liquid.py`, `action_judge.py` | - | - | 쓰는 기능이 새 구조에 생긴 뒤 팀 확인 |

## 순서

| 단계 | 할 일 | 끝난 조건 |
|---|---|---|
| 0 | 로컬 `main` 푸시, `leash-arm` 합치기 | 모두 같은 커밋에서 시작 |
| 1 | 팀에 규칙과 담당 공유 | 담당자 확정 |
| 2 | 시선 웹 경로(`serve_robot.py`)에 환자 카드 검사를 넣음 (임시). 새 robot은 아직 집지 못해 manager로 보낼 수 없다 | 금식일 때 화면에서 마실 것을 골라도 거부됨 (2026-12-24 구현, 실물 미확인) |
| 3 | 집기·건네주기를 `bedside_robot`으로, 시선 웹의 요청은 manager를 거치게 함 (명령 경로 하나) | 가짜 팔 시험과 실물 확인, `serve_robot.py`를 안 씀 |
| 4 | 물체 인식, 보정값 | `vision`이 `handover`를 읽지 않음 |
| 5 | 시선, 화면 | `gaze_ui`가 `handover`를 부르지 않음 |
| 6 | VLA 녹화, 점검 도구 | 새 위치에서 실행 |
| 7 | `handover/` 삭제 | 저장소에서 `handover`, `leash_arm`을 부르는 곳이 없음 |

사람 감시(HumanState)는 새로 만들었다 (`bedside_gaze/human_node.py`, 2026-12-25, 실물 미확인). **3단계를 실물에서 확인하기 전에** 고정 카메라를 보정하고 확인해야 한다.

## 정해진 것
- VLA는 ACT를 쓴다 (2026-12-23). 2026-12-24에 SmolVLA로 바꿨다 (docs/IMITATION_LEARNING.md 5절). 연결부는 `bedside_vla`, 모델은 ROS와 다른 프로세스·가상환경에서 돈다.
