# 인터페이스

정의 파일: `ros2_ws/src/bedside_interfaces/`. 길이 m, 각도 rad.

## 메시지
토픽 이름: voice는 `utterance`, `emergency`, `heartbeat`로 보내고 `patient_prompt`를 읽어 준다(backend와 함께 받음). 그 밖의 토픽은 `human_state`, `detected_objects`, `robot_status`, `nurse_call`, 액션은 `deliver`, `look_at`, 서비스는 `release_stop`. `gaze_ray`는 아직 쓰는 노드가 없다.

| 형식 | 보내는 쪽 → 받는 쪽 | 주요 필드 |
|---|---|---|
| `Utterance` | voice → manager | request_id, text, confidence |
| `Emergency` | voice, backend `--input`(화면 멈춤, STOP만, 모의) → robot, manager, backend | kind(STOP/EMERGENCY), event_id, source, text |
| `Heartbeat` | voice, gaze → robot | source |
| `GazeRay` | gaze → manager | origin, direction, confidence |
| `HumanState` | gaze → robot | valid, heads[], bodies[], hands[] |
| `DetectedObjects` | perception → manager, robot | objects[] (id, label, position, size, yaw, confidence) |
| `RobotStatus` | robot → manager, backend | state, phase, reason, stop_cause, needs_release, holding_object_id |
| `NurseCall` | manager → backend | call_id, urgent, reason, said |
| `PatientPrompt` | manager → backend, voice | question, object_id |

`DetectedObject`: `position`은 물체를 감싸는 상자의 한가운데(윗면 = z + size.z/2), `size`는 긴 쪽·짧은 쪽·높이, `yaw`는 긴 쪽이 베이스 x축에서 돌아간 각도 [0, pi). 컵과 세운 물통은 yaw 0이고, 세운 물통의 긴 쪽·짧은 쪽은 뚜껑 지름이다(몸통은 약 62mm로 더 굵다).

`DetectedObjects`는 `perception` 노드(손목 D435)가 낸다. `position`과 `size`의 뜻은 위와 같고, `size`는 (긴 쪽, 짧은 쪽, 테이블에서 높이). 팔이 움직이거나 TF·테이블이 없으면 보내지 않고, 본 것이 없으면 빈 목록을 보낸다. mock에서는 `fake_inputs`가 대신 낸다.

좌표: `GazeRay`, `HumanState`, `DetectedObjects`의 `header.frame_id`는 로봇 베이스(`ros2_ws/src/bedside_bringup/config/common.yaml`의 `frames.base`)다. 보내는 쪽이 변환한다. 설계서 3장 '좌표 기준' 참고.

## 액션, 서비스
| 이름 | 형식 | 보내는 쪽 → 받는 쪽 | 내용 |
|---|---|---|---|
| `LookAt` | action | manager → robot | 시선(GAZE) 또는 자리 이름(PLACE) |
| `Deliver` | action | manager → robot | object_id, label, destination. 취소하면 원래 자리에 놓고 돌아간 뒤 끝난다 (놓기부터는 거부) |
| `ReleaseStop` | srv | backend → robot | 정지 해제. 이전 동작은 이어서 하지 않는다 |

## 아직 없는 것
- VLA PC 연결 규격 (담당자와 정한다)

## 환자 화면 (2026-12-24)
| 이름 | 종류 | 방향 | 내용 |
|---|---|---|---|
| `task_status` | `TaskStatus` | manager → backend | 요청의 단계(find, confirm, safety, grasp, done)와 결과, 물건, 이유. 바뀔 때와 0.5초마다 |

- backend(`backend/app`)는 기본으로 구독만 한다. 화면은 `GET /api/state`를 0.25초마다 읽는다 (`127.0.0.1:8000`).
- `--input`(모의 전용, 도메인 77 + 이 PC 안으로 고정)일 때만 `POST /pick`을 받아 `utterance`("물 줘", "응", "아니", "간호사 불러")로 보낸다. 말과 같은 확인·안전 판단을 거친다. "멈춤"은 `Emergency(STOP, source="screen")`로 robot에 바로 보낸다. 같은 화면의 Origin과 JSON만 받는다.
- 눈으로 고르기(`--input`일 때): `GET /events/gaze`(화면 비율 좌표, SSE), `GET /api/calib`, `POST /api/calib/{start,collect,finish,reset}`. 계산은 backend가 띄우는 자식 `app/gaze_child.py`(`venvs/gaze`)가 한다. 이 시선은 `Heartbeat`를 내지 않는다 (사람 감시와 다른 것).

- 환자 화면(`backend/app`)이 `/wrist_camera/color/image_raw/compressed`(sensor_msgs/CompressedImage)를 구독해 `GET /api/camera`로 보여 준다 (2026-12-25).
- 음성: 명령은 호출어("귀요미")로 시작하거나 "물건 이름 + 달라는 말"이어야 `utterance`로 보낸다. 로봇이 물은 뒤 30초는 호출어 없이 받고, "멈춰"·"아파"는 항상 `emergency`로 보낸다 (`bedside_voice/config/voice.yaml`).
