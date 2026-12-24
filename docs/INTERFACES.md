# 인터페이스

정의 파일: `ros2_ws/src/bedside_interfaces/`. 길이 m, 각도 rad.

## 메시지
토픽 이름: voice는 `utterance`, `emergency`, `heartbeat`로 보내고 `patient_prompt`를 읽어 준다(backend와 함께 받음). 그 밖의 토픽은 `human_state`, `detected_objects`, `robot_status`, `nurse_call`, 액션은 `deliver`, `look_at`, 서비스는 `release_stop`. `gaze_ray`는 아직 쓰는 노드가 없다.

| 형식 | 보내는 쪽 → 받는 쪽 | 주요 필드 |
|---|---|---|
| `Utterance` | voice → manager | request_id, text, confidence |
| `Emergency` | voice → robot, manager, backend | kind(STOP/EMERGENCY), event_id, text |
| `Heartbeat` | voice, gaze → robot | source |
| `GazeRay` | gaze → manager | origin, direction, confidence |
| `HumanState` | gaze → robot | valid, heads[], bodies[], hands[] |
| `DetectedObjects` | perception → manager, robot | objects[] (id, label, position, size, yaw, confidence) |
| `RobotStatus` | robot → manager, backend | state, phase, reason, stop_cause, needs_release, holding_object_id |
| `NurseCall` | manager → backend | call_id, urgent, reason, said |
| `PatientPrompt` | manager → backend, voice | question, object_id |

`DetectedObject`: `position`은 물체를 감싸는 상자의 한가운데(윗면 = z + size.z/2), `size`는 긴 쪽·짧은 쪽·높이, `yaw`는 긴 쪽이 베이스 x축에서 돌아간 각도 [0, pi). 컵과 세운 물통은 yaw 0이고, 세운 물통의 긴 쪽·짧은 쪽은 뚜껑 지름이다(몸통은 약 62mm로 더 굵다).

★맞춰야 함: 위 문장(`objects.py`)과 아래 문장(`perception_node.py`, 커밋 전)은 `position`의 뜻이 다르다 (상자 한가운데 / 윗면 중심).

`DetectedObjects`는 `perception` 노드(손목 D435)가 낸다. `position`은 윗면 중심이고 z는 윗면 높이, `size`는 (긴 쪽, 짧은 쪽, 테이블에서 높이). 팔이 움직이거나 TF·테이블이 없으면 보내지 않고, 본 것이 없으면 빈 목록을 보낸다. mock에서는 `fake_inputs`가 대신 낸다.

좌표: `GazeRay`, `HumanState`, `DetectedObjects`의 `header.frame_id`는 로봇 베이스(`ros2_ws/src/bedside_bringup/config/common.yaml`의 `frames.base`)다. 보내는 쪽이 변환한다. 설계서 3장 '좌표 기준' 참고.

## 액션, 서비스
| 이름 | 형식 | 보내는 쪽 → 받는 쪽 | 내용 |
|---|---|---|---|
| `LookAt` | action | manager → robot | 시선(GAZE) 또는 자리 이름(PLACE) |
| `Deliver` | action | manager → robot | object_id, label, destination |
| `ReleaseStop` | srv | backend → robot | 정지 해제. 이전 동작은 이어서 하지 않는다 |

## 아직 없는 것
- VLA PC 연결 규격 (담당자와 정한다)
