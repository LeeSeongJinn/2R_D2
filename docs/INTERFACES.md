# 인터페이스

정의 파일: `ros2_ws/src/bedside_interfaces/`. 길이 m, 각도 rad.

## 메시지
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
| `PatientPrompt` | manager → backend | question, object_id |

## 액션, 서비스
| 이름 | 형식 | 보내는 쪽 → 받는 쪽 | 내용 |
|---|---|---|---|
| `LookAt` | action | manager → robot | 시선(GAZE) 또는 자리 이름(PLACE) |
| `Deliver` | action | manager → robot | object_id, label, destination |
| `ReleaseStop` | srv | backend → robot | 정지 해제. 이전 동작은 이어서 하지 않는다 |

## 아직 없는 것
- VLA PC 연결 규격 (담당자와 정한다)
