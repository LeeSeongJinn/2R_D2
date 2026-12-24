# robot

> 2026-12-23: 저장소 구조가 바뀌어 이 문서의 `tools/`, `leash_arm/`, `tests/`, `config.yaml` 경로는 `ros2_ws/src/bedside_robot/handover/` 폴더 안에 있다. 로봇 쪽 명령은 `cd ros2_ws/src/bedside_robot/handover` 후 실행한다.


로봇 쪽 코드는 저장소 위쪽에 있습니다: `tools/serve_robot.py`(웹 요청을 받아 집고 건네줌), `leash_arm/hw/wrist.py`.
연결과 실행 방법은 `docs/GAZE_HANDOVER.md`를 보세요.

시선 웹은 `GAZE_ROBOT_URL`(또는 `--robot`)이 있을 때만 로봇에 보냅니다. 없으면 선택만 기록합니다.
