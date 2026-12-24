# bedside_gaze

시선 프로그램(`gaze_ui/gaze/gaze_real.py --publish`)이 보낸 것을 ROS로 내보낸다. 영상은 받지 않는다.
- 보는 물건 이름 → `gaze_target`
- 시선 직선(책상 좌표) → `gaze_ray` (로봇 좌표). 책상 위치를 잰 파일(`logs/gaze/desk_to_robot.json`, `tools/probe/desk_to_robot.py`)이 있을 때만

이 노드(`gaze_node.py`)는 사람 감시가 아니다. `heartbeat`와 `human_state`를 보내지 않는다.

## 사람 감시 (`human_node.py`, 다른 프로그램)
고정 카메라에서 사람의 머리, 몸, 손을 찾아 로봇 좌표로 `human_state`를 보낸다 (MediaPipe Pose + Hand). 영상은 저장하지 않는다. 실행은 docs/SETUP.md.
- 카메라 하나로는 멀고 가까움이 25%쯤 틀린다. 그래서 그만큼 앞뒤로 늘어놓은 점을 모두 보낸다. 가까운 쪽으로 틀리지 않게 하려는 것이다
- 아무도 안 보이거나, 자리를 못 재거나, 카메라가 움직이면 `valid=false`. 영상이 멈추면 생존 신호도 끊는다. 모두 로봇이 멈춘다
- **못 보는 것:** 이불이나 로봇 팔에 가린 손, 화면 밖의 사람
- 계산은 `people.py` (ROS 없음), 기준값은 `common.yaml`의 `human`
