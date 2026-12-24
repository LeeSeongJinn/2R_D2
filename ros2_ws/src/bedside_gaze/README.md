# bedside_gaze

시선 프로그램(`gaze_ui/gaze/gaze_real.py --publish`)이 보낸 것을 ROS로 내보낸다. 영상은 받지 않는다.
- 보는 물건 이름 → `gaze_target`
- 시선 직선(책상 좌표) → `gaze_ray` (로봇 좌표). 책상 위치를 잰 파일(`logs/gaze/desk_to_robot.json`, `tools/gaze/desk_to_robot.py`)이 있을 때만

사람 감시가 아니다. `heartbeat`와 `human_state`를 보내지 않는다.
