# backend

FastAPI. 서버는 환자 화면 하나이고 로봇 이동 명령은 보내지 않는다. 설계: docs/superpowers/specs/2026-12-23-bedside-architecture-design.md 9장

- 환자 화면 `app/main.py` + `app/ros_bridge.py`: 기본은 구독만, `--input`(모의)일 때 화면 입력과 눈으로 고르기. 설정 `config/backend.yaml`, 설계 `2026-12-24-patient-screen-design.md`.
- 시선 계산 `gaze/`: 환자 화면의 눈으로 고르기(`app/desk_child.py`가 부름)와 "저거 줘"(`tools/robot/gaze.sh`). 보정과 내려받은 모델은 `gaze/models/`(git에 안 올라감). 가상환경은 `gaze/setup_gpu.sh`.
- 카메라 보내기 `cam_stream.py` (`run_cam_stream.sh`): 이 PC의 웹캠을 HTTP 영상으로 보낸다. 사람 감시(`camera:=http://…`)나 시선 프로그램이 받는다. 네트워크로 열려면 `CAM_TOKEN`이 필요하다.
