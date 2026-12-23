# 환경 설정

## 가상환경
저장소 최상위에서 만든다. `--system-site-packages`는 ROS의 `rclpy`를 함께 쓰기 위한 것이다.

    python3 -m venv --system-site-packages venvs/bedside
    venvs/bedside/bin/pip install -r venvs/bedside.requirements.txt
    source venvs/bedside/bin/activate

환경이 늘면 `venvs/<이름>.requirements.txt`를 하나씩 추가한다. 환경 폴더는 git에 올리지 않는다.

## 인터페이스 빌드
    cd ros2_ws
    source /opt/ros/jazzy/setup.bash
    colcon build --packages-select bedside_interfaces
    source install/setup.bash
    ros2 interface package bedside_interfaces

colcon은 저장소 최상위에서 돌리지 않는다.

## 테스트 (이전 코드)
    cd legacy
    env -u PYTHONPATH ../venvs/bedside/bin/python -m pytest -q tests

## 확인한 환경 (2026-12-23)
ROS 2 Jazzy, Python 3.12.3, Docker 29.1.3, GPU RTX 4060 Laptop 8GB

## 아직 없는 것
- PostgreSQL(+pgvector) 설치
- langchain, faster-whisper 등 새 구조의 패키지 (쓰는 단계에 추가)
- `.env`: DB 접속 정보, Anthropic·OpenAI API 키, Langfuse 키

## 로봇
장비 연결과 안전 설정은 `docs/HW_SETUP.md`, 로봇 터미널 설정은 `legacy/tools/robot_env.sh`. 움직이는 명령은 사람이 실행한다.
