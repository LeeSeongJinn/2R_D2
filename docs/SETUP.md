# 환경 설정

## 확인한 것 (2026-12-23, 로봇 PC)
- ROS 2 Jazzy, colcon, Docker 29.1.3, GPU RTX 4060 Laptop 8GB
- `~/leash_venv`, Neo4j/PostgreSQL 서버는 없음

## 인터페이스 빌드 (확인함)
    cd ros2_ws
    source /opt/ros/jazzy/setup.bash
    colcon build --packages-select bedside_interfaces
    source install/setup.bash
    ros2 interface package bedside_interfaces

colcon은 저장소 최상위에서 돌리지 않는다.

## 아직 정하지 않았거나 실행 안 한 것
- PostgreSQL(+pgvector) 설치와 둘 컴퓨터
- 파이썬 가상환경 (langchain, faster-whisper, fastapi)
- `.env` 항목: DB 접속 정보, Anthropic·OpenAI API 키, Langfuse 키

## 로봇
장비 연결과 안전 설정은 `docs/HW_SETUP.md`, 로봇 터미널 설정은 `tools/robot_env.sh`. 움직이는 명령은 사람이 실행한다.
