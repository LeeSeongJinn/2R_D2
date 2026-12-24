# backend

간호사 화면 서버 (FastAPI). 환자 카드 고치기, 호출 목록, 정지 해제 요청. 실행 방법과 주소는 `app/main.py` 맨 위.
ROS와 닿는 곳은 `app/ros_bridge.py` 하나이고 로봇 이동 명령은 보내지 않는다 (예외: 정지 해제 요청. 해제해도 움직이지 않는다).
설계: docs/superpowers/specs/2026-12-23-bedside-architecture-design.md 9장
