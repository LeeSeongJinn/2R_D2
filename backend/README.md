# backend

FastAPI. 서버가 둘이고 둘 다 로봇 이동 명령은 보내지 않는다. 설계: docs/superpowers/specs/2026-12-23-bedside-architecture-design.md 9장

- 환자 화면 `app/main.py` + `app/ros_bridge.py`: 기본은 구독만, `--input`(모의)일 때 화면 입력과 눈으로 고르기. 설정 `config/backend.yaml`, 설계 `2026-12-24-patient-screen-design.md`.
- 간호사 화면 `app/nurse_main.py` + `app/nurse_bridge.py`: 환자 카드 고치기, 호출 목록, 정지 해제 요청 (해제해도 로봇은 움직이지 않는다). 실행 방법과 주소는 `app/nurse_main.py` 맨 위.
