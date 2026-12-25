# backend

FastAPI. 로봇 이동 명령을 보내지 않는다(예외: 정지 해제 요청, 해제해도 움직이지 않음). 설계: docs/superpowers/specs/2026-12-23-bedside-architecture-design.md

지금 있는 것: 환자 화면용 `app/`(기본은 구독만, `--input`(모의)일 때 화면 입력과 눈으로 고르기, 설정 `config/backend.yaml`, 설계 `2026-12-24-patient-screen-design.md`). 정지 해제 요청과 요청 추적 화면은 아직 없다.
