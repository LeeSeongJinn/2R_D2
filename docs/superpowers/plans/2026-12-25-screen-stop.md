# 화면 멈춤 버튼 Implementation Plan

**Goal:** 환자 화면에서 눌러서·눈으로 로봇을 멈춘다 (모의).
**Spec:** docs/superpowers/specs/2026-12-24-patient-screen-design.md (2026-12-25 바꿈)

## Global Constraints
- 멈춤은 LLM, manager 판단, DB, backend를 거치지 않는다: screen_input → `Emergency(STOP, source="screen")`.
- 정지만 한다 (간호사 호출 없음). "아파"는 화면으로 보내지 않는다.
- 타일은 찾는 중·가져오는 중·연결 끊김에 보인다. 응시 1초(임시값). 다시 고르기 규칙(타일 밖 0.5초)은 그대로.
- screen_input은 모의 전용(도메인 77) 그대로.

## Review Focus
- 다른 타일을 누른 직후의 0.8초 잠금 중 멈춤 → 보내야 함
- backend 끊김 → 마지막 입력 주소로 멈춤 가능
- 전송 실패 → 화면이 "말해 주세요"를 계속 보여 줌
- 찾는 중→가져오는 중 전환 중 멈춤 응시 → 끊기지 않음
- 눈으로 "예" 직후 같은 자리의 멈춤 → 저절로 눌리지 않음

## Tasks
1. `tools/screen_input.py`: `handler(send, stop, items, origin)`, pick "stop"은 `stop()`만. 시험 `tools/tests/test_screen_input.py`
2. `robot_node._on_emergency`: source "screen"이면 이유 "화면 정지". 시험 `bedside_robot/test/test_robot_node.py`
3. `frontend/patient/{app,gaze}.js`, `style.css`: 멈춤 타일, 잠금·연결 끊김 예외. 가짜 backend로 브라우저 확인
4. 문서: 환자 화면 설계, 기준 설계서, INTERFACES.md, Emergency.msg 주석
