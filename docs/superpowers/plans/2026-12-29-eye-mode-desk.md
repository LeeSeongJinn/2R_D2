# 눈으로 고르기 모드: 책상 시선 Implementation Plan

> 한 세션에서 차례로 한다 (사용자: 설계대로 바로 만들기).

**Goal:** `gaze-mode`를 합치고, 모드의 시선 계산을 책상 방식으로 바꾸고, 책상과 로봇 카메라를 같이 보여 준다.
**Architecture:** backend가 `desk_child.py`를 시선 가상환경으로 띄운다. 자식은 `fetch_app.py`의 카메라·물건 찾기·보정 코드를 불러 쓰고 JSON 줄로 말한다. 고르기(시간 재기)는 브라우저의 `Dwell`이 한다.
**Spec:** docs/superpowers/specs/2026-12-29-eye-mode-desk-design.md

## Global Constraints
- 물건 8도·3초, 예/아니오 2초. 실제 로봇은 `gaze.enabled: false`. 모의로만 확인. `voice.yaml`은 커밋하지 않는다.

## Review Focus
- 책상 카메라가 중간에 빠짐 → 옛 상자로 고르지 않는다 (Task 2)
- 책상 점이나 보정이 없음 → 고르지 않고 "시선을 먼저 맞춰 주세요" (Task 2, 3)
- 같은 이름의 물건이 둘 → 상자는 둘, 고른 것은 하나의 물건 (Task 2)
- items에 없는 물건 → 보이지만 고르지 못한다 (Task 2)
- 모드 중 `시선 끔` → 모드도 꺼지고 카메라가 놓인다 (Task 1)

### Task 1: gaze-mode 합치기
- [ ] 충돌 10개를 푼다: 모드(`eyes`, `eye_pick`, 켠 동안만 자식)와 `시선 켬/끔`(`gaze_on`, `/gaze-mode`)을 모두 남긴다
- [ ] `시선 끔`이면 자식을 켜지 않고 모드에서 나온다 (시험 추가)
- [ ] backend pytest, `node --test frontend/patient/*.test.js` 통과

### Task 2: `backend/app/desk_child.py`
- Produces: 줄 `{"type":"gaze","t","face","blink","desk","ready","spot":[x,y]|null,"cards":[[x,y],[x,y]]|[],"card":"yes"|"no"|null,"target":n|null,"boxes":[{"n","label","name","x","y","w","h"}]}` (좌표는 영상 비율 0~1). 명령 `frame`, `desk`, `status`, `speech`, `check`, `desk_points`, `start`, `keep`, `cancel`
- [ ] 순수 함수 `nearest(angle, things, limit)`와 `Worker` 시험을 먼저 쓴다. `backend/tests/test_desk_child.py`
- [ ] backend가 `label`을 물건 id로 바꾼다: `item_of(label, name, items) -> str` (`input.py`)

### Task 3: 화면
- [ ] `eyeBody`: 책상 영상 + 로봇 영상 + 멈춤 + 간호사. 맞추기 창: 점 4개 찍기 → 9점 보정
- [ ] 진짜 브라우저로 모의 흐름 확인, 문서(SETUP, INTERFACES, frontend/README)와 작업 로그
