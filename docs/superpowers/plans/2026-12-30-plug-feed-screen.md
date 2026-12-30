# 꽂기·먹여주기 화면 Implementation Plan
**Goal:** 환자 화면만으로 충전기 꽂기와 과자 먹여주기.
**Spec:** docs/superpowers/specs/2026-12-30-plug-feed-screen-design.md
**Architecture:** `voice.Screen.confirm`이 질문을 화면과 터미널에 함께 묻는다. `integrated/feeding.py`가 Feeder를 통합 프로그램에 잇는다. backend는 단계와 질문을 그리고 답을 보낸다.

- [ ] 1. `voice.py`: `Screen.confirm(text) -> bool`, `feeds(text) -> bool`, `full`. 시험: 번호가 다른 답, 말로 한 "확인", 묻는 중의 [멈춤]은 예가 아니다
- [ ] 2. `feeding.py`: `Feeding.do() -> (결과, 이유)`, `recover() -> bool`, `standing`. 시험: 진짜 Feeder와 가짜 팔로 끝까지, 거절, 다른 물건, 승인 전
- [ ] 3. `session.py`, `run.py`, `card.py`: `feed`, `step_back`, 켤 때 확인. 시험: [멈춤] 뒤 확인 전에는 안 움직임
- [ ] 4. `state.py`, `input.py`, `main.py`: 단계, `ask`, `/answer`, 눈으로 고르기 거절. 시험: 옛 번호 409, 눈 403
- [ ] 5. `app.js`, `style.css`, `art.js`: 칸, 질문, [그만 먹을래요]. 브라우저로 확인
- [ ] 6. README, INTERFACES, 작업 로그

**Review Focus:** 두 번 누르기가 다음 질문까지 답함 / 질문 중 멈춤 / 승인 전 거절 이유가 보임 / 먹이다 오류로 끝난 뒤 다시 켬 / 입 앞에서 "다 먹었어"를 멈춤으로 들음
