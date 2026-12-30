# frontend

- `patient/`: 환자 화면. 빌드 도구 없는 HTML·JS·CSS, `backend`가 내준다. 실행: `docs/SETUP.md`의 '환자 화면'.
- `mockup/patient.html`: 시안 (연결 없음). 숫자 키로 상태를 바꿔 본다.
- 눈으로 고르기 모드 (책상의 실제 물건): `patient/`의 `gaze.js`(시선 받기), `dwell.js`(바라본 시간), `calib.js`(시선 맞추기), `eyetest.js`(재기). 설계 `docs/superpowers/specs/2026-12-29-eye-mode-desk-design.md`
- 시선 계산은 `backend/gaze/`. 로봇 서버를 바로 부르던 시연용 화면(`gaze_ui`)은 지웠다 (2026-12-30, git 기록에 있다).
