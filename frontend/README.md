# frontend

- `patient/`: 환자 화면. 빌드 도구 없는 HTML·JS·CSS, `backend`가 내준다. 실행: `docs/SETUP.md`의 '환자 화면'.
- `mockup/patient.html`: 시안 (연결 없음). 숫자 키로 상태를 바꿔 본다.
- 눈으로 고르기 모드: `patient/`의 `gaze.js`(시선 받기), `aim.js`(가장 가까운 물건, 재기), `dwell.js`(바라본 시간), `calib.js`(시선 맞추기). 설계 `docs/superpowers/specs/2026-12-27-eye-mode-design.md`
- 책상을 직접 보고 고르는 시선 화면은 `gaze_ui/web`에 있다.
