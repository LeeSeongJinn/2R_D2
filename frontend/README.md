# frontend

- `patient/`: 환자 화면. 빌드 도구 없는 HTML·JS·CSS, `backend`가 내준다. 실행: `docs/SETUP.md`의 '환자 화면'.
- `mockup/patient.html`: 시안 (연결 없음). 숫자 키로 상태를 바꿔 본다.
- `nurse.py`: 간호사 화면 (Streamlit). `./run_nurse.sh`로 켠다. backend만 부르고 ROS를 모른다.
- 시선으로 물건을 고르는 화면은 `gaze_ui/web`에 있다.
