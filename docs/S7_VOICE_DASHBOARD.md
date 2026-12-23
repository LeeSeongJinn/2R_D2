# S7 음성 + 대시보드 (새 파일만 — 기존 파일 수정 없음)

## 넣는 방법
저장소 맨 위에서 압축을 푼다. 새 파일:
```
config/voice.yaml  config/dashboard.yaml
leash_arm/voice.py  leash_arm/topdown.py  leash_arm/dash.py  leash_arm/live.py  leash_arm/rehearsal.py(다음 단계 도구와 같은 파일)
dashboard/app.py  tools/run_live.py  tests/test_step7.py  docs/S7_VOICE_DASHBOARD.md
```
설치 (장비 PC, 가상환경 ~/leash_venv):
```
pip install streamlit faster-whisper sounddevice edge-tts pyttsx3
sudo apt install ffmpeg portaudio19-dev espeak-ng     # edge-tts 재생(ffplay), 마이크, pyttsx3 한국어
python -m pytest -q tests                             # 새 테스트 31개 포함 전체 통과 확인
```

## 실행
```
# 터미널 A — 대시보드 (브라우저에서 http://localhost:8501)
streamlit run dashboard/app.py --browser.gatherUsageStats false -- --log-dir logs

# 터미널 B — 모의로 화면부터 확인
python tools/run_live.py --mock --scenario all --no-tts
# 실제 로봇 + 말로 명령 (Enter 누르고 말한 뒤 다시 Enter)
python tools/run_live.py --voice
```
카메라가 없으면 왼쪽에 '위에서 본 지도'가, 카메라를 붙이면(logs/latest.jpg) 카메라 화면이 나온다.

## 화면
- 왼쪽 지도: 로봇 위, 사람 쪽(금지 구역) 아래. 원래 경로 회색 점선, 게이트가 고친 경로 초록, 액체 금지 반경 파랑 점선,
  손과 정지 거리 주황. 가위·칼 날 방향 화살표. 그림 안 글자는 영어(카메라 글꼴이 한글을 못 그림)
- 오른쪽: 명령, 판정(색), 음성 문장, 게이트 카드(위험도 막대 + 이유 3개), 최근 사건
- 아래: 누적 수치 — 로그 파일 전체에서 센다 (프로그램을 다시 켜도 안 사라짐), 안전 정지 횟수, 공중 리허설 횟수, 평균 출발 시간

## 음성에서 막아 둔 것
- Whisper 환청: 무음·잡음에서 "감사합니다", "시청해 주셔서 감사합니다" 같은 문장을 지어냄 → 녹음 RMS가 작으면 인식 안 함,
  환청 문장만 나오면 '못 들음' → 파이프라인은 "다시 말씀해 주세요"만 하고 아무 상태도 안 바꿈 (config/voice.yaml에 목록)
- 말하는 동안 녹음 안 함 (로봇 목소리를 명령으로 듣지 않게)
- TTS: edge(인터넷) 실패 → pyttsx3 → 화면 출력. 한 번 실패한 엔진은 그 실행 동안 다시 안 씀

## 검증 (이 복사본 기준)
- 새 테스트 31개, 전체 2,512개 통과
- 대시보드를 실제로 띄워 화면 캡처로 확인 + Streamlit AppTest로 자동 시험 (로그 없음·깨진 로그에서도 안 죽음)
- 변이 12종 모두 검출 (파이썬 캐시를 끄고 다시 확인)
- 장비에서 확인할 것: 마이크 녹음, Whisper small의 한국어 인식률과 지연, edge-tts 재생, 스피커 소리가 마이크에 다시 들어가는지
