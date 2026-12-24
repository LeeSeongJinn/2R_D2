# ACT 학습 이어하기 (40,000 → 50,000번)
- 작업자: Kim Seon Woo
- 브랜치 / 시작 커밋: leash-arm / cc88bcb
- 환경: 로봇 없음, RTX 4060, venvs/act (LeRobot 0.7.1)
- 목표: 어제 멈춘 학습을 끝내고 확인용 5회로 채점

## 기록

### 09:05 [실행] 깃 풀: 새로 받을 것 없음
- origin/main(490ed46)이 이미 들어 있음. 이 PC에는 안 올린 커밋 cc88bcb(WooSeung00, vision)가 하나 더 있음

### 09:06 [실행] 40,000번 저장본부터 학습 이어하기
- 실행: `lerobot-train --config_path=data/act/runs/first/checkpoints/040000/pretrained_model/train_config.json --resume=true` (legacy/에서, 로그 data/act/first_resume.log)
- 결과: 저장본의 가중치·자료 순서를 불러와 시작됨. 1초에 약 8.7번

### 09:06 [결정] legacy/에 새 코드를 넣지 않음
- 학습 도구에 이어하기를 넣으려다 새 legacy 규칙을 보고 되돌림. LeRobot 명령을 바로 씀
- 어제 만든 legacy/tools/act/train.py, evaluate.py, legacy/config/act.yaml 변경은 아직 커밋 안 됨. 새 구조로 옮겨야 함

### 09:12 [변경] ACT 도구를 새 구조로 옮김
- legacy/tools/act → tools/act, legacy/config/act.yaml → tools/config/act.yaml, 테스트 → tools/tests. legacy import 없음 (녹화 점검은 tools/act/episodes.py로 옮겨 옴)
- 확인: tools/tests 4개 통과, 옮긴 도구가 고르는 50회·확인용 5회가 어제 변환과 같음
- 데이터 파일은 그대로 legacy/data에 둠: 학습이 쓰는 중이고, 녹화 프로그램이 거기에 저장함

### 09:12 [결정] MLflow에 올리기는 기다림
- 이 PC에서 http://10.10.0.4:5500 에 연결 안 됨, venvs/mlflow 없음. 사용자가 기다리라고 함

### 09:14 [성공] MLflow 서버 연결, venvs/mlflow 설치
- 앞서 안 되던 것은 이 PC에 유선 주소 10.10.0.1이 없었기 때문으로 추정 (처음 확인 때 192.168.1.60만 있었고, 지금은 둘 다 있음). 주소는 내가 바꾸지 않음
- `tools/model_register.py list --name tissue-act` → 등록된 버전이 없습니다. 학습·채점 뒤 첫 버전으로 올릴 예정

### 09:27 [성공] 학습 50,000번 끝 (loss 0.025)

### 09:28 [실행] 안 배운 5회 채점 (tools/act/evaluate.py, tip_error.py)
- 관절 차이 (가만히 있으면): 0.1초 뒤 2.49도(0.87), 1초 4.10(8.96), 5초 13.27(32.61). 닫는 때 차이 -0.1~+0.2초
- 배운 회는 5초 뒤에도 1.54도 → 외운 정도가 큼 (자료가 적음). 40,000번 저장본이 관절 차이는 조금 낫고(5초 11.92) 손끝 오차는 비슷
- 손끝 오차, 닫기 1초 전에 물었을 때 옆: 192018 3mm, 192510 41mm, 194013 3mm, 194643 6mm, 195309 6mm. 높이 최대 9mm (192018)
- [실패] 192510 (365,230, 왼쪽 끝): 약 40mm 빗나감. 60mm 안의 학습 자리가 1개, y 200 넘는 학습은 3회뿐 → 자료 부족으로 추정
- 한계: 녹화된 장면을 보여 준 채점이라 실제로는 오차가 쌓여 더 나쁠 수 있음. 실물 시험 안 함

### 09:28 [성공] 전체 테스트: legacy 2,853개, 모의 데모 7/7, tools/tests 5개. ros2_ws와 vision은 실행 안 함

### 09:30 [성공] MLflow에 tissue-act v1 등록 (50,000번). 올린 파일 크기가 원본과 같음. approve는 안 함

## 마무리
- 된 것: 학습 끝, 채점, 도구를 tools/act로 옮김, 모델 v1 등록
- 안 된 것: 실물 시험, 로봇에서 모델을 돌리는 프로그램(bedside_vla)
- 다시 시도하지 말 것과 이유: 같은 자료로 더 오래 학습하기. 40,000번과 50,000번의 점수가 비슷함
- 다음 사람이 할 일: y 200 넘는 자리와 -100 아래 자리 녹화 추가, 모델 실행 프로그램 만들기 → 모의 → 느린 실물 시험
