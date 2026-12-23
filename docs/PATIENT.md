# 환자 판단 (patient.py)

    python -m leash_arm.run --mock --patient      # 로봇 없이 해 보기
    python -m pytest -q tests/test_patient.py     # 이 부분만 시험 (몇 초)

`--patient`를 빼면 환자 판단이 꺼진다. 환자 장면에는 반드시 붙인다. `tools/run_live.py`(음성·대시보드)에는 아직 연결하지 않았다.

## 해 보기
1. 위 명령으로 켜고 `물 줘` → 예시 카드가 금식이라 거부하고 간호사를 부른다.
2. `config/patient_card.yaml`에서 `npo: false`로 바꾸고 저장한 뒤 다시 `물 줘` → 트레이에 놓는다. 프로그램을 다시 켤 필요 없다.
3. `아파` → 바로 정지, 긴급 호출.

카드의 `updated_at`이 12시간보다 오래되면 거부한다. 고칠 때마다 시각도 바꾼다.

## 순서
긴급 단어 → 게이트 1 환자 규칙(카드, 오늘 준 양) → 기존 게이트 1 + LLM 계획 → 계획 재확인 → 게이트 2 → 실행(든 물건은 구간마다 카드 다시 확인)

## 장비에서 바꿀 값 (config/patient.yaml, 모두 임시값)
- `trays`: 왼쪽·오른쪽 트레이 좌표. 왼쪽·오른쪽은 환자 기준
- `items.water_cup.ml`: 컵에 담는 양
- `card_max_age_h`: 카드를 믿는 시간

## 아직 없는 것
- 로봇이 움직이는 동안 "아파"를 듣는 마이크 코드. 받는 쪽은 있다: 다른 스레드에서 `pipeline.handle("아파")`를 부르면 멈춘다
- 간호사 화면, 카드 입력 화면. 지금은 터미널 알림과 `logs/nurse_calls.jsonl`
- 수액 줄 우회, 식사 보조 동작, 안경·휴지 등 새 물체 등록
- 실제 LLM과 실물 로봇 시험
