# DB — PostgreSQL + pgvector

설계안이다. 아직 설치하거나 만들지 않았다. DB는 이 컴퓨터에 둔다. 여러 컴퓨터에서 접속하기 때문에 PostgreSQL을 쓴다.

| 테이블 | 주요 항목 | 쓰는 쪽 |
|---|---|---|
| `patients` | id, 가명 | backend |
| `patient_cards` | patient_id, 금식, 수분 한도(ml), 삼킴, 상체 세움, 쓸 수 있는 손, 수정 시각, 수정한 사람 (변경마다 새 행) | backend |
| `ingredients`, `patient_allergies`, `item_ingredients` | 성분과 연결 | backend, 초기 등록 |
| `items` | 이름, 별칭, 섭취 여부, 1회 양, 잡는 폭, executor(rule/vla), 마지막 위치(place_id, 본 시각) | 초기 등록, manager |
| `places` | 이름, 별칭 (로봇 좌표는 각 패키지의 `config/`) | 초기 등록 |
| `requests` | id, patient_id, 시각, 들은 문장, 의도, item_id, 판정, 이유, 결과 | manager |
| `intakes` | patient_id, item_id, request_id, 전달한 양, 시각 | manager |
| `nurse_calls` | call_id, request_id(없을 수 있음), 이유, 긴급, 시각, 확인 시각 | manager, backend(확인) |
| `guide_chunks` | 문서 이름, 조각, 임베딩(vector), 시연용 표시 | 문서 넣기 |

## 규칙
- 금식 여부 등 안전 항목은 `NOT NULL`로 두고 기본값을 주지 않는다. 카드가 없거나 오래되면 거부한다.
- DB가 끊기면 전달을 거부한다. 정지와 호출 알림은 DB 없이 동작한다.
- 섭취량은 전달한 양 기준. 기록에 실패하면 이후 마실 것을 거부한다.
- 접속 정보는 `.env`(git 제외). 화면은 backend를 거친다.
- 저장하지 않는 것: 음성, 얼굴·시선 영상, 실제 환자 정보.

## VLA 데이터 (PostgreSQL에 넣지 않는다)

VLA 학습과 추론은 담당자 범위다. 아래는 LeRobot 데이터 형식을 쓸 때의 제안이며 담당자와 확인해야 한다.

    <데이터셋>/
      data/     parquet: 시각별 로봇 상태(관절, 그리퍼)와 동작
      videos/   mp4: 카메라별 영상
      meta/     json: 카메라 이름, 주기, 지시 문장

- 두는 곳: 담당자 PC의 디스크(백업 별도). git에 올리지 않는다.
- 영상에 사람 얼굴이 들어가지 않게 녹화한다.
- 우리 로봇으로 녹화하면 관절·그리퍼 상태와 카메라 영상을 우리 PC에서 보내야 한다. 누가 녹화 도구를 만들지는 미정.
