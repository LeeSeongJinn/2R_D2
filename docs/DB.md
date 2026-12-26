# DB — Neo4j + PostgreSQL

2026-12-23 결정. manager와 robot은 `store:=neo4j`일 때 읽는다 (`bedside_core/store/neo4j_store.py`, 기본은 파일). `tools/patient_card.py`은 파일 카드만 고치고 Neo4j의 카드는 아직 못 고친다. `requests`와 `nurse_calls`는 테이블만 있고 아직 쓰지 않는다.

| 저장소 | 담는 것 | 두는 곳 |
|---|---|---|
| Neo4j | 환자 상태, 알레르기·질환·약과 금지 관계, 전달하는 물건의 섭취 정보, 물건 지식(vision) | DB PC |
| PostgreSQL | 요청, 섭취, 간호사 호출 기록 | DB PC (`docker/compose.yaml`, 5434) |

DB PC는 로봇 PC와 다른 컴퓨터다. 로봇 PC는 유선망으로 접속한다.

## Neo4j — 환자 상태

`tools/patient_card.py`가 쓰고, manager와 robot은 정해 둔 조회로 읽기만 한다.

```
(:Patient {id, npo, swallow, head_up, fluid_limit_ml, allergy_checked, updated_at, updated_by})
(:Patient)-[:ALLERGIC_TO]->(:Ingredient {id})
(:Patient)-[:HAS_CONDITION]->(:Condition)-[:FORBIDS_INGREDIENT]->(:Ingredient)
(:Patient)-[:TAKES]->(:Medication)-[:FORBIDS_INGREDIENT]->(:Ingredient)
(:Product {id, names, intake, ml, info_checked})-[:CONTAINS]->(:Ingredient)
```

- `Product.id`는 `items`의 코드(water, tissue, charger)이고, vision의 물건 지식과는 이 값으로 맞춘다.
- **라벨 `Item`, `Use`, `Property`, `Part`, `State`, `Action`, `Device`는 쓰지 않는다.** `vision/scene_graph`가 다시 넣을 때 이 라벨의 점을 모두 지운다. 환자·안전 정보를 거기에 연결하면 관계가 사라지고 "금지 없음"으로 보일 수 있다.
- 무료판(Community)은 데이터베이스가 하나라 두 그래프가 같은 곳에 있다. 계정 권한 구분도 없으므로 쓰기는 backend만 하기로 약속한다.
- 관계가 없는 것과 확인하지 않은 것을 구분한다. `allergy_checked`, `info_checked`가 참이 아니면 마실 것·음식을 거부한다.
- 금식·삼킴·상체·수분 한도가 비어 있거나 `updated_at`이 오래되면 거부한다 (`bedside_core/safety/patient.py`).
- 조회문은 코드에 적힌 것만 쓴다. LLM이 만든 조회문을 받지 않는다.

## PostgreSQL — 기록

| 테이블 | 주요 항목 | 쓰는 쪽 |
|---|---|---|
| `requests` | id, patient_id, 시각, 들은 문장, 의도, item_id, 판정, 이유, 결과, 해석한 모델, 걸린 시간 | manager |
| `intakes` | patient_id, item_id, request_id, 전달한 양, 시각 | manager |
| `nurse_calls` | call_id, request_id(없을 수 있음), 이유, 긴급, 시각, 확인 시각 | manager, backend(확인) |

안내 문서 검색(벡터)을 어느 DB에 둘지는 그 기능을 만들 때 정한다.

## 읽는 방식
- 배경 스레드가 `refresh_s`(0.3초)마다 읽고, 판정은 메모리의 최근 값을 쓴다. 그래서 DB가 느려도 정지와 호출이 밀리지 않는다.
- 마지막으로 성공한 조회를 시작한 때부터 `timeout_s`(1초)가 지나면 거부한다. 카드 변경은 최대 1초 늦게 반영될 수 있다.
- 질환·약의 `FORBIDS_INGREDIENT` 관계가 없으면 "금지 없음"으로 본다. 미입력과 구분하는 표시는 아직 없다.
- 한 번의 읽기·쓰기가 `timeout_s`의 3배를 넘기면 그 연결을 버리고 새로 연결한다.
- 못 쓴 섭취 기록은 메모리에서 다시 시도한다. 노드를 끄면 사라진다.

## 규칙
- 금식 여부 등 안전 항목은 `NOT NULL`로 두고 기본값을 주지 않는다. 카드가 없거나 오래되면 거부한다.
- Neo4j가 끊기거나 늦으면, 또는 섭취 기록을 읽지 못하면 전달(마실 것)을 거부한다. 정지와 호출 알림은 DB 없이 동작한다.
- 섭취량은 전달한 양 기준. 기록에 실패하면 이후 마실 것을 거부한다.
- 접속 정보(`NEO4J_URI`, 계정, 비밀번호, PostgreSQL)는 `.env`(git 제외). 화면은 backend를 거친다.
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
