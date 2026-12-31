# 침상 케어 로봇팔 아키텍처 설계

작성 2026-12-23. 기준은 노션 '협동2' 메인 페이지와 같은 날 대화에서 정한 내용이다. 노션 하위 페이지와 기존 코드는 기준이 아니다.

## 1. 목적

침대에서 움직이기 어려운 환자가 말로 요청하면 두산 M0609가 물건을 가져다준다. "저거"라고 하면 시선으로 대상을 추정하고 확인한 뒤 가져온다. 환자에게 해로운 요청은 거부하거나 바꿔서 하고 간호사를 부른다.

- 목표: 물통·곽티슈·충전기(선) 전달, "아까 먹던 거 다시 줘", 안내 질문 답변(면회 시간 등, 시연용 문서), 말로 자리 바라보기, 긴급 호출, 화면 4개.
- 이후 범위: 협탁 치우기(`tidy`, 실행할 액션이 아직 없음).
- 하지 않는 일: 환자 몸 들기, 자세 바꾸기, 투약, 의료기기 조작.
- 실패로 보는 것: 환자 상태상 주면 안 되는 것을 주는 것, 정지가 늦거나 안 되는 것.

## 2. 구성 방식 비교

| 방식 | 장점 | 단점 |
|---|---|---|
| 파이썬 프로그램 하나 | 가장 빨리 만듦 | 팀원끼리 코드가 얽히고 다른 처리가 정지를 늦출 수 있음 |
| 모든 모듈을 ROS 2 노드로 | 분업이 깔끔 | 메시지와 실행 관리 부담이 큼 |
| **섞기 (채택)** | 장치를 다루는 부분만 노드, 판단은 순수 파이썬 | 노드 사이 메시지를 먼저 정해야 함 |

## 3. 구조

```
[입력]
  마이크 ──→ voice ──┬─ "멈춰"/"아파" ──→ robot, manager, backend
                     └─ 문장 ──→ manager
  고정 카메라 ─→ gaze ── 시선 ──→ manager
             └→ 사람 감시 ──→ robot
  손목 D435 ──→ perception ─ 물체 위치 → manager, robot
[판단]
  manager (FSM) ─ core/llm (LangChain → Claude / GPT)
                ├ core/safety (환자 상태 판단)
                └ core/store (Neo4j, PostgreSQL)
[동작]
  manager ─ LookAt / Deliver → robot → M0609 · RG2
                                 ↕ 전용 연결
                            VLA PC (담당자)
[화면]
  frontend ↔ backend (FastAPI) ↔ ROS 2 · Neo4j · PostgreSQL
```

```
ros2_ws/src/
  bedside_interfaces/   msg, srv, action
  bedside_core/         ROS를 import하지 않는 파이썬 (dialog, safety, llm, store, rag)
  bedside_manager/  bedside_voice/  bedside_gaze/  bedside_perception/
  bedside_robot/        로봇·그리퍼 명령은 여기서만
  bedside_vla/          VLA PC와 잇는 연결부
  bedside_bringup/      mock / real launch
backend/app/  frontend/  docs/  venvs/
```

colcon은 `ros2_ws`에서만 돌린다.

| 이름 | 형식 | 보내는 쪽 → 받는 쪽 |
|---|---|---|
| 인식 문장 | `Utterance` | voice → manager |
| 요청 진행 | `TaskStatus` | manager → backend |
| 정지·긴급 | `Emergency` (STOP / EMERGENCY) | voice, 환자 화면 입력(STOP만, 모의) → robot, manager, backend |
| 생존 신호 | `Heartbeat` | voice, gaze → robot |
| 시선 | `GazeTarget`(보는 물건 이름), `GazeRay`(직선) | gaze → manager |
| 사람 감시 | `HumanState` | gaze(고정 카메라) → robot |
| 물체 목록 | `DetectedObjects` | perception → manager, robot |
| 바라보기 | action `LookAt` (시선 또는 자리 이름) | manager → robot |
| 전달하기 | action `Deliver` | manager → robot |
| 정지 해제 | srv `ReleaseStop` | backend → robot |
| 로봇 상태 | `RobotStatus` | robot → manager, backend, voice |
| 간호사 호출 | `NurseCall` | manager → backend |
| 환자용 질문 | `PatientPrompt` | manager → backend, voice |

ROS 메시지의 길이 단위는 m, 각도는 rad. 두산의 mm·도 변환은 `bedside_robot` 안에서만 한다.

### 좌표 기준 (제안, 실물 확인 전)

- `GazeRay`, `HumanState`, `DetectedObjects`의 좌표는 모두 **로봇 베이스(`base_link`)** 기준이다. 보내는 쪽이 변환해서 보낸다. robot 노드는 다른 `frame_id`를 거부한다. `DetectedObject.position`은 물건을 감싸는 **상자의 한가운데**다 (윗면 높이 = z + size.z/2, 2026-12-24).
- 고정 카메라 → 베이스: 고정값 TF. 보정과 발행은 gaze 담당. 카메라를 옮기면 다시 보정한다.
- 손목 카메라 → 플랜지: 고정값 TF(손-눈 보정). 플랜지 자세는 촬영 시각의 로봇 자세를 쓴다. 변환은 perception 담당, 로봇 자세 발행은 robot 담당.
- 프레임 이름은 `bedside_bringup/config/common.yaml`에만 적는다. 두산 드라이버의 실제 베이스 프레임 이름은 확인해야 한다.
- 변환을 못 하면 좌표를 보내지 않는다(`HumanState`는 `valid=false`).

## 4. 플로우차트

```
대기
 ↓ 말 들림
해석 (LLM)
 ├─ 못 알아들음 ──→ 되묻기 (잇달아 2번까지, 그 뒤에는 조용히) → 대기
 ├─ 간호사 불러 ──→ 간호사 호출 → 대기
 ├─ "어지러워"·"도와줘" 등 → 간호사 호출 (정지 없음, LLM 없이) → 상태 유지
 ├─ 안내 질문 ───→ 문서 검색 → 답하기 → 대기  (없으면 간호사 호출)
 ├─ "협탁 봐" ───→ 바라보기 → 대기
 ├─ "다시 줘" ───→ 기록 조회 → 검출 → 확인
 ├─ "저거 줘" ───→ 시선 → 바라보기 → 검출 → 확인
 └─ "물통 줘" ───→ 검출 (안 보이면 협탁 보기 → 그래도 없으면 "옆을 둘러볼까요?") → 확인
확인 ("이거 맞나요?")
 ├─ 아니 → 다음 후보. 두 번이면 이름을 묻는다
 ├─ 취소, 응답 없음 → 대기
 └─ 응 → 환자 상태 판단
환자 상태 판단
 ├─ 거부 → 이유 말하기 → 대기   (자동 호출 없음. 환자가 "간호사 불러"로 부른다. 2026-12-25 사용자 결정)
 ├─ 바꿔 실행 → 놓는 자리 변경은 바로 실행, 물건 변경은 검출·확인부터 다시
 └─ 허용 → 실행
실행 (robot이 출발 전 검사)
 ├─ rule: 접근 → 잡기 → 들기 → 이동 → 놓기 → 복귀
 └─ vla : 시작 → (제안 → 검사 → 이동) 반복 → 놓였는지 확인
     (rule 실행 중 "취소": 원래 자리에 놓고 출발 위치로. 놓기 시작 뒤에는 받지 않음 — 2026-12-25-cancel-return-design.md)
완료 → 기록 → 대기
```

여러 물건을 한 번에 말하면 항목마다 확인과 상태 판단을 한다.

## 5. 정지

```
"멈춰"            → 정지 (호출 없음)
화면 "멈춤"       → 정지 (호출 없음, 모의 전용)
"잠깐만"/"안 돼"  → 로봇이 움직이는 중에만 정지
"아파" / "숨차"   → 정지 + 간호사 호출
검사 위반, 연결·생존 신호 끊김, 시간 초과 → 정지 + 이유 기록
정지됨 → 해제 → 대기
```

- 감시·생존 신호 끊김이나 검사 위반이 지금도 남아 있으면 해제를 거부한다. "멈춰"와 "아파"는 지나간 사건이라 해제할 수 있다.
- 긴급 알림은 backend가 `Emergency`와 `NurseCall`로 두 번 받으므로 `event_id`(긴급 호출의 `call_id`)로 중복을 거른다.
- 해제는 대기로 돌아갈 뿐 **이전 동작을 이어서 하지 않는다.**
- 해제 주체의 기본값은 간호사 화면이다. "멈춰"로 멈춘 경우의 해제 주체는 미정이다.
- 물건을 쥔 채 멈추면 새 전달을 거부한다. 쥔 물건의 처리 방법은 미정이다.

## 6. 안전 규칙

- 규칙 코드는 `bedside_core/safety` 한 곳. manager가 환자 상태를 판단하고, **robot 노드가 출발 직전에 환자 상태를 다시 확인**하며 경로 검사와 실행 중 감시를 한다. `object_id`와 `label`이 어긋나면 거부한다. `object_id`가 빈 요청은 `fetch_link.search`의 물건을 로봇 서버가 돌아보고 찾는 것만 받는다 (금식·사람 감시·카메라 끊김 검사는 같다).
- 로봇 명령은 `bedside_robot`만 낸다. 이동 중에도 정지를 받아야 한다.
- 정지와 긴급은 LLM, FSM, DB, 백엔드를 거치지 않는다.
- voice는 마이크 프레임이 계속 들어오고 음소거가 아닐 때만 생존 신호를 보낸다. 음량이 작은 것은 고장이 아니고, 프레임이 끊기거나 값이 거의 흔들리지 않으면(음소거) 고장이다.
- voice의 생존 신호가 끊기면 정지한다. 정지 지연 목표는 측정 전 임시값 1초 이내.
- 음성 정지는 물리 비상정지를 대신하지 않는다.
- 고정 카메라가 사람 감시 정보(머리, 몸, 손)를 보낸다. 환자는 늘 침대에 있으므로 아무도 안 보이면 안전이 아니라 감시 실패로 본다. 준비되기 전에는 사람 근처에서 움직이지 않는다. 손목 카메라로는 이동 중 손을 볼 수 없다.
- 감시 데이터가 끊기거나 오래되면 정지한다. 카메라가 같은 그림만 보내거나 자리가 움직여도 끊긴 것으로 본다.
- 정지는 원인이 없어진 뒤에만 풀린다. 사람이 아직 팔 가까이 있거나, 신호가 끊겨 있거나, 멈춘 것을 확인하지 못했으면 `ReleaseStop`이 실패한다.
- 사람과의 거리와 금지 구역(환자 몸, 줄, 기기)은 손끝만이 아니라 팔 전체(어깨–팔꿈치–손목–손끝)로 본다.
- 카메라는 드라이버 노드 하나만 연다. 손목 카메라의 좌표는 촬영 시점의 로봇 자세로 변환한다.
- 전달은 손에 쥐여 주지 않고 정해진 자리에 놓는다.
- 되돌리기(`destination: origin`)는 마지막으로 건넨 물건을 테이블의 원래 자리로 옮기는 것이다. 환자에게 주는 것이 아니라서 환자 카드는 보지 않는다. 정지, 사람 감시, 길 검사는 전달과 같이 받는다. 물건이 테이블에 있고 원래 자리가 비었는지는 출발 전에 다시 잰다.
- 휴지 상자(`destination: closer`)는 그리퍼보다 넓어 잡지 않고 민다. 옆면에 똑바로만 밀고, 끝까지 가는 길이 없으면 출발하지 않는다. 밀고 있는 상자의 맨 앞도 사람과의 거리에 넣는다.
- 충전기 꽂기는 재어 둔 자리에서만 하고, 힘 제어 대신 천천히 가는 이동을 힘으로 끊는다. 누르는 힘은 사람 근처의 한계(8N)를 넘지 않게 두었다.
- 티치펜던트 안전 설정은 코드로 바꾸지 않는다.

## 6-1. 손목 RealSense로 집을 물체 고르기

```
손목 D435 → 드라이버 노드 → perception: 검출(컬러) + 거리(깊이) → 로봇 좌표
   → manager: 요청한 이름과 맞는 후보 고르기("저거"는 시선 방향으로) → 확인 → Deliver
```

- 로봇이 멈춘 자세에서 잰다. 좌표 = 촬영 시점 로봇 자세 × 손목-카메라 보정 × 카메라 좌표.
- 보정값은 `ros2_ws/src/bedside_perception/config/flange_to_cam.npy`(이전 작업의 값, 실물 재검증 전)를 쓰기 전에 다시 확인한다.
- 검출 모델은 RF-DETR(`objects-rfdetr`)로 정했다 (2026-12-24, 검증 사진 비교). 실물 평가와 approve 전이다. 마스크와 깊이로 위치를 재는 계산은 `bedside_perception/objects.py`.
- 신뢰도가 낮거나 후보가 없으면 집지 않고 되묻는다.

## 7. LLM

- manager만 `bedside_core/llm`을 부른다. LangChain으로 Claude와 GPT를 설정에서 바꾼다. 에이전트와 LangGraph는 쓰지 않는다.
- 의도: deliver, choose, that, undo, call_nurse, cancel, unknown (2026-12-24 구현). repeat_last, look_at, ask_info, tidy는 이후.
- "저거", "되돌려줘", 간호사 호출은 규칙으로 처리한다. LLM이 끊겨도 "물통 줘"처럼 이름과 달라는 말뿐인 문장은 알아듣는다.
- choose: 맞는 물건이 둘 이상이면 "물, 휴지 중에 어느 것을 드릴까요?"라고 되묻는다.
- Claude는 공식 anthropic SDK, GPT는 LangChain으로 부른다. 보내는 글과 형식은 `llm/schema.py` 하나를 같이 쓴다.
- 출력은 JSON 스키마 방식의 구조화 출력. 좌표는 만들지 않는다. 안전 판정은 하지 않되, 명령 위험 점수만 올릴 수 있다 (2026-12-30, `2026-12-30-command-screen-design.md`). 환자 카드는 보내지 않는다.
- 정지어, 긴급어, 확인 대답은 규칙으로 처리한다.
- 안내 질문: PostgreSQL pgvector 검색(RAG) 후 **문서에 있는 내용만** 답한다. 없거나 진료·약·식이 질문이면 간호사에게 넘긴다. 임베딩 모델은 미정.
- 로봇 동작과 거부 안내는 정해 둔 문구를 쓴다.
- 시간 초과, 오류, 거절, 형식 오류, unknown이면 움직이지 않는다.
- Langfuse로 추적한다(제안). 꺼져도 동작한다. 모델을 바꾸면 평가 문장을 다시 돌린다.

## 8. VLA (담당자 범위, 외부 PC)

- 모델 학습, 추론, 데이터 수집은 담당자가 한다.
- 우리 범위: 연결부(`bedside_vla`), 매 스텝 검사(작업 영역, 금지 구역, 속도, 이동 거리, 힘), 끊기거나 늦으면 정지, 놓였는지 확인.
- 물건 설정의 `executor: rule | vla`로 실행 방식을 고른다.
- 남은 위험: 경로를 미리 검사할 수 없다. 연결 규격은 정하지 않았다.

### VLA와 맞출 것 (2026-12-23 확인: 같은 M0609, 같은 손목 RealSense)

- 모델은 담당자에게 받아 연결한다. 모델 파일과 함께 실행 코드, 라이브러리 버전, 입력·동작 형식과 단위, 주기, 학습한 지시 문장을 받는다.
- 학습과 실행에서 같게 둔다: 카메라 장착 위치와 각도, 해상도와 프레임, 컬러/깊이 사용, 그리퍼와 손끝 고무, 작업대 배치, 조명.
- 카메라는 드라이버 하나만 열고 perception과 VLA가 함께 받아 쓴다.
- 데이터 녹화는 이 로봇과 카메라로 한다. 사용 시간을 담당자와 나눈다.
- 카메라를 다시 달면 좌표 보정과 VLA 성능을 다시 확인한다. 장착 상태를 사진으로 남긴다.
- 미정: 모델을 돌릴 컴퓨터, 고정 카메라를 VLA 입력에 쓸지.

### VLA 흐름 (설계안, 아직 만들지 않음)

```
수집(로봇 PC) → LeRobot 형식 변환 → 학습 → 모델 저장(버전) → 실행(VLA PC) → 평가 → 실패 조건을 더 수집
실행: 카메라 영상·로봇 상태·지시 → VLA → 동작 묶음 → bedside_vla → robot(매 스텝 검사) → M0609
```

### 모델: ACT (2026-12-23 사용자 확정)

- VLA 자리에는 ACT를 쓴다. 지시 문장을 입력으로 받지 않으므로 작업마다 모델을 두고, 어느 모델을 쓸지는 manager가 고른다.
- 이 노트북(8GB)에서 시작한다. SmolVLA 등은 필요해지면 다시 검토한다.
- **2026-12-24에 바뀜:** 물건이 여럿이라 SmolVLA 하나로 간다. 모델은 물건 가까이 가는 길까지만 맡고, 마지막은 깊이로 재어 잡는다. ACT는 티슈 비교용으로 남긴다. 자세한 것은 docs/IMITATION_LEARNING.md.
- lerobot은 numpy 2가 필요해 ROS와 다른 가상환경·다른 프로세스로 둔다.

### 카메라와 녹화 값 (`ros2_ws/src/bedside_robot/handover/leash_arm/hw/record.py`, `stream.py`)

| 항목 | 값 |
|---|---|
| 손목 카메라 해상도 | 848×480 (설정값. 켜져 있는 카메라 노드를 쓰면 그 노드 설정을 따른다) |
| 컬러, 깊이 | 초당 10장. 깊이는 컬러에 정렬한 16비트 PNG(mm) |
| 그림 시각 | 카메라가 준 촬영 시각 |
| 로봇값 | 관절 100Hz, 힘·토크 30Hz. 그림마다 그 순간 값을 `synced.jsonl`에 |

- 시각을 맞추기 전의 녹화는 그림과 로봇값이 어긋나 학습에서 뺀다 (작업 로그 `…KimSeonWoo_VLA녹화시간맞추기.md`).
- 움직이는 중의 실제 녹화는 아직 확인하지 않았다.

### 담당자와 정할 것

LeRobot 버전(저장소에 적혀 있지 않음), 깊이를 학습 입력으로 쓸지, 동작 값(손끝 변화량 또는 관절각)과 주기, 작업이 끝났음을 아는 방법, 모델 전달 방법(버전 지정).

### 평가

- VLA는 성공 여부를 알려 주지 않는다. 사람 입력(성공/실패와 종류)을 기준으로 하고, 그리퍼 폭·힘·카메라 자동 판정은 사람 판정과 맞춰 본 뒤에 쓴다.
- 기록: 시각, 모델 버전, 지시 문장, 물건과 위치, 성공, 실패 종류, 위험 동작(범위·속도 거부 횟수), 걸린 시간. 처음에는 CSV, 이후 DB.
- 모델 버전끼리는 같은 위치·조건으로 비교한다. 성공률과 위험 동작 횟수를 따로 본다.

## 9. 백엔드, 프론트엔드, 저장

- FastAPI. ROS와 닿는 코드는 `ros_bridge.py` 하나. 로봇 이동 명령은 보내지 않는다. 예외는 정지 해제 요청뿐이며 해제해도 로봇은 움직이지 않는다.
- 백엔드나 manager가 죽어도 robot의 정지는 동작한다. 긴급 알림은 backend가 voice에서 직접 받는다.
- 화면: 간호사 호출 알림, 환자 상태 입력, 로봇 상태 모니터, 환자용 화면(질문 표시, 대답은 음성).
- 환자 상태는 Neo4j(DB PC), 요청·섭취·호출 기록은 PostgreSQL. 구조는 `docs/DB.md`. 접근 코드는 `bedside_core/store`.
- 다른 컴퓨터는 가능하면 backend API로 접속한다. DB에 직접 접속해야 하면 허용할 IP와 계정을 정하고, 화면용 계정은 필요한 권한만 준다.

| 데이터 | 항목 |
|---|---|
| 환자 상태 | 가명, 금식, 수분 한도, 삼킴, 상체 세움, 알레르기, 쓸 수 있는 손, 수정 시각, 변경 이력 |
| 물건 | 이름, 별칭, 섭취 여부, 1회 양, 성분, 잡는 폭, executor, 마지막 위치 |
| 자리 | 이름, 별칭 (로봇 좌표는 `config/`) |
| 안내 문서 | 조각, 임베딩, 시연용 표시 |
| 요청 기록 | 시각, 들은 문장, 의도, 대상, 판정, 이유, 결과 |
| 섭취 기록 | 시각, 물건, 전달한 양 |
| 간호사 호출 | 번호, 시각, 이유, 긴급 여부, 확인 시각 |

```
patients 1─N patient_cards            (변경 이력, 최신 것이 현재 상태)
patients N─N ingredients  (patient_allergies)
items    N─N ingredients  (item_ingredients)
patients 1─N requests N─1 items
requests 1─N nurse_calls
patients 1─N intakes N─1 items
items    N─1 places                   (마지막 위치)
```

- DB가 끊기거나 카드가 없거나 오래되면 전달을 거부한다. **정지와 호출 알림은 DB 없이도 동작한다.**
- 섭취량은 전달한 양 기준. 기록에 실패하면 이후 마실 것을 거부한다.
- 저장하지 않는 것: 음성, 얼굴·시선 영상, 실제 환자 개인정보. 설정값은 각 패키지의 `config/`, 키와 비밀번호는 `.env`.

## 10. 기존 코드 이전

`legacy/`는 2026-12-24에 없앴다. 남아 있던 코드는 바꾸지 않고 `ros2_ws/src/bedside_robot/handover/`로 옮겼다 (실물 미확인). 아래 표의 "원본"은 `handover/` 안의 파일이다. 목표는 필요한 것을 새 패키지로 옮기고 `handover/`를 없애는 것이다. 원본은 옮긴 것이 검증되고 쓰는 곳이 없어지면 지운다.

| 기존 | 새 위치 / 처리 | 상태, 삭제를 막는 것 |
|---|---|---|
| `replay.py`, `dash.py`, `topdown.py`, `dashboard.yaml`, `demo_script.yaml` | 버림 | 삭제함 |
| `robot.py` (두산·RG2) | `bedside_robot/real_arm.py`, `rg2.py`, `bedside_robot/config/real.yaml` | 이동은 바라보기만, 실물 미검증. 원본은 `serve_robot.py`, `wrist.py`, `vision/`이 씀 |
| `executor.py`, `planner.py`, `world.py` | `bedside_robot` | 이동 중 감시만 옮김(가짜 팔). 자동 재개·재계획은 옮기지 않음. 잡기 확인·건네주기는 안 옮김 |
| `perception.py`, `hw/wrist.py` | `bedside_perception`, `bedside_robot` | 안 옮김. `gaze_ui`가 `tools/serve_robot.py`를 씀 |
| `patient.py`, `gates.py` | `bedside_core/safety` | `patient.py`는 일부만. `gates.py`는 작업 영역·금지 구역·사람 거리·물체 이동만 `safety/path.py`로 옮김. 명령 검문(TaskGate)은 `safety/command.py`로 옮김 (2026-12-30, manager·FSM만). 날·액체 규칙, 우회는 안 옮김 |
| `pipeline.py` | `bedside_core/dialog`, `bedside_manager` | 일부만 |
| `voice.py`, `hw/listen.py` | `bedside_voice` | 옮김. 원본은 `tools/pick_by_voice.py`가 씀 |
| `config/flange_to_cam.npy`, `geom.py` | `config/`, `bedside_perception` | 안 옮김. `vision/`이 읽음 |
| 보정·점검 도구 (`tools/`, `hw/checks.py`, `hw/calib.py`) | 미정 | 새 구조에 대응하는 도구가 없음 |
| `liquid.py`, `action_judge.py` | 팀 결정 | 새 구조에 가져갈지 정해야 함 |

## 11. 만드는 순서

1. 인터페이스와 가짜 노드로 장비 없이 끝까지 연결
2. "멈춰"/"아파" 정지와 환자 상태 판단
3. 고정 카메라 보정과 사람 감시(머리, 몸, 손). 끝나기 전에는 사람 근처로 움직이지 않는다
4. 이름을 말하면 물통 전달, 간호사 호출
5. "저거" + 시선 + 확인, 다시 줘, 안내 답변, 자리 바라보기
6. 곽티슈(VLA 연결), 충전기: 꽂아 둔 선 전달 → 멀티탭 꽂기

M0609 연속 동작 확인은 VLA 담당자와 누가 할지 정해 1과 함께 시작한다.

## 12. 아직 정하지 않은 것 (기본값)

| 항목 | 기본값 |
|---|---|
| 환자를 보는 카메라 | 고정 카메라 있음 (확인함). 로봇 좌표 보정 필요 |
| DB 위치 | Neo4j·PostgreSQL 모두 DB PC (로봇 PC와 별도) |
| LLM 모델 | Claude·GPT 전환, 구체 모델과 시간 제한은 측정 후 |
| 추적 | Langfuse |
| 임베딩 모델 | 미정 |
| "멈춰" 해제 주체, 쥔 물건 처리 | 간호사 화면 / 미정 |
| VLA 연결 규격 | 담당자와 미정 |
| 곽티슈 잡는 면 폭 (그리퍼 약 100mm) | 120x117mm (녹화에서 잼). 잡지 않고 민다 |
| 음식 | 시나리오에 "밥"이 있으나 물체 목록에는 없음 |
| 프론트엔드 기술 | 미정 |

2026-12-26 덧붙임: "저거"를 화면에서 고르기 (`screen_boxes`, `TaskStatus.step=choose`). 자세한 것은 `2026-12-24-patient-screen-design.md`와 `docs/INTERFACES.md`.

2026-12-27 덧붙임: 환자 화면의 시선 켬/끔 (`gaze_enabled`, backend → manager). 끄면 "저거"가 시선을 쓰지 않고 화면에서 고른다. 자세한 것은 `2026-12-27-gaze-toggle-design.md`.
