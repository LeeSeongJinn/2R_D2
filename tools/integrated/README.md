# 통합 프로그램

휴지, 컵, 물 가운데 **말한 것만** 가져다주고, 탁자의 컵과 병 자리를 **저장했다가 되돌린다**. 말로도 글로도 된다. 한 번에 켜는 것은 `start.sh`다.

## 켜기
⚠ 팔이 움직인다. 사람이 비상정지 옆에서 직접 켠다. 병은 빈 병, 팔 근처에 사람이 없을 때만 (사람 감시가 없다).

```
tools/integrated/start.sh              # 드라이버, 카메라, 모델 두 개, 통합 프로그램을 한 번에. 전부 말로
tools/integrated/start.sh --text       # 글로
tools/integrated/start.sh --check      # 모두 켜고 재기만 (팔은 안 움직임)
tools/integrated/start.sh --status     # 무엇이 켜져 있는지만
tools/integrated/start.sh --stop       # 이것으로 켠 것을 모두 끄기
```

이미 켜져 있는 것은 그대로 쓴다. 통합 프로그램을 `q`로 끝내도 나머지는 켜 둔다. 기록은 `logs/integrated/`에 남는다.
다른 PC에서는 모델을 MLflow에서 받아 `TISSUE_MODEL=<폴더> CUP_MODEL=<폴더>`를 앞에 붙인다 (tissue-smolvla v1, cup-pour-smolvla v1).
통합 프로그램만 따로 켜기: `tools/robot/arm_run.sh tools/integrated/run.py --voice`

저장·되돌리기 말을 LLM이 알아들으려면 저장소 최상위 `.env`에 `OPENAI_API_KEY=`를 적는다 (git에 올리지 않는다). 없어도 `저장`, `되돌리기`라고 똑같이 쓰면 된다.
음성은 등록한 목소리만 받는다: `data/voice_id/voiceprint.npz`(`tools/voice_id/enroll.py`)와 화자 모델이 있어야 켜진다. "멈춰"는 누구 말이든 듣는다. 비상정지를 대신하지 않는다.

## 환자 카드
출발하기 전에 환자 화면에서 고른 환자의 카드와 오늘 마신 양을 DB에서 읽고, 금식·삼킴·수분 한도·알레르기에 걸리면 이유를 말하고 가져다주지 않는다. 여러 개를 시키면 하나마다 다시 본다. 읽지 못해도 가져다주지 않는다. 물과 컵은 건네면 200ml로 적는다 (컵은 비었는지 모르므로 물이 든 것으로 본다).
`~/leash_venv`에 `neo4j==6.4.1`과 `python3-psycopg2`가 있어야 한다. DB 없이 하려면 `config.yaml`의 `card.store: file` (`data/patient/`, 적기는 `tools/patient_card.py`).
출발한 뒤에 카드가 바뀌는 것은 보지 않는다 (로봇 노드와 다르다). 되돌리기는 환자에게 주는 것이 아니라서 카드를 보지 않는다.

## 파일마다 하는 일

| 파일 | 하는 일 |
|---|---|
| `start.sh` | 필요한 것을 모두 켜고 `run.py`를 시작, 모두 끄기 |
| `run.py` | 통합 프로그램의 시작: 옵션, 연결, 조립 |
| `session.py` | 말이나 글 하나를 받아 할 일을 고르고 시킨다 |
| `jobs.py` | 휴지 뽑기, 컵 건네기, 물 따라서 건네기, 홈으로 |
| `stations.py` | 물건 하나를 재고 길을 찾아 집기. 길이 없으면 각도를 넓혀 다시 찾기 |
| `table.py` | 탁자 보기: 세 물건의 자리, 서로 피해 갈 것 |
| `hide.py` | 모델에 주는 사진에서 시키지 않은 물건 지우기 |
| `memory.py` | 저장, 되돌리기 |
| `card.py` | 화면에서 고른 환자의 카드로 가져다줘도 되는지 보기, 마신 양 적기 |
| `understand.py` | 저장·되돌리기 말을 LLM(GPT-4o)이 알아듣기. 그 말의 글자만 보낸다 |
| `voice.py` | 음성 프로그램(`bedside_voice`)과 잇기: 듣기, 말하기, "멈춰" |
| `config.yaml`, `settings.py` | 숫자 |

팔·카메라·재기의 바탕은 `tools/act/`(`record_pick.py`, `real_trial.py`, `pour_trial.py`, `fetch_thing.py`)와 `ros2_ws/src/bedside_robot/`에 있고, 여기서는 그것을 불러 쓴다.

## 무엇이 무엇을 정하나
- 다가가기: 배운 모델(SmolVLA). 마지막 맞추기, 잡기, 기울이기, 건네기: 카메라로 잰 자리와 코드
- 되돌리기: 모델과 LLM 없이 잰 자리로. LLM은 "언제 저장한 것으로"만 고른다
- 부딪힘 검사와 정지는 언제나 코드가 한다

## 되돌리기에서 길이 막히면
다른 것을 먼저 → 각도를 넓혀 다시 → 막거나 가리는 것을 잠깐 비켜 놓고 (또 막으면 다른 자리로) → 원래 자리에서 가장 가까운 곳(4~10cm). 다 안 되면 `못 옮김`이라고 알리고 홈에 있는다. 부딪힘 검사는 끄지 않는다.

시험: `tools/tests/test_integrated.py` (가짜 팔)
