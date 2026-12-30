# CLAUDE.md — 침상 케어 로봇팔 (Doosan M0609)

Claude Code는 이 파일을 매번 먼저 읽는다.

## 프로젝트 한 줄
침대에서 움직이기 어려운 환자가 말로 요청하면 물건을 가져다주고, 환자에게 해로운 요청은 거부하거나 바꿔서 하고 간호사를 부르는 로봇팔.

## 현재 상태 (2026-12-26, `main`과 `Pr_All`을 합침)
새 구조로 음성 → 확인 → 집기 → 건네기 → 되돌리기가 **장비 없이(모의)** 끝까지 이어진다. 시선("저거"), 환자 카드와 간호사 화면, 환자 화면(`screen:=true`, 모의 전용), 사람 감시도 이어져 있다. 진행표는 `docs/superpowers/plans/2026-12-24-notion-features.md`.
전달은 robot 노드가 로봇 서버(`tools/act/fetch_server.py`)에 맡긴다: 모의 `arm:=fetch`, 실제 `arm:=fetch_real`. 시선 쪽으로 카메라를 돌려 보고 가져오는 것도 로봇 서버가 한다 (모의만 확인, 실물 미확인). `arm:=real`은 바라보기만 있다. LLM은 `llm:=claude` 또는 `gpt`. `gpt`는 말을 도구로 바꾸고 어느 물건인지는 코드가 장면 그래프에서 찾는다 (AMP1 방식, `bedside_core/scene`·`llm/scene_tools.py`). "지금 테이블 저장해"와 "어제 저녁 테이블로 해 줘"도 된다 (`memory/tables.py`, `scene/restore.py`, 모의만 확인. 병과 컵도 옮기고, 컵은 비워 달라고 먼저 말한다). 저장소는 파일 또는 Neo4j(`store:=neo4j`)를 쓴다.
로봇 서버에 맡기는 팔은 전달 중 "취소"를 하면 **그 자리에 선다** (제자리에 돌려놓는 것은 가짜 팔뿐).
**충전기 어댑터를 집어서 멀티탭에 꽂기는 실물에서 됐다** (2026-12-29, 정해진 자리, 전원 뺀 멀티탭: 기존 방식 1회, 강화학습 2회. 강화학습 모델 `plug-ppo` v1은 사용 승인 전). `tools/act/plug_trial.py --press`로만 확인했다. 통합 프로그램에서 "충전기 꽂아 줘"로도 시킬 수 있지만 (2026-12-29) 실물 미확인이다. "충전기 줘"에 이어 꽂는 것은 꺼져 있다 (`top.yaml` `plug.use: false`). 고정대나 멀티탭을 옮기면 자리를 다시 재야 한다. docs/SETUP.md, docs/RESULTS.md.
그 밖에 실제 로봇으로 확인한 것은 2026-12-26까지 SmolVLA 티슈 뽑기 1회였다 (그 뒤의 실물 결과는 여기에 옮기지 않았다. `work_logs/`와 docs/RESULTS.md를 본다). 그때 병·컵·충전기 집기, 되돌리기, 음성으로 시작하는 전달, 사람 감시는 실물 미확인이었다. 로봇 서버의 SmolVLA(tissue-smolvla)는 티슈만 배웠다. 병을 집는 모델(cup-pour-smolvla v1)은 물 따르기에서 병까지 가는 데만 쓰고, 실물 확인과 승인 전이다 (docs/POUR.md). 눈으로 고르기는 마우스 흉내로만 확인했다.
이전 코드는 `ros2_ws/src/bedside_robot/handover/`에 그대로 옮겼다 (2026-12-24, 실물 미확인). 새 구조에 합치는 일은 남아 있다 (설계서 10장).

## 문서
| 문서 | 내용 |
|---|---|
| docs/superpowers/specs/2026-12-23-bedside-architecture-design.md | **기준 문서.** 구조, 플로우차트, 안전 규칙, 만드는 순서, 미정 항목 |
| docs/INTERFACES.md | 토픽, 액션, 서비스 |
| docs/DB.md | PostgreSQL + pgvector 테이블 (설계안) |
| docs/SETUP.md | 빌드와 실행 |
| docs/HW_SETUP.md | 장비 연결 순서 |
| docs/FIRST_RUN.md | 새 구조의 기능을 실물에서 처음 확인하는 순서 |
| docs/SIM.md | 물리 시뮬로 집기·건네기 시험 (로봇 없음) |
| docs/RESULTS.md | 장비에서 확인한 값 |

## 구조
```
ros2_ws/src/
  bedside_interfaces/   msg, srv, action
  bedside_core/         ROS를 import하지 않는 파이썬 (dialog, safety, llm, store, rag)
  bedside_manager/      FSM
  bedside_voice/  bedside_gaze/  bedside_perception/
  bedside_robot/        로봇·그리퍼 명령은 여기서만
  bedside_vla/          VLA PC와 잇는 연결부 (모델은 담당자 범위)
  bedside_bringup/      mock / real launch
docker/    DB PC 서버 (Neo4j, PostgreSQL, MLflow)
backend/  frontend/  tools/  docs/  venvs/  work_logs/
```

## 이전 코드(handover) 규칙 (2026-12-24 결정)
`legacy/`는 없앴다. 이전 프로그램은 코드를 바꾸지 않고 `ros2_ws/src/bedside_robot/handover/`로 옮겼다. **폴더만 옮긴 것이고 manager·safety에 합친 것은 아니다.**
- 새 기능은 `handover/`에 만들지 않는다. 새 구조(`ros2_ws/src/`의 패키지, `backend/`, `frontend/`, `tools/`, `vision/`)에 만든다. 옮길 위치는 docs/INTEGRATION.md.
- 새 패키지에서 `handover/`의 `leash_arm`을 import하지 않는다. 필요하면 새 패키지로 옮겨 온다.
- `handover/`를 고치는 것은 버그·안전 문제 수정과, 새 패키지로 옮긴 뒤의 삭제다. 안전 문제를 고치면 회귀 테스트를 남긴다.
- 옮긴 위치에서 실물로는 아직 돌려 보지 않았다.

## 설계 원칙
- 로봇·그리퍼 명령은 `bedside_robot`만 낸다. 이동 중에도 정지를 받아야 한다.
- "멈춰"·"아파"는 LLM, FSM, DB, 백엔드를 거치지 않는다.
- LLM은 `bedside_manager`만 부른다. 말을 의도로 바꾸고 문서에 있는 내용만 답한다. 좌표는 만들지 않는다. 안전 판정은 하지 않되, 명령 위험 점수만 올릴 수 있다 (환자 카드·경로 판정에는 관여하지 않는다, 2026-12-30).
- 환자 상태 판단은 `bedside_core/safety`에 둔다. robot 노드는 출발 직전에 다시 확인한다.
- DB가 끊기거나 환자 카드가 없거나 오래되면 전달을 거부한다. 정지와 호출 알림은 DB 없이 동작한다.
- 사람 감시가 준비되기 전에는 사람 근처에서 움직이지 않는다. 음성 정지는 물리 비상정지를 대신하지 않는다.
- ROS 메시지의 단위는 m, rad. 두산의 mm·도 변환은 `bedside_robot` 안에서만 한다.
- 음성, 얼굴·시선 영상, 실제 환자 개인정보는 저장하지 않는다. 키와 비밀번호는 `.env`에만 둔다.

## 하드웨어 안전 규칙 (절대)
아래의 `tools/`, `leash_arm`, `config`(이전 코드) 경로는 모두 `ros2_ws/src/bedside_robot/handover/` 기준이다.

1. **로봇·그리퍼를 움직이는 명령은 직접 실행하지 않는다.** 실행할 명령을 코드 블록으로 보여 주고, 사람이 별도 터미널에서 실행한 뒤 출력을 붙여 주게 한다.
   - 움직이는 명령: `tools/check_robot.py`, `tools/check_gripper.py`, `tools/calibrate.py`(--verify 포함), `python -m leash_arm.run`(real 모드),
     DSR_ROBOT2의 movej/movel/amovel/move_home, 그리퍼 open/close, set_tool_digital_output
     `tools/pick_by_voice.py`(`--mic`·`--look`·`--dry-run` 제외), `tools/serve_robot.py`(`--dry-run` 제외),
     `tools/probe/`의 `ctrlc_test.py`·`place_test.py`·`stop_latency.py`, 로봇 설정을 바꾸는 `tools/set_tool_tcp.py`
   - 새 코드: `tools/grasp/pick.py`(`--dry-run` 제외), `tools/grasp/cup_side.py`(`--dry-run` 제외), `tools/act/real_trial.py`(`--check` 제외), `tools/act/record_pick.py`(`--check`·`--mock` 제외), `tools/act/plug_push.py`·`plug_trial.py`(`--check`·`--mock`·`--report` 제외), `tools/act/fetch_server.py --real`, real launch, `arm:=real`, `arm:=fetch_real`, `ros2 action send_goal`(LookAt, Deliver), `ReleaseStop` 호출, VLA 연결 실행
   - `--dry-run`, `--mock`, `pytest`는 직접 실행해도 된다 (장비를 안 움직임).
2. **읽기 전용 확인은 직접 해도 된다.** ping, `ros2 node/topic/service list`, `rs-enumerate-devices`,
   현재 위치·힘·상태 읽기(get_current_posx, get_tool_force, check_motion), Modbus 레지스터 **읽기**, 카메라 프레임 저장.
   읽기 전용 스크립트는 `tools/probe/`에 만들고, 파일 맨 위에 "이 스크립트는 로봇을 움직이지 않는다"를 쓴다.
3. **티치펜던트 안전 설정(충돌 감지, 협동 속도 250mm/s, 안전 구역, 툴 무게)은 코드로 바꾸지 않는다.** 바꿔야 하면 사람에게 펜던트에서 하라고 한다.
4. **안전 게이트를 끄거나 완화하지 않는다.** `pipeline.gates_enabled: false`, 기준값 완화, 금지 구역 축소는 하지 않는다.
   데모가 막히면 원인을 찾아 보고하고, 기준값 변경이 필요하면 근거(측정값)와 함께 사람에게 제안만 한다.
5. 처음 움직일 때는 항상 **느린 속도**(checks.jog_vel, calibration.verify_vel)와 **사람이 비상정지 옆**에서.
6. 장비가 예상과 다르게 움직이면(방향 반대, 너무 빠름, 엉뚱한 위치) 즉시 멈추라고 말하고, 그 원인이 풀릴 때까지 다음 움직임을 제안하지 않는다.

## 코드 규칙
- 로봇 쪽 `ROS_DOMAIN_ID`는 **60**이다 (2026-12-23 결정, 전에는 61). 로봇 PC와 로봇 토픽을 받는 PC는 60을 쓴다. mock은 77 그대로.
- 숫자는 각 기능 폴더의 config/에만 (새 구조는 `ros2_ws/src/bedside_bringup/config/common.yaml`·`mock.yaml`, `bedside_robot/config/real.yaml`, `bedside_voice/config/voice.yaml`, `bedside_perception/config/perception.yaml`, `tools/config/eval.yaml`) (이전 코드는 ros2_ws/src/bedside_robot/handover/config/config.yaml). 장비에서 확인한 값은 config에 쓰고, 바꾼 이유를 주석과 docs/RESULTS.md에 남긴다.
- 코드에서 `★확인` 표시를 해결하면 표시를 지우고 "확인함: 날짜, 측정값"으로 바꾼다.
- 무엇을 고치든 끝나면 `ros2_ws/src/bedside_robot/handover/`에서 테스트(약 2분)와 모의 데모가 그대로 통과해야 한다.
  ```
  cd ros2_ws/src/bedside_robot/handover
  env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m pytest -q tests
  env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m leash_arm.run --mock --scenario all
  ```
- 가상환경은 `venvs/<이름>`에 만들고 패키지는 `venvs/<이름>.requirements.txt`에 버전과 함께 적는다.
- 이전 코드의 버그를 고치면 ros2_ws/src/bedside_robot/handover/tests/test_regressions.py에 회귀 테스트를 남긴다.
- colcon은 `ros2_ws`에서만 돌린다.
  ```
  cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build
  ```
- 인터페이스를 바꾸면 docs/INTERFACES.md와 설계서도 같이 고친다.
- 한 번에 한 단계만. 단계가 끝나면 결과 표를 쓰고 멈춰서 사람 확인을 기다린다.

## 동시 작업 규칙
한 PC에서 여러 AI 세션이나 사람이 같이 작업할 수 있다.
- 시작할 때 `git status`와 실행 중인 `pytest`·`colcon`을 확인한다. 내가 만들지 않은 커밋 안 된 변경이나 실행 중인 작업이 있으면 고치기 전에 사용자에게 알린다.
- 동시에 작업해야 하면 세션마다 `git worktree`를 따로 쓴다. 한 작업 폴더를 같이 고치지 않는다.
- 작업 중에 내가 만들지 않은 변경이 생기면 코드 수정을 멈추고 알린다. 남의 변경은 되돌리거나 같이 커밋하지 않는다.
- ROS 시험은 로봇 도메인(60, 예전 61)과 mock 도메인(77)을 피해 프로세스마다 다른 `ROS_DOMAIN_ID`를 쓴다 (각 패키지의 `test/conftest.py`).
- 동시에 돌린 시험에서 난 실패는 원인 판단 근거로 쓰지 않는다. 혼자 다시 돌려 확인한다.

## Docker 규칙
- Docker 파일(compose, Dockerfile, .dockerignore)은 모두 `docker/`에 둔다. 다른 폴더에 만들지 않는다.
- 서버는 `docker/compose.yaml` 하나에 서비스로 추가한다. 같은 서버를 다른 compose로 또 정의하지 않는다.
- 이미지 버전을 고정한다 (`latest` 금지). 비밀번호는 `.env`에서만 읽는다.
- `docker compose down -v`와 볼륨 삭제는 데이터가 지워지므로 사람이 요청할 때만 한다.
- `up`·`down`은 `docker/`에서 한다. 다른 프로젝트의 컨테이너는 건드리지 않는다.

## 모델 버전 규칙
- **모델을 만들면 반드시 MLflow에 올린다. 올리기 전에는 그 학습 작업을 끝난 것으로 보지 않는다.** 학습은 `tools/train_register.py`로 실행하면 끝난 뒤 자동으로 올라간다. 다른 방법으로 만든 모델(외부에서 받은 것 포함)은 `tools/model_register.py add`로 올린다. 올리지 못하면 작업 로그에 "올리지 못함"과 이유를 적는다.
- 올릴 때 **이전과 무엇이 달라졌는지(`--change`)와 학습 데이터(`--data`)를 적지 않으면 올리지 않는다.** AI가 올릴 때 내용을 모르면 지어내지 말고 사용자에게 묻는다.
- 같은 버전을 덮어쓰지 않는다. 모델이 바뀌면 새 버전을 만든다.
- 로봇은 실물 평가 뒤 `approve`한 버전만 쓴다. "최신" 버전을 자동으로 받지 않는다. `approve`는 사람이 평가 결과를 확인한 뒤 요청했을 때만 한다.
- 변경 기록은 `docs/MODELS.md`에 남는다. 커밋한다.

## 남은 안전 과제 (설계에 반영됨, 구현·실물 확인 전)
실물 로봇을 움직이기 전에 사용자에게 먼저 알린다.
- 사람 감시(`bedside_gaze/human_node.py`, 머리·몸·손)는 만들었지만 진짜 고정 카메라로 확인하지 않았다. 이불이나 팔에 가린 손은 못 본다.
- 음소거 판정(`voice.yaml`의 `mic.floor`)을 진짜 마이크로 확인하지 않았다.
- `common.yaml`의 `workspace`, `forbidden_boxes`, `motion.vel`, 머리·몸 크기가 비어 있다. `python -m bedside_bringup.ready`로 본다.
- 시선 화면에서 바로 온 요청은 `fetch_server.py --real --human`으로 켰을 때만 사람 감시를 받는다.
- 배달 중 감시 신호가 늦던 문제(간격 최대 0.9~1.6초)는 받는 스레드를 나눠 고쳤다. **팀 PC에서 `test_watch_gaps.py`를 다시 돌려 확인해야 한다.** `EventsExecutor`로 바꾸면 안 된다 (배달 중 정지를 못 받음). work_logs/2026-12-24_1020 참고.

## 작업 로그 규칙

이 저장소는 여러 팀원이 각자 AI와 함께 작업한다. 다른 팀원과 그 AI가 같은 실패를 반복하지 않도록, 아래 규칙대로 로그를 남긴다. 사용자가 따로 말하지 않아도 항상 지킨다.

### 작업을 시작할 때

1. `git config user.name`으로 작업자를 확인한다. 비어 있으면 사용자에게 이름을 묻는다.
2. `work_logs/`에서 최근 로그 5개를 읽고, 이번 작업과 관련된 파일명, 기능명, 오류 메시지로 `work_logs/` 전체를 검색한다.
3. 이미 실패한 방법이 있으면 사용자에게 먼저 알린다. 조건이 달라졌을 때만 다시 시도하고, 무엇이 달라졌는지 로그에 적는다.
4. 이번 작업의 로그 파일을 새로 만든다.

### 로그 파일

- 위치: `work_logs/YYYY-MM-DD_HHMM_이름_작업.md` (예: `work_logs/2026-12-23_1430_홍길동_컵집기.md`)
- 작업 하나에 파일 하나를 쓴다. 다른 사람의 로그는 고치지 않는다. 그래야 머지 충돌이 나지 않는다.

### 언제 적는가

아래 일이 생기면 바로 적는다. 작업이 끝난 뒤 몰아서 적지 않는다.

- **실행:** 프로그램, 테스트, 빌드, 시뮬레이션, 실제 로봇을 실행했을 때. `ls` 같은 단순 조회는 적지 않는다.
- **실패:** 오류가 났거나, 오류는 없어도 결과가 기대와 다를 때. 금방 고친 것도 적는다.
- **변경:** 코드, 설정값, 패키지 버전을 바꿨을 때.
- **결정:** 여러 방법 중 하나를 골랐을 때. 고르지 않은 방법과 이유도 적는다.

사용자가 직접 실행하고 결과를 알려 준 것도 똑같이 적는다. 실제 로봇을 실행했는데 결과를 모르면 사용자에게 물어본다.

### 로그 양식

```markdown
# 작업 이름
- 작업자:
- 브랜치 / 시작 커밋:
- 환경: (실제 로봇 / 시뮬레이션 / 로봇 없음, 관련 장비와 버전)
- 목표:

## 기록

### 14:32 [실패] 한 줄 요약
- 실행: `실제로 입력한 명령어`
- 기대:
- 결과: (성공 횟수 / 시도 횟수, 측정값)
- 오류: (핵심 오류 메시지 원문)
- 원인: (확인됨 / 추정)
- 조치:
- 관련 파일:

## 마무리
- 된 것:
- 안 된 것:
- 다시 시도하지 말 것과 이유:
- 다음 사람이 할 일:
```

기록 제목에는 `[성공]`, `[실패]`, `[변경]`, `[결정]` 중 하나를 붙인다. 해당 없는 항목은 지운다.

### 지킬 것

- 실패를 숨기거나 성공처럼 쓰지 않는다. 실행하지 않은 것은 "실행 안 함"이라고 쓴다.
- 확인하지 않은 원인은 "추정"이라고 쓴다.
- 실패한 기록은 해결한 뒤에도 지우지 않는다. 해결 방법을 새 기록으로 덧붙인다.
- 오류 메시지는 바꿔 쓰지 말고 원문에서 핵심 부분만 붙인다.
- API 키, 비밀번호, 토큰, 실제 환자의 개인정보는 적지 않는다. 오류 메시지에 들어 있으면 가린다.
- 영상, rosbag 같은 큰 파일은 커밋하지 않고 저장 위치만 적는다.

### 작업을 끝낼 때

1. 로그의 "마무리"를 채운다. 작업이 실패했거나 중간에 멈춰도 채운다.
2. 코드를 커밋할 때 로그도 같이 커밋한다. 코드 변경 없이 실패만 했어도 로그는 커밋하자고 사용자에게 제안한다.
3. 푸시는 사용자가 요청했을 때만 한다.
4. 사용자에게 로그 파일 경로와 안 된 것을 짧게 알린다.
