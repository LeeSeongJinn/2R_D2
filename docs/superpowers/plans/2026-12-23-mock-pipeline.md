# 가짜 robot·manager 연결 (장비 없이) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 장비 없이 "물 줘" → 확인 → 전달, 금식 거부, "멈춰", "아파"가 ROS 2 노드 사이에서 끝까지 동작한다.

**Architecture:** 판단은 `bedside_core`(ROS 없음)의 순수 함수와 FSM에 두고, `bedside_manager`·`bedside_robot` 노드는 메시지를 옮기기만 한다. 로봇, 카메라, 시선, 음성 입력은 가짜다.

**Tech Stack:** ROS 2 Jazzy(rclpy), Python 3.12, PyYAML, pytest 8

**Spec:** `docs/superpowers/specs/2026-12-23-bedside-architecture-design.md`

## Global Constraints

- 로봇 명령은 `bedside_robot`만 낸다. 이번 `bedside_robot`에는 `MockArm`만 있고 두산 드라이버를 import하지 않는다. `arm` 파라미터가 `mock`이 아니면 시작 시 오류로 끝낸다.
- "멈춰"·"아파"는 voice → robot 직통. manager 없이도 정지한다.
- 이동 중에도 정지를 받는다 (MultiThreadedExecutor, 콜백 그룹 분리).
- 카드가 없거나 12시간보다 오래되면 전달을 거부한다. robot은 출발 직전에 카드를 다시 읽는다.
- 좌표는 `base_link`. 다른 `frame_id`는 거부한다. 필요한 설정값이 `null`이면 움직이지 않는다.
- 해제는 대기로 돌아갈 뿐 이전 동작을 이어서 하지 않는다. 원인이 남아 있으면 해제를 거부한다.
- 시간 값은 `config/common.yaml`: `heartbeat_lost_s 1.0`, `monitor_stale_s 0.5`, `confirm_answer_s 10`.
- `ReleaseStop`·`Deliver`·`LookAt`은 mock용 pytest 안에서만 호출한다. 터미널에서 `ros2 action send_goal`을 쓰지 않는다.
- mock은 `ROS_DOMAIN_ID=77`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`로 띄운다. `legacy/tools/robot_env.sh`를 쓰지 않는다.
- 토픽: `utterance`, `emergency`, `heartbeat`, `patient_prompt`, `human_state`, `detected_objects`, `robot_status`, `nurse_call`. 액션: `deliver`, `look_at`. 서비스: `release_stop`.
- 이번 범위 밖: 실제 LLM, PostgreSQL, "저거"·시선, 다시 줘, 안내 답변, VLA, backend, 화면, 손 접근 거리 검사.
- 로봇이 소리 내어 읽는 문구에는 정지어·긴급어("멈춰", "아파" 등)를 넣지 않는다. 스피커 소리를 마이크가 듣고 스스로 정지·호출한다.
- 커밋은 사용자가 요청할 때만 한다.

## Review Focus

1. 확인 질문이 없거나 시간이 지난 뒤의 "응" → 아무것도 전달하지 않는다. (Task 2)
2. 전달 중의 "물 줘" → 두 번째 전달을 시작하지 않고 "하는 중"이라고 말한다. (Task 2)
3. 카드 파일이 깨졌거나 `npo: "false"`처럼 형식이 틀림 → 거부한다. (Task 1)
4. 같은 `event_id`의 긴급이 두 번 옴, "멈춰" 뒤 "아파" → 호출은 긴급 사건당 한 번. (Task 2)
5. 같은 이름의 물체가 둘 → 신뢰도 높은 것부터 확인하고, "아니"면 다음 것을 묻는다. (Task 2)

## File Structure

| 파일 | 책임 |
|---|---|
| `ros2_ws/src/bedside_core/bedside_core/config.py` | yaml 읽기와 덮어쓰기 |
| `.../safety/patient.py` | 환자 상태 판단 |
| `.../safety/stop.py` | 정지 유지, 감시 끊김, 출발 전 검사 |
| `.../store/file_store.py` | 카드·물건·섭취 (파일. 나중에 PostgreSQL로 교체) |
| `.../llm/fake.py` | 말 → 의도 (단어 일치) |
| `.../dialog/fsm.py` | 대화 흐름 |
| `ros2_ws/src/bedside_robot/bedside_robot/{mock_arm,robot_node}.py` | 가짜 팔, robot 노드 |
| `ros2_ws/src/bedside_manager/bedside_manager/manager_node.py` | FSM ↔ ROS |
| `ros2_ws/src/bedside_bringup/bedside_bringup/{fake_inputs.py}`, `launch/mock.launch.py` | 가짜 voice·gaze·perception, 실행 |
| `config/mock.yaml`, `config/mock/{card,items}.yaml` | mock 전용 값 |

테스트 명령 (이하 `pytest-core`, `pytest-ros`):

```bash
env -u PYTHONPATH PYTHONPATH=ros2_ws/src/bedside_core venvs/bedside/bin/python -m pytest -q ros2_ws/src/bedside_core/test
(cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build) && source ros2_ws/install/setup.bash && \
ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST venvs/bedside/bin/python -m pytest -q ros2_ws/src/<패키지>/test
```

---

### Task 1: 환자 상태 판단, 정지 규칙, 파일 저장소

**Files:** Create `config.py`, `safety/{__init__,patient,stop}.py`, `store/{__init__,file_store}.py`, `config/mock.yaml`, `config/mock/{card,items}.yaml`; Test `bedside_core/test/{test_patient,test_stop,test_file_store}.py`

**Produces:**
- `load_config(*paths) -> dict` (뒤 파일이 덮어씀, dict는 합침)
- `Card(patient, npo, swallow, fluid_limit_ml, allergies, updated_at)`, `Item(label, names, intake, ml, ingredients)`, `Verdict(allowed: bool, reason: str)`
- `check_delivery(card: Card | None, item: Item, used_ml: float, now: datetime, max_age_h: float = 12) -> Verdict`
- `StopLatch()`: `.trip(cause: int, reason: str)`, `.release(faults: list[str]) -> tuple[bool, str]`, `.stopped`, `.cause`
- `Watch(heartbeat_lost_s, monitor_stale_s)`: `.beat(source, now)`, `.human(valid, now)`, `.faults(now) -> list[str]` (필수 생존 신호 `voice`, `gaze`)
- `precheck(object_id, label, destination, objects: dict[str, tuple[str, tuple]], frame: str, cfg: dict) -> tuple[bool, str]`
- `FileStore(card_path, items_path, intake_path)`: `.card() -> Card | None`(매번 다시 읽음), `.items() -> dict[str, Item]`, `.used_ml(now)`, `.record_intake(label, ml, now)`

`StopLatch.cause` 값은 `RobotStatus.CAUSE_*`와 같다 (1 음성 정지, 2 긴급, 3 검사 위반, 4 끊김).

- [ ] **Step 1: 실패하는 테스트**

```python
def test_npo_refused():      assert not check_delivery(card(npo=True), WATER, 0, NOW).allowed
def test_old_card_refused(): assert not check_delivery(card(updated_at=NOW - timedelta(hours=13)), WATER, 0, NOW).allowed
def test_no_card_refused():  assert not check_delivery(None, WATER, 0, NOW).allowed
def test_string_npo_refused():   assert not check_delivery(card(npo="false"), WATER, 0, NOW).allowed
def test_over_fluid_limit():     assert not check_delivery(card(fluid_limit_ml=150), WATER, 100, NOW).allowed   # WATER.ml == 100
def test_tissue_ok_when_npo():   assert check_delivery(card(npo=True), TISSUE, 0, NOW).allowed
def test_allergy_refused():      assert not check_delivery(card(allergies=("우유",)), MILK, 0, NOW).allowed
def test_broken_card_file_is_none(tmp_path): assert store(tmp_path, card_text="npo: [").card() is None

def test_watch_faults_before_any_signal(): assert Watch(1.0, 0.5).faults(0.0)
def test_release_refused_while_fault():
    latch = StopLatch(); latch.trip(4, "신호 끊김")
    assert latch.release(["voice 생존 신호 끊김"])[0] is False and latch.stopped
def test_precheck_rejects_mismatch_frame_and_null():
    assert not precheck("1", "tissue", "delivery", OBJECTS, "base_link", CFG)[0]   # id 1은 water
    assert not precheck("1", "water", "delivery", OBJECTS, "camera", CFG)[0]
    assert not precheck("1", "water", "delivery", OBJECTS, "base_link", {**CFG, "places": {"delivery": None}})[0]
```

- [ ] **Step 2: `pytest-core` 실행.** Expected: `ModuleNotFoundError` / ImportError로 실패
- [ ] **Step 3: 구현.** 거부 이유 문장은 `legacy/leash_arm/patient.py`의 `_check_intake` 문구를 쓴다.
- [ ] **Step 4: `pytest-core`.** Expected: 전부 PASS

### Task 2: 가짜 LLM과 대화 FSM

**Files:** Create `llm/{__init__,fake}.py`, `dialog/fsm.py`; Test `test/test_fsm.py`

**Consumes:** Task 1의 `FileStore`, `check_delivery`; 기존 `classify`, `compact`

**Produces:**
- `Intent(kind: str, label: str = "")`, kind는 `deliver | call_nurse | cancel | unknown`; `FakeLLM.interpret(text: str, items: dict[str, Item]) -> Intent`
- `Obj(id, label, confidence)`
- 행동: `Say(text, object_id="")`, `Look(place)`, `Deliver(request_id, object_id, label, destination)`, `CallNurse(call_id, urgent, reason, said)`, `Cancel()`
- `Dialog(llm, store, confirm_answer_s, clock)` 메서드는 모두 `list[행동]`을 돌려준다: `on_utterance(request_id, text)`, `on_objects(objs: list[Obj])`(저장만), `on_look_done(ok)`, `on_deliver_done(ok, reason)`, `on_emergency(kind: str, event_id, said)`, `on_released()`, `tick()`
- `Dialog.state`: `IDLE | LOOKING | CONFIRMING | DELIVERING | STOPPED`

흐름: deliver → 물체 있으면 확인, 없으면 `Look("table")` → 다시 없으면 되묻고 IDLE. 확인 대답은 규칙: "아니"·"취소"를 먼저 보고, **답 전체가 승낙 목록과 일치할 때만** 승낙("싫어", "됐어"는 승낙이 아니다). "응" → `check_delivery` → 거부면 `Say` + `CallNurse(urgent=False)`. 전달 성공이면 `record_intake`, 기록에 실패하면 이후 마실 것 거부.

- [ ] **Step 1: 실패하는 테스트**

```python
def test_water_flow():
    d = dialog(objs=[WATER1])
    assert of(d.on_utterance("r1", "물 줘"), Say)[0].object_id == "1" and d.state == "CONFIRMING"
    assert of(d.on_utterance("r2", "응"), Deliver)[0].label == "water"
def test_npo_calls_nurse():
    d = dialog(card=dict(npo=True), objs=[WATER1]); d.on_utterance("r1", "물 줘")
    out = d.on_utterance("r2", "응")
    assert not of(out, Deliver) and of(out, CallNurse) and d.state == "IDLE"
def test_not_found_looks_then_asks():
    d = dialog(objs=[])
    assert of(d.on_utterance("r1", "물 줘"), Look)[0].place == "table"
    assert of(d.on_look_done(True), Say) and d.state == "IDLE"
def test_yes_without_question():   assert not of(dialog(objs=[WATER1]).on_utterance("r1", "응"), Deliver)
def test_yes_after_timeout():      # 시계를 11초 넘긴 뒤 tick(), "응" → Deliver 없음
def test_second_request_while_delivering():  # DELIVERING에서 "물 줘" → Deliver 없음, Say 있음
def test_next_candidate_on_no():   # WATER1(0.9), WATER2(0.6): 첫 질문 id "1", "아니" → 질문 id "2"
def test_emergency_calls_once():
    d = dialog(objs=[WATER1])
    d.on_emergency("STOP", "e1", "멈춰")
    assert d.state == "STOPPED"
    assert len(of(d.on_emergency("EMERGENCY", "e2", "아파"), CallNurse)) == 1
    assert not of(d.on_emergency("EMERGENCY", "e2", "아파"), CallNurse)
def test_spoken_texts_have_no_trigger_words():  # 모든 흐름에서 나온 Say.text → classify(text) is None
def test_release_goes_idle_without_resume():  # 전달 중 STOP → on_released() → Deliver 없음, state IDLE
```

- [ ] **Step 2: `pytest-core`.** Expected: 새 테스트만 실패
- [ ] **Step 3: 구현**
- [ ] **Step 4: `pytest-core`.** Expected: 전부 PASS

### Task 3: 가짜 팔과 robot 노드

**Files:** Create `bedside_robot/{package.xml,setup.py,setup.cfg,resource/bedside_robot}`, `bedside_robot/bedside_robot/{__init__,mock_arm,robot_node}.py`; Test `bedside_robot/test/test_robot_node.py`

**Consumes:** `StopLatch`, `Watch`, `precheck`, `check_delivery`, `FileStore`, `load_config`

**Produces:**
- `MockArm(phase_s: float).run_phase(name: str, stop: threading.Event) -> bool` (중간에 stop이면 False)
- `RobotNode(cfg: dict, store, arm)`; 실행 파일 `ros2 run bedside_robot robot` (파라미터 `arm`, `config`)
- 단계 이름: `접근`, `잡기`, `이동`, `놓기`. `잡기`가 끝난 뒤 멈추면 `holding_object_id`가 남고, 남아 있는 동안 새 `deliver`를 거부한다.
- 목표 거부: 정지 중, 감시 끊김, 다른 동작 중, `precheck` 실패, 카드 판단 거부

- [ ] **Step 1: 실패하는 테스트** (노드를 같은 프로세스의 executor에 올리고, 가짜 신호는 테스트가 발행)

```python
def test_rejects_before_signals(rig):        assert not rig.deliver().accepted
def test_delivers(rig_ok):                   assert rig_ok.deliver().result().success
def test_stop_during_motion(rig_ok):         # "이동" 피드백 뒤 STOP → success False, state STOPPED, 1초 안
def test_no_new_goal_while_stopped(rig_ok):  # STOP 뒤 deliver 거부
def test_release_does_not_resume(rig_ok):    # 해제 성공 → state IDLE, 2 * phase_s 동안 MOVING 없음
def test_heartbeat_loss_stops_and_blocks_release(rig_ok):  # voice 신호 중단 → STOPPED, release success False
def test_human_invalid_stops(rig_ok):        # human_state valid=False → STOPPED
def test_card_turns_npo_before_start(rig_ok):  # 카드 파일을 npo: true로 바꾼 뒤 deliver → 거부
```

- [ ] **Step 2: `pytest-ros` (bedside_robot).** Expected: 실패
- [ ] **Step 3: 구현**
- [ ] **Step 4: `pytest-ros` (bedside_robot).** Expected: 전부 PASS

### Task 4: manager 노드

**Files:** Create `bedside_manager/{package.xml,setup.py,setup.cfg,resource/bedside_manager}`, `bedside_manager/bedside_manager/{__init__,manager_node}.py`; Test `bedside_manager/test/test_manager_node.py`

**Consumes:** `Dialog`와 행동 타입(Task 2), `FileStore`

**Produces:** `ManagerNode(cfg, store, llm)`; `ros2 run bedside_manager manager`. 매핑: `Say`→`patient_prompt`, `CallNurse`→`nurse_call`, `Look`→`look_at`, `Deliver`→`deliver`, `Cancel`→목표 취소. `robot_status.needs_release`가 true→false이면 `on_released()`.

- [ ] **Step 1: 실패하는 테스트** (`deliver`·`look_at`은 테스트의 가짜 서버)

```python
def test_utterance_to_goal(rig):    # "물 줘" → patient_prompt.object_id == "1", "응" → deliver goal label == "water"
def test_emergency_nurse_call(rig): # EMERGENCY event_id "e1" → nurse_call.call_id == "e1", urgent True
def test_other_frame_ignored(rig):  # frame_id "camera"인 detected_objects → 물체 없음으로 처리 → look_at goal
```

- [ ] **Step 2~4:** `pytest-ros` (bedside_manager) 실패 확인 → 구현 → 전부 PASS

### Task 5: 가짜 입력, launch, 끝까지 시험

**Files:** Create `bedside_bringup/{package.xml,setup.py,setup.cfg,resource/bedside_bringup}`, `bedside_bringup/bedside_bringup/{__init__,fake_inputs}.py`, `launch/mock.launch.py`, `test/test_mock_e2e.py`; Modify `docs/SETUP.md`, `docs/INTERFACES.md`, `README.md`

**Consumes:** Task 3, 4의 실행 파일

**Produces:**
- `ros2 run bedside_bringup fake_inputs`: 터미널 글자를 `classify`해서 `emergency` 또는 `utterance`로 보냄. 생존 신호(`voice`, `gaze`), `human_state`(머리 1개), `detected_objects`(`config/mock.yaml`의 물체)를 계속 발행. 파라미터 `voice_alive`, `human_valid`
- `ros2 launch bedside_bringup mock.launch.py`: robot(`arm:=mock`), manager. 도메인 77, LOCALHOST를 launch가 설정. `fake_inputs`는 글자를 입력해야 해서 따로 실행

- [ ] **Step 1: 실패하는 테스트:** launch의 세 노드를 subprocess로 띄우고 `utterance` 발행

```python
def test_water_delivered(stack):   # "물 줘" → 확인 질문 → "응" → robot_status MOVING 뒤 IDLE
def test_npo(stack):               # 카드 npo → nurse_call 1건, MOVING 없음
def test_stop_without_manager(stack):  # manager 프로세스 종료 후에도 STOP → STOPPED
```

- [ ] **Step 2~4:** `pytest-ros` (bedside_bringup) 실패 확인 → 구현 → 전부 PASS
- [ ] **Step 5:** 문서에 실행 방법을 적고, 이전 테스트 `cd legacy && env -u PYTHONPATH ../venvs/bedside/bin/python -m pytest -q tests`가 그대로 통과하는지 확인
