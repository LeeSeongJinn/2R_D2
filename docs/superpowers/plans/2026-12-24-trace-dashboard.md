# 요청 추적 화면 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 요청 하나가 어느 노드에서 왜 막혔는지 팀원이 웹 화면에서 찾는다.

**Architecture:** manager와 robot이 `[요청번호] 내용` 로그를 남긴다. backend(FastAPI)는 토픽과 `/rosout`을 구독만 해서 원본 기록을 JSONL에 쓰고, 읽을 때 요청별로 묶어 정적 HTML에 보낸다.

**Tech Stack:** ROS 2 Jazzy(rclpy), Python 3.12, FastAPI, uvicorn, 빌드 도구 없는 HTML·JS·CSS

**Spec:** docs/superpowers/specs/2026-12-24-trace-dashboard-design.md

**겹치는 작업:** `2026-12-24-gaze-that-design.md`("저거 줘", 다른 세션)도 `fsm.py`와 `manager_node.py`를 고친다. 동시에 하지 않거나 `git worktree`를 따로 쓴다. 나중에 하는 쪽은 새로 생긴 요청 종료 경로에도 `_end`를 남긴다.

## Global Constraints
- backend는 publisher, 액션 클라이언트, 서비스 클라이언트를 만들지 않는다 (`rosout`, `parameter_events` 제외).
- 로봇을 움직이는 명령은 실행하지 않는다. 확인은 mock(도메인 77)과 `pytest`로만 한다.
- 로그 추가는 동작을 바꾸지 않는다. robot 정지 경로에 새 대기나 파일 쓰기를 넣지 않는다.
- 메시지 정의(`bedside_interfaces`)는 바꾸지 않는다. 새 패키지에서 `handover/`를 import하지 않는다.
- 기본 접속 `127.0.0.1:8000`. 외부 CDN 금지. 숫자는 `backend/config/backend.yaml`에만.
- 기록 파일은 `logs/trace/YYYY-MM-DD_HHMMSS.jsonl` (git 제외). 음성은 저장하지 않는다.
- 패키지는 `venvs/bedside.requirements.txt`에 버전과 함께 적는다.
- 시작할 때 `git status`를 보고, 내가 만들지 않은 변경은 건드리거나 같이 커밋하지 않는다. 커밋 단계는 사용자가 커밋을 허락한 경우에만 한다.
- `work_logs/`에 작업 로그를 남긴다 (CLAUDE.md 양식).
- 한 번에 한 Task만. Task가 끝나면 결과 표를 쓰고 멈춰 사람 확인을 기다린다 (CLAUDE.md).

## Review Focus
1. 환자 말에 `<img src=x onerror=...>` 같은 글자 → 화면에 글자 그대로 보인다 (Task 6).
2. 기록 파일 마지막 줄이 잘림(강제 종료) → 나머지 줄은 보인다 (Task 4).
3. `Utterance`가 manager 로그보다 먼저 도착, 요청 두 개가 섞여 들어옴 → 각자 요청에 묶인다 (Task 4).
4. backend를 요청 도중에 켬 → 앞부분이 없어도 뒤 기록이 사라지지 않는다 (Task 4).
5. 지난 기록 요청의 파일 이름에 `../` → 404 (Task 5).

## 실행 명령 (모든 Task 공통)
```
cd /home/rokey/project/2R_D2/ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build && source install/setup.bash && cd ..
```
아래 `PY` = `venvs/bedside/bin/python` (저장소 최상위에서).

---

### Task 1: Dialog가 요청의 끝을 알려 준다

**Files:**
- Modify: `ros2_ws/src/bedside_core/bedside_core/dialog/fsm.py`
- Test: `ros2_ws/src/bedside_core/test/test_dialog_ends.py` (Create)

**Interfaces:**
- Produces: `Dialog.pop_ends() -> list[tuple[str, str]]` — `(결과, 이유)`. 결과는 `"완료" | "실패" | "종료"`. 부르면 비워진다. `on_*`가 돌려주는 할 일 목록은 **바꾸지 않는다**.

끝을 남기는 곳 (요청 하나에 정확히 한 번):

| 상황 | 결과 | 이유 |
|---|---|---|
| `on_deliver_done` 성공 (상태 DELIVERING) | 완료 | `""` |
| `on_deliver_done` 실패 | 실패 | 받은 reason |
| 전달 중 "취소" 뒤의 `on_deliver_done` 실패 | 종료 | 취소 |
| `_refuse` (물건 정보 없음, 카드 거부 등) | 실패 | 거부 이유 |
| `_find(looked=True)`에서 못 찾음 | 실패 | 물건을 못 찾음 |
| `on_emergency`, 상태가 LOOKING·CONFIRMING·DELIVERING | 실패 | 정지 / 긴급 호출 |
| 찾는 중 취소, 확인 중 "취소", 대기 중 cancel 의도 | 종료 | 취소 |
| 확인 중 "아니"이고 남은 후보 없음 | 종료 | 거절 |
| `tick` 시간 초과 | 종료 | 대답 없음 |
| 못 알아들음 | 종료 | 못 알아들음 |
| 간호사·도움 말, 또는 `call_nurse` 의도 (상태 IDLE·STOPPED) | 종료 | 환자 요청 / 도움 요청 |
| 상태 STOPPED에서 받은 말 | 종료 | 정지 중 |

진행 중(LOOKING·CONFIRMING·DELIVERING)의 간호사 호출, "지금 하는 중이에요", "응, 아니로 대답해 주세요"는 끝이 아니다.

- [ ] **Step 1: 실패하는 시험을 쓴다** — 표의 각 줄마다 한 경우. 기존 `bedside_core/test`의 Dialog 만드는 방식을 따른다. 핵심 단언:
```python
assert d.pop_ends() == [("완료", "")]          # 물 줘 → 응 → on_deliver_done(True, "")
assert d.pop_ends() == []                      # 두 번째 호출은 빈 목록
assert d.pop_ends() == [("종료", "대답 없음")]  # 확인 뒤 시계를 넘기고 tick
assert d.pop_ends() == [("실패", "긴급 호출")]  # 전달 중 EMERGENCY, 뒤이은 on_deliver_done(False) 뒤에도 하나뿐
assert d.pop_ends() == [("종료", "취소")]       # 전달 중 "취소" → on_deliver_done(False, "취소")
```
- [ ] **Step 2:** `PY -m pytest -q ros2_ws/src/bedside_core/test/test_dialog_ends.py` → FAIL (`pop_ends` 없음)
- [ ] **Step 3:** `Dialog._end(outcome: str, reason: str) -> None`과 `pop_ends`를 만들고 표의 자리에서 부른다. 전달 중 취소는 플래그로 기억하고 새 `Deliver`를 만들 때 지운다.
- [ ] **Step 4:** `colcon build` 뒤 `PY -m pytest -q ros2_ws/src/bedside_core/test` → 새 시험과 기존 시험 모두 PASS
- [ ] **Step 5: Commit** `feat(core): 대화가 요청의 끝을 알려 줌`

---

### Task 2: manager 요청 번호와 로그

**Files:**
- Modify: `ros2_ws/src/bedside_manager/bedside_manager/manager_node.py`
- Modify: `docs/INTERFACES.md`
- Test: `ros2_ws/src/bedside_manager/test/test_manager_node.py`

**Interfaces:**
- Consumes: `Dialog.pop_ends()`
- Produces: node `manager`의 로그. 번호가 없으면 `-`.
```
[rid] 발화 <utterance_id>
[rid] 정지 <event_id>            또는  [rid] 긴급 <event_id>
[rid] 상태 <이전> → <다음>
[rid] 보냄: LookAt <place>        /  Deliver <label>
[rid] 수락: <LookAt|Deliver>      /  거부: <LookAt|Deliver>
[rid] 결과: <LookAt|Deliver> 성공  /  실패 <reason>     (액션 서버가 없을 때도: 실패 robot이 없어요)
[rid] 끝: <완료|실패|종료> <이유>
```
환자에게 한 말과 간호사 호출은 로그로 남기지 않는다 (`patient_prompt`, `nurse_call` 토픽에서 이미 기록).

수락·거부·결과의 번호는 보낼 때의 값을 잡아 둔다. 거부와 실패 결과는 `warn`.

번호 규칙: 상태가 LOOKING·CONFIRMING·DELIVERING이면 `self.request_id`를 유지하고 `dialog.on_utterance`에도 그 값을 넘긴다. 아니면 새 발화의 번호를 쓴다. 끝이 나오면 그 할 일(Say, NurseCall)을 보낸 **뒤에** `self.request_id = ""`. GPT 경로는 답이 올 때 번호를 정하고, 버린 해석은 `[uid] 발화 uid`와 `[uid] 끝: 종료 새 말에 밀림`을 남긴다. 긴급 로그는 `_run`보다 먼저 남긴다.

LLM 경고: `openai_llm`에 넘기는 함수를 노드 로거의 `warn`으로 바꾼다 (`rclpy.logging.get_logger("llm")`은 `/rosout`에 안 실린다).

- [ ] **Step 1: 실패하는 시험을 쓴다.** `Rig`에 `rcl_interfaces.msg.Log`의 `/rosout` 구독을 더해 `self.logs`(name이 `manager`인 msg)에 모은다.
```python
def test_one_request_id_across_answer(rig):
    rig.say("물 줘")
    assert rig.wait(lambda: any(p.object_id == "1" for p in rig.prompts))
    rig.say("응")
    assert rig.wait(lambda: rig.goals) and rig.goals[0].request_id == "r-물 줘"
    assert rig.wait(lambda: "[r-물 줘] 끝: 완료 " in [s.rstrip() + " " for s in rig.logs])
    assert "[r-물 줘] 발화 r-응" in rig.logs

def test_idle_emergency_has_no_old_request_id(rig):
    # 위 흐름을 끝낸 뒤 긴급 호출
    ...
    assert rig.calls[-1].request_id == ""
```
  `test_no_robot_is_logged`: 액션 서버 없이 `Rig`를 만들고 물건을 안 보내며 "물 줘" → `"[r-물 줘] 결과: LookAt 실패 robot이 없어요"`가 보임.
- [ ] **Step 2:** `PY -m pytest -q ros2_ws/src/bedside_manager/test` → 새 시험 FAIL
- [ ] **Step 3:** 위 규칙대로 구현한다. `docs/INTERFACES.md`에 "`request_id`는 요청 하나의 번호다. `Utterance`만 발화 번호이고 manager 로그 `[요청] 발화 <번호>`로 잇는다"를 적는다.
- [ ] **Step 4:** `colcon build` 뒤 같은 명령 → 모두 PASS
- [ ] **Step 5: Commit** `feat(manager): 요청 번호를 이어 쓰고 흐름을 로그로 남김`

---

### Task 3: robot 로그

**Files:**
- Modify: `ros2_ws/src/bedside_robot/bedside_robot/robot_node.py`
- Test: `ros2_ws/src/bedside_robot/test/test_robot_node.py`

**Interfaces:**
- Produces: node `robot`의 로그
```
[rid] 목표 수락: <Deliver|LookAt> <label|place>
[rid] 목표 거부: <이유>            (warn)
[rid] 단계: <phase>
[rid] 동작 성공                   /  동작 실패: <이유> (warn)
```
`_deliver`의 출발 직전 재확인에서 거부한 경우도 이유가 실린 `동작 실패`를 남긴다. 정지 처리(`_trip`, `_on_emergency`, `_check`)에는 로그를 더하지 않는다.

- [ ] **Step 1: 실패하는 시험** — `/rosout`에서 name `robot`을 모은다. 자리 `nowhere`로 `LookAt`을 request_id `r9`로 보낸 뒤 `"[r9] 목표 거부: 모르는 자리"`가 보이는지, `table`로 보낸 뒤 `"[r9] 목표 수락: LookAt table"`, `"[r9] 단계: 바라보기"`, `"[r9] 동작 성공"`이 보이는지 확인한다.
- [ ] **Step 2:** `PY -m pytest -q ros2_ws/src/bedside_robot/test` → FAIL
- [ ] **Step 3:** 로그는 모두 `self.lock` 밖에서 남긴다 (`_trip`이 같은 lock을 기다린다). `_take`는 판정만 하고 그 안의 기존 `목표 거부` warn은 뺀다. 수락·거부는 `_accept_deliver`·`_accept_look`이 lock을 놓은 뒤, 성공·실패는 `_finish`가 lock을 놓은 뒤, 단계는 `_step`의 lock 밖에서 남긴다.
- [ ] **Step 4:** `colcon build` 뒤 같은 명령 → 모두 PASS (정지 시험 포함)
- [ ] **Step 5: Commit** `feat(robot): 목표 수락·거부와 단계를 요청 번호와 함께 로그로 남김`

---

### Task 4: 기록 묶기와 파일 (`trace.py`)

**Files:**
- Create: `backend/__init__.py`, `backend/app/__init__.py`, `backend/app/trace.py`
- Test: `backend/tests/test_trace.py`

**Interfaces:**
- Produces:
```python
@dataclass(frozen=True)
class Record:
    t: float          # 받은 시각 (time.time)
    node: str         # voice | manager | robot
    kind: str         # utterance | emergency | prompt | nurse_call | robot | log
    level: str        # info | warn | error
    text: str         # 로그는 "[rid] " 를 뗀 내용
    req: str = ""     # utterance는 발화 번호, emergency는 event_id

def parse_log(t: float, node: str, level: str, msg: str) -> Record
def group(records: list[Record], grace_s: float, limit: int) -> list[dict]
# [{"id", "title", "status": "진행 중"|"완료"|"실패"|"종료", "reason", "records": [asdict]}]
# 새 요청이 앞. id ""(요청 없음)는 내용이 있으면 맨 뒤. limit은 요청 수.

class Writer:
    def __init__(self, directory: Path, started: datetime)
    def write(self, rec: Record) -> None      # 실패해도 예외 없음, self.error에 이유
    error: str
def read(path: Path) -> list[Record]          # 깨진 줄은 건너뜀
def files(directory: Path) -> list[str]       # 이름 규칙에 맞는 것만, 최신 먼저
FILE_NAME = r"\d{4}-\d{2}-\d{2}_\d{6}\.jsonl"
```

묶는 규칙
- 요청은 `manager`나 `robot`의 로그에 번호(`-` 아님)가 나오면 생긴다.
- 별칭: manager의 `발화 X`, `정지 X`, `긴급 X` 줄은 번호 X를 그 줄의 요청으로 옮긴다. 도착 순서와 상관없다.
- `kind == "robot"`(RobotStatus)은 그 요청이 열려 있거나 끝 줄이 `grace_s` 안일 때만 붙인다.
- 상태와 이유는 manager의 `끝:` 줄에서만 읽는다.
- 잇는 데만 쓰는 `발화`·`정지`·`긴급` 줄은, 이어진 기록을 찾았으면 화면용 records에서 뺀다 (파일에는 남는다).
- title은 첫 utterance의 글자, 없으면 번호 앞 8자.
- 어느 요청에도 못 붙는 기록은 id `""`에 둔다.

- [ ] **Step 1: 실패하는 시험**
```python
def test_utterance_before_manager_log_joins_request(): ...   # u1, "[r] 발화 u1" 순서 → id "r"의 records는 utterance 하나 (연결 줄은 빠짐)
def test_two_requests_interleaved(): ...                      # 각 요청의 records에 남의 것이 없음
def test_status_only_from_end_line():
    # "거부: LookAt" warn만 있으면 "진행 중", "끝: 실패 물건을 못 찾음" 뒤에는 ("실패", "물건을 못 찾음")
def test_idle_emergency_goes_to_none(): ...                   # "[-] 긴급 e1" → e1 기록은 id ""
def test_late_robot_status_not_attached(): ...                # 끝 뒤 grace_s 넘은 RobotStatus → id ""
def test_started_mid_request_keeps_records(): ...             # robot 로그만 있어도 요청이 보임
def test_read_skips_truncated_last_line(tmp_path): ...        # 정상 2줄 + '{"t": 1' → 2개
def test_write_failure_sets_error(tmp_path): ...              # directory 자리에 파일 → 예외 없이 error != ""
```
- [ ] **Step 2:** `PY -m pytest -q backend/tests` → FAIL (모듈 없음)
- [ ] **Step 3:** 구현한다. `trace.py`는 ROS와 FastAPI를 import하지 않는다.
- [ ] **Step 4:** 같은 명령 → PASS
- [ ] **Step 5: Commit** `feat(backend): 요청별 기록 묶기와 JSONL`

---

### Task 5: 구독, 서버

**Files:**
- Create: `backend/app/ros_bridge.py`, `backend/app/ws.py`, `backend/app/main.py`, `backend/config/backend.yaml`
- Modify: `venvs/bedside.requirements.txt`, `backend/README.md`
- Test: `backend/tests/test_bridge.py`, `backend/tests/test_server.py`, `backend/tests/conftest.py`

**Interfaces:**
- Consumes: Task 4 전부
- Produces:
```python
# ros_bridge.py — ROS를 아는 유일한 파일
class Bridge(Node):   # 이름 "trace", enable_rosout=False, start_parameter_services=False
    def __init__(self, on_record: Callable[[Record], None], stale_s: float = 2.0)
    def health(self) -> dict   # {"robot": "IDLE"|"MOVING"|"STOPPED"|"ERROR"|None,
                               #  "robot_age": float|None, "voice_age": float|None,
                               #  "human_age": float|None, "human_valid": bool, "stale_s": float}
# ws.py
class Hub:
    def __init__(self, writer: Writer, grace_s: float, limit: int, health: Callable[[], dict])
    def add(self, rec: Record) -> None        # 스레드 안전, 파일에도 씀
    def snapshot(self) -> dict                # {"requests": [...], "health": {...}, "warning": str}
# main.py
def create_app(hub: Hub, cfg: dict, root: Path) -> FastAPI
# GET /api/files -> [이름], GET /api/files/{name} -> {"requests": [...]}, WS /ws -> push_s마다 snapshot, / -> frontend/
def main() -> None   # 실행: PY -m backend.app.main (저장소 최상위)
```
`backend.yaml`:
```yaml
host: 127.0.0.1
port: 8000          # 5000은 시선 웹이 씀
trace_dir: logs/trace
push_s: 0.5
stale_s: 2.0        # 이보다 오래 안 오면 화면에 "끊김"
attach_grace_s: 1.0
max_requests: 200
```
구독: 설계 4장의 토픽. `/rosout`은 name이 `robot`·`manager`·`voice`인 것만, durability VOLATILE(다시 켤 때 옛 로그가 새 파일에 섞이지 않게). `robot_status`는 `(state, stop_cause, reason, request_id)`가 바뀔 때만 기록. `robot_age`가 `stale_s`를 넘으면 화면은 마지막 상태 대신 "끊김"을 보인다. `heartbeat`(source `voice`)와 `human_state`는 마지막 시각만. 시각은 받은 시각. `stale_s`는 health와 함께 화면에 넘긴다.

- [ ] **Step 1:** `venvs/bedside/bin/pip install fastapi uvicorn httpx` 후 `pip freeze`에서 세 패키지와 `starlette`, `websockets` 버전을 requirements에 `==`로 적는다. 기존 `ros2`·`numpy` 핀이 바뀌지 않았는지 `pip check`.
- [ ] **Step 2: 실패하는 시험.** `conftest.py`는 `bedside_manager/test/conftest.py`와 같은 도메인 격리.
```python
def test_bridge_is_read_only():
    node = Bridge(lambda r: None)
    assert {p.topic_name for p in node.publishers} <= {"/rosout", "/parameter_events"}
    assert list(node.clients) == []
    assert not any(isinstance(w, ActionClient) for w in node.waitables)
def test_bridge_records_utterance_and_manager_log(): ...   # probe가 발행 → on_record에 도착
def test_file_name_traversal_is_404(tmp_path):
    for name in ["..%2F.env", "%2E%2E%2F.env", "a.jsonl"]:
        assert client.get(f"/api/files/{name}").status_code == 404
def test_ws_sends_snapshot(tmp_path): ...                  # hub.add 뒤 receive_json()["requests"][0]["id"]
```
- [ ] **Step 3:** `PY -m pytest -q backend/tests` → 새 시험 FAIL
- [ ] **Step 4:** 구현한다. `main()`은 rclpy spin을 별도 스레드에서, uvicorn을 주 스레드에서 돌리고, 끝날 때 rclpy를 닫는다. 액션 클라이언트를 만들지 않는다.
- [ ] **Step 5:** 같은 명령 → PASS
- [ ] **Step 6: Commit** `feat(backend): 구독 전용 추적 서버`

---

### Task 6: 화면, 문서, 전체 확인

**Files:**
- Create: `frontend/index.html`, `frontend/app.js`, `frontend/style.css`
- Modify: `frontend/README.md`, `docs/SETUP.md`, 설계서 2026-12-23-bedside-architecture-design.md 9장(이 설계서 링크 한 줄)
- Test: `backend/tests/test_server.py`

**Interfaces:**
- Consumes: `/ws`, `/api/files`, `/api/files/{name}`

화면은 설계 7장의 배치. 왼쪽 요청 목록(● 진행 중, ✓ 완료, ✕ 실패, – 종료), 오른쪽 시간순 기록, 아래 상태 줄과 "지난 기록" 선택(선택하면 실시간 갱신 중지, "실시간"으로 복귀). warn·error 줄은 색과 ✕로 표시. 연결이 끊기면 "서버 연결 끊김"을 보이고 2초 뒤 다시 잇는다. `warning`이 비어 있지 않으면 위에 띄운다. 버튼은 화면 전환용뿐이다.

- [ ] **Step 1: 실패하는 시험**
```python
def test_frontend_served_and_safe():
    assert client.get("/").status_code == 200
    js = client.get("/app.js").text
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js
    for f in ("/", "/app.js", "/style.css"):
        assert "https://" not in client.get(f).text
```
- [ ] **Step 2:** `PY -m pytest -q backend/tests` → FAIL
- [ ] **Step 3:** 구현한다. 글자는 `textContent`로만 넣는다. 요청을 고른 상태는 갱신 뒤에도 유지한다.
- [ ] **Step 4:** `PY -m pytest -q backend/tests` → PASS
- [ ] **Step 5: `docs/SETUP.md`에 실행 방법을 적는다** (ROS source 뒤, 저장소 최상위)
```
ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST venvs/bedside/bin/python -m backend.app.main
```
실물은 도메인 60과 로봇 PC의 RMW·네트워크 설정을 쓴다 (`work_logs/2026-12-23_2024_*PC간네트워크.md`). 실물에서는 확인 안 함이라고 적는다.
- [ ] **Step 6: 전체 시험**
```
PY -m pytest -q ros2_ws/src/bedside_core/test
PY -m pytest -q ros2_ws/src/bedside_{voice,robot,manager,bringup}/test
PY -m pytest -q backend/tests
cd ros2_ws/src/bedside_robot/handover && env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m pytest -q tests && env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m leash_arm.run --mock --scenario all
```
Expected: 모두 통과
- [ ] **Step 7: 사람 확인을 요청한다.** 터미널 3개: `mock.launch.py`, `fake_inputs`, 추적 서버. 화면에서 확인할 것: "물 줘"→"응"이 한 요청, 확인 질문 중의 "멈춰"가 그 요청에 보임, 서버를 껐다 켠 뒤 지난 기록이 보임. 거부 이유는 launch를 새로 켜고 `ros2 run bedside_bringup fake_inputs --ros-args -p human_valid:=false`로 "물 줘"→"응" 하면 robot의 `목표 거부: <이유>`가 그 요청에 보여야 함. 결과 표를 쓰고 멈춘다.
- [ ] **Step 8: Commit** `feat(frontend): 요청 추적 화면`
