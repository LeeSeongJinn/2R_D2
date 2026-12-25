# 환자 화면 눈으로 고르기 합치기 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 환자 화면 주소 하나(8010, 모의 8000)에서 누르기·말·눈으로 고르고, 보정도 그 화면에서 한다.

**Architecture:** `tools/screen_input.py`를 backend에 합친다. 시선 계산은 backend가 `venvs/gaze`로 띄우는 자식 프로세스가 하고 표준입출력 JSON 줄로 주고받는다. 선택 잠금은 `frontend/patient/dwell.js`에 둔다.

**Tech Stack:** FastAPI, rclpy, eyetrax 0.4.0 (`venvs/gaze`), numpy, 빌드 없는 HTML·JS, pytest, `node --test`.

**Spec:** `docs/superpowers/specs/2026-12-25-screen-gaze-design.md`

## Global Constraints
- 모의 전용. 입력은 `--input`일 때만, 그때 `ROS_DOMAIN_ID=77` + `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. 시뮬은 `2R_D2_sim/screen.py`만 60으로 덮는다.
- 화면 시선은 `Heartbeat`를 내지 않는다.
- 얼굴 영상은 저장·전송하지 않는다. 보정 npz는 `gaze_ui/gaze/models/screen/calib.npz` (git 제외).
- `gaze_ui/`와 `handover/`는 고치지 않는다. 새 가상환경을 만들거나 패키지를 설치하지 않는다.
- 응시: 물건·간호사 3000ms, 예·아니오 2000ms, 멈춤 1000ms. 위쪽 글 500ms면 풀림, 20s 뒤 다시 잠김.
- 시작 전: `git status`. `frontend/patient/{app.js,index.html}`의 다른 세션 변경이 커밋되기 전에는 Task 1을 시작하지 않는다.
- Task마다 끝에: handover 테스트와 모의 데모(CLAUDE.md의 두 명령), 작업 로그 기록. ROS 시험 도메인은 41.
- 테스트 실행: `env -u PYTHONPATH venvs/bedside/bin/python -m pytest -q backend/tests` / `node --test frontend/patient/dwell.test.js`
- 커밋은 사용자가 허락한 경우만. 내 파일만 `git add`한다. `2R_D2_sim/`은 git에 넣지 않는다.

## Review Focus
1. 천장·화면 밖을 계속 봄 → 아무것도 안 골라지고 풀리지도 않는다. (Task 4)
2. ④를 연 동안 말로 요청해 로봇이 움직임 → ④가 닫히고 [멈춤]이 보인다. (Task 3)
3. 시선 자식이 죽거나 웹캠이 없음 → 화면·누르기·[멈춤]은 그대로, 칩 "끊김". (Task 2)
4. `--input` 없이 도메인 60에서 켬 → `/pick`은 거절되고 publisher가 없다. (Task 1)
5. 다른 웹 페이지가 `/pick`, `/api/calib/reset`을 보냄 → 403. (Task 1, 2)

---

### Task 0: 재기 (사람이 함, 코드 변경 없음)
- [ ] **Step 1:** `cd ~/project/2R_D2/gaze_ui; GAZE_ENV=~/project/2R_D2/venvs/gaze BEDSIDE_SCREEN_ORIGIN=http://127.0.0.1:8010 ./run_web.sh --engine eyetrax`
- [ ] **Step 2:** 5000에서 시선 보정 → 8010을 F11로 열고, 타일을 골고루 정해 10번 고른다. 확인 화면이 뜨면 매번 "아니오"로 끝낸다.
- [ ] **Step 3:** 작업 로그에 맞음 / 다른 타일 / 안 골라짐을 따로 적는다. 7 미만이면 (임시 기준) 여기서 멈추고 타일 크기를 다시 정한다.

### Task 1: 입력 서버를 backend로 합치기

**Files:**
- Create: `backend/app/input.py`, `backend/app/ros_send.py`, `backend/tests/test_input.py`
- Modify: `backend/app/main.py`, `backend/config/backend.yaml` (`input_url` 삭제), `backend/tests/test_state.py` (phrase 시험 이동), `frontend/patient/app.js`, `ros2_ws/src/bedside_bringup/launch/mock.launch.py`
- Delete: `tools/screen_input.py`, `tools/tests/test_screen_input.py`

**Interfaces — Produces:**
- `input.phrase(pick, items: dict) -> str` (지금 동작 그대로)
- `input.same_page(origin_header: str|None, content_type: str|None, origin: str) -> bool`
- `input.deliver(pick, items: dict, send: Callable[[str], None], stop: Callable[[], None]) -> int` (200 또는 400)
- `input.pin_mock_env(env: MutableMapping) -> None`
- `ros_send.Sender(node)` — `.send(text)`, `.stop()`: 지금 `screen_input.main`의 두 함수 그대로
- `main.make_app(state, cfg, mock, sender=None, tracker=None)`; `/api/state`에 `input: bool`, `POST /pick` (`sender`가 없으면 404, `same_page`가 아니면 403, 본문 200바이트 초과 400)

- [ ] **Step 1: 실패하는 시험** (`test_input.py`)
```python
def test_stop_goes_to_emergency_not_utterance():
    said, stops = [], []
    assert deliver("stop", ITEMS, said.append, lambda: stops.append(1)) == 200
    assert (said, stops) == ([], [1])

def test_item_is_an_utterance():          # deliver("water") -> said == ["물 줘"], stops == []
def test_unknown_pick_sends_nothing():    # "멈춰", ["water"], None -> 400, said == [], stops == []
def test_other_page_is_rejected():
    assert same_page("http://127.0.0.1:8000", "application/json", ORIGIN)
    assert not same_page("http://evil.test", "application/json", ORIGIN)
    assert not same_page(None, "application/json", ORIGIN)
    assert not same_page(ORIGIN, "text/plain", ORIGIN)

def test_input_is_pinned_to_mock_domain():
    env = {"ROS_DOMAIN_ID": "60"}
    pin_mock_env(env)
    assert env == {"ROS_DOMAIN_ID": "77", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
```
- [ ] **Step 2:** 실행 → FAIL (`No module named backend.app.input`)
- [ ] **Step 3:** 위 Interfaces대로 구현. `main()`은 `--input`이면 `rclpy.init()` **전에** `pin_mock_env(os.environ)`, `Sender`는 그때만 만든다. 화면: `inputUrl` 대신 `canInput = v.input`, `fetch("/pick")`. offline의 `body()`는 `v.input ? stopTile() : ""` (manager·robot 소식만 끊긴 때는 backend가 살아 있어 정지를 보낼 수 있다). backend에 못 닿은 때의 render는 `input: false`를 넘기고 `sub`는 "“멈춰”라고 말하거나 병상의 호출 버튼을 누르세요". `STOP_FAILED` 동작은 남긴다. `mock.launch.py`는 screen이면 backend에 `--input`만 붙이고 두 번째 `ExecuteProcess`를 없앤다.
- [ ] **Step 3b: 경로 시험** (`test_input.py`, uvicorn을 빈 포트에 스레드로 띄우고 urllib로 요청. `TestClient`는 쓰지 않는다): `sender` 없음 → `/pick` 404, 다른 Origin → 403, `stop` → 200이고 `stop()` 정확히 1번. `Request`는 `main.py` 모듈 위에서 import한다 (`from __future__ import annotations` 때문).
- [ ] **Step 3c: 시뮬도 같이** (떠 있는 8010이 디스크의 새 JS를 내주므로 미루면 깨진다): `2R_D2_sim/screen.py`는 backend만 (설정 `port=8010`, `rclpy.init(domain_id=60)`, `sys.argv`에 `--input`), `ecosystem.config.js`는 앱 하나 `bed-screen`, `check.py`의 8011 → `http://127.0.0.1:8010/pick` + `Origin: http://127.0.0.1:8010`. `pm2 delete bed-screen-backend bed-screen-input && pm2 start ecosystem.config.js` (`pm2 save` 하지 않는다). `check.py`의 화면 정지 시나리오 통과.
- [ ] **Step 4:** backend 시험 통과. `colcon build` 뒤 `ros2 launch bedside_bringup mock.launch.py screen:=true` + `fake_inputs`로 누르기·[멈춤] 확인. 이어서 `--input` 없이 `main.py`만 켜고 같은 Origin으로 `curl -X POST /pick` → 404.
- [ ] **Step 5:** 커밋 `환자 화면 입력을 backend에 합침`

### Task 2: 시선 자식 프로세스

**Files:**
- Create: `backend/app/gaze_calib.py` (numpy만), `backend/app/gaze_child.py` (자식 프로그램), `backend/app/gaze_proc.py` (backend 쪽), `backend/tests/test_gaze_calib.py`, `backend/tests/test_gaze_proc.py`
- Modify: `backend/app/main.py`, `backend/config/backend.yaml` (`gaze_url` 삭제, `gaze:` 추가), `frontend/patient/{app.js,gaze.js}`

**Interfaces — Produces:**
- `backend.yaml`: `gaze: {enabled: true, python: venvs/gaze/bin/python, camera: "", relock_s: 20, restart_s: 5}` (`camera`는 `GAZE_FACE_CAM`으로 넘김, 비면 기본)
- `gaze_calib.Calibration(path: Path, version: int)`: `start()`, `add(xy: tuple, feats: list) -> int`, `finish() -> dict{ok, err_pct|msg}`, `predict(feat) -> tuple|None`, `reset()`, `at: str`
  - `gaze_ui/web/app.py`의 `drop_outliers`(0.8), `Mapper`(표준화 → 끝 6칸 가중치 2 → Ridge alpha 1.0, numpy로), 실패 기준(점 8개 미만 또는 표본 60개 미만)과 문구를 따른다. npz에 `X, Y, ver, at`만 저장. pickle을 쓰지 않는다. `ver`가 다르면 읽지 않는다.
- 자식 줄 규약 — 입력 `{"id", "cmd": "start"|"collect"|"finish"|"reset"|"status", "x", "y", "ms"}`; 출력 `{"type":"gaze","face","blink","x","y","t"}` 또는 `{"type":"reply","id",...}`
  - `gaze_ui/web/engines.py`의 `EyetraxEngine`만 import. 라이브러리(네이티브 포함) 출력이 섞이지 않게 규약용 fd를 복제한 뒤 `os.dup2(2, 1)`. 표준입력은 별도 스레드로 읽어 `collect` 중에도 프레임과 gaze 줄이 흐른다. stderr는 파이프로 잡지 않고 물려받는다. 깜빡임 뒤 0.25s는 blink로 본다. 표준입력이 닫히면 끝난다 (고아 방지).
- `gaze_proc.GazeProcess(cmd: list[str], env: dict, restart_s: float)`: `start()`, `latest() -> dict|None`, `request(cmd: str, timeout: float = 5.0, **kw) -> dict` (죽었거나 시간 초과면 `{"ok": False, "msg": ...}`), `close()`
- 자식은 `--input`일 때만 띄운다 (보기 전용 backend가 `gaze_ui`가 쓸 웹캠을 잡지 않게).
- HTTP: `GET /events/gaze` (SSE, async), `POST /api/calib/{start,collect,finish,reset}`, `GET /api/calib` → `{at}`. POST는 `same_page`. `tracker`가 없으면 404.

- [ ] **Step 1: 실패하는 시험**
```python
def test_fit_predicts_screen_point(tmp_path):     # 점 9개 x 10표본, feat = [x, y] + 0 6칸 → predict((0.5,0.5)) 오차 < 0.05, ok True
def test_too_few_points_is_refused(tmp_path):     # 점 3개 → ok False, predict is None, 파일 없음
def test_calibration_survives_restart(tmp_path):  # 새 객체가 같은 값 예측, at 같음
def test_other_version_is_ignored(tmp_path):      # version 다르면 predict is None
def test_reset_removes_file(tmp_path):
# test_gaze_proc.py: tmp_path에 가짜 자식 스크립트를 써서 sys.executable로 띄운다
def test_reads_latest_gaze_and_reply(tmp_path):
def test_restarts_dead_child(tmp_path):           # 한 줄 쓰고 종료하는 자식 → restart_s=0.1에 두 번째 pid
def test_request_to_dead_child_fails_fast(tmp_path):   # ok False, timeout 안에 돌아옴
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현. `app.js`는 `Gaze.connect("/events/gaze")`. 웹캠이 없으면 자식은 gaze 줄을 내지 않고 1초마다 다시 연다.
- [ ] **Step 3b:** 경로 시험 추가: 다른 Origin → `/api/calib/reset` 403, `tracker` 없음 → 404.
- [ ] **Step 4:** 시험 통과. 실행해서 `curl -sN http://127.0.0.1:8000/events/gaze | head -3`, 자식을 `kill`한 뒤 5초 안에 다시 뜨고 [멈춤]이 눌리는지 확인.
- [ ] **Step 5:** 커밋 `환자 화면 backend가 시선 자식 프로세스를 띄움`

### Task 3: ④ 시선 맞추기 화면

**Files:**
- Create: `frontend/patient/calib.js`
- Modify: `frontend/patient/{index.html,app.js,gaze.js,style.css}`

**Interfaces — Produces:** `Calib.open()`, `Calib.close()`, `Calib.active: boolean`; `Gaze.pause(on: boolean)`

- [ ] **Step 1:** `#cEye`를 `<button>`으로 (**`data-pick` 없음**). `v.screen`이 `idle`·`done`일 때 누르면 `Calib.open()`.
- [ ] **Step 2:** `calib.js`: 점과 순서는 `gaze_ui/web/static/app.js`의 `GRID9`, `FIVE`, `ROUNDS` 그대로 (고개 돌림 제외). 점마다 900ms 기다림 → `collect` 1200ms. 전체 화면 요청 후 끝나도 유지. [취소], 지난 보정 날짜, [지우기]. 여는 동안 `Gaze.pause(true)`.
- [ ] **Step 3:** `render()`에서 `v.screen`이 `idle`·`done`이 아니면 `Calib.close()` (닫힌 뒤 남은 점·응답은 버린다).
- [ ] **Step 4:** 확인: `fake_inputs`로 ④를 연 채 "물 줘" → ④가 닫히고 확인 화면. "멈춰" → 정지 화면. 실제 웹캠 보정 1번.
- [ ] **Step 5:** 커밋 `환자 화면에 시선 맞추기 화면`

### Task 4: 선택 잠금

**Files:** Modify `frontend/patient/{dwell.js,dwell.test.js,gaze.js,app.js}`, `backend/app/main.py` (`/api/state`에 `relock_s`)

**Interfaces — Produces:** `new Dwell(relockMs = 20000)`, `update(target, hold, blink, now, onTitle = false) -> string|null`, `reset()` (화면 바뀜), `lost(now)`, `stopShown()`, `open: number|null` (풀린 시각), `progress(hold, now)`

- [ ] **Step 1: 실패하는 시험** (`look`에 `onTitle` 인자, `ready()`는 `onTitle`로 600ms)
```js
test("타일 밖을 봐도 위쪽 글을 안 보면 고르지 않는다")   // null 5000ms → water 6000ms → []
test("위쪽 글을 0.5초 보면 풀린다")                      // ready → water 3300ms → ["water"]
test("고른 뒤에는 다시 위쪽 글")                          // pick 뒤 null 700, yes 3000 → []
test("20초 동안 안 고르면 다시 잠긴다")                   // ready → null 20100 → water 4000 → []
test("멈춤은 위쪽 글 없이 1초")                           // null 700 → stop(1000) 1200ms → ["stop"]
test("눈 앞에 생긴 멈춤은 밖을 보기 전에는 안 센다")      // 새 Dwell → stopShown() → stop(1000) 5000ms → []
test("얼굴을 놓쳐도 멈춤은 된다")                          // null 700 → lost() → stop 1200 → ["stop"]
test("찾는 중에서 가져오는 중으로 바뀌어도 멈춤은 된다")     // null 700 → screen 바뀜(멈춤 타일은 계속 있음) → stop 1200 → ["stop"]
```
기존 시험(깜빡임, 잠깐 벗어남)은 새 `ready()`로 그대로 통과해야 한다.
- [ ] **Step 2:** `node --test` → 새 시험 FAIL
- [ ] **Step 3:** 구현. 물건·예·아니오·간호사는 `open !== null`일 때만 대상, 멈춤은 **멈춤 타일이 없다가 나타난 뒤**(`stopShown()`) 또는 멈춤을 고른 뒤에, 멈춤 아닌 곳을 500ms 본 적이 있을 때만. 이 표시는 얼굴 놓침, 찾는 중↔가져오는 중, 간호사 선택으로 지우지 않는다. 얼굴 놓침은 `lost()`: 응시 시간은 처음부터, 잠금은 700ms(`STALE_MS`) 넘게 놓쳤을 때만. 재잠금(20s)은 `cand === null`일 때만. `gaze.js`: `onTitle = !!hit?.closest(".title")`, 안내는 `open === null && target && target !== "stop"`, 전체 화면이 아니면(`window.screen` 크기 비교, 2px 허용, `#gaze=mouse`는 제외) 고르지 않고 `problem()`이 "전체 화면 아님". `window.screen`은 지역 변수 `screen`에 가려지므로 `window.`를 붙인다. `relock_s`는 `/api/state`의 `relock_s`로 받는다.
- [ ] **Step 4:** 시험 통과. `#gaze=mouse`로 화면 확인.
- [ ] **Step 5:** 커밋 `눈 선택은 위쪽 글을 본 뒤에만`

### Task 5: 문서, 다시 재기

**Files:**
- Modify: `docs/INTERFACES.md`, `docs/SETUP.md`, `backend/README.md`, `docs/superpowers/specs/2026-12-24-patient-screen-design.md` (§2, 3, 5, 6), `backend/app/{main.py,ros_bridge.py}` 첫 줄 설명

- [ ] **Step 4:** 문서: 입력은 backend `--input`, "구독만" 문장 고침, backend에 못 닿을 때는 [멈춤] 없음, 잠금 규칙, ④.
- [ ] **Step 5 (사람):** 실제 눈으로 10번 다시 재고 로그에 적는다 (Task 0과 비교).
- [ ] **Step 6:** 커밋 `화면 시선 합치기 문서`
