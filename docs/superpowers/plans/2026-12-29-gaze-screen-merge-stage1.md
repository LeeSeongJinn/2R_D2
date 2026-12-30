> **쓰지 않음 (2026-12-29):** 방식 B로 바꿨다. 설계 문서 맨 위 참고.

# 시선 화면 합치기 1단계 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 환자 화면에서 책상 물건을 (마우스로 시선을 대신해) 골라 manager의 확인을 거쳐 결과까지 본다.

**Architecture:** 책상 영상·물건 찾기·맞추기·응시는 자식 프로세스(`venvs/detect`)가 하고, backend가 고른 것을 기존 `deliver()`로 보낸다. 확인·실행·결과는 manager/robot 소식을 그리는 지금 화면을 그대로 쓴다. 옛 화면 시선 코드는 남기고 `--desk-mouse`일 때만 새 것을 쓴다.

**Tech Stack:** Python 3.12, FastAPI, numpy, OpenCV, 순수 JS. `gaze_ui/web/flow.py`(Dwell, Align)와 `desk_seg.py`를 import해서 쓴다.

**Spec:** docs/superpowers/specs/2026-12-29-gaze-screen-merge-design.md

## Global Constraints

- 로봇을 움직이는 것은 실행하지 않는다. 확인은 모의(도메인 77)만.
- `gaze_ui/` 파일은 고치지 않는다 (팀원 작업 중).
- manager의 확인을 건너뛰지 않는다. 고른 것은 `backend/app/input.py`의 `deliver()`로만 보낸다.
- `--touch safe`에서는 시선으로 팔을 출발시키지 못한다.
- 영상은 저장하지 않는다. 최신 한 장만 메모리에 둔다.
- 응시 3.0초 (`flow.HOLD`), 각도 8.0도 (`flow.LIMIT`), 옮겨짐 8.0도 (`flow.MOVED_DEG`), 사라짐 1.5초 (`flow.GONE_S`).
- 화면이 `/api/state`를 **3.0초** 넘게 안 물으면, 시선으로 출발시킨 일은 `Emergency STOP`.
- 검출 이름 → id: `컵: cup, 물통: water, 휴지: tissue, 충전기: charger, 과자: snack`.
- 새 브랜치를 만들지 않고 현재 폴더에서 고친다. 커밋은 사용자가 요청할 때만.
- 시험: `venvs/bedside/bin/python -m pytest -q backend/tests`.

## Review Focus

- 같은 이름의 물건이 둘: 둘 다 골라지되 보내는 것은 이름 하나 (Task 1).
- 고르는 순간 음성 요청이 먼저 들어가 화면이 바뀜: 409로 아무것도 안 보내고 대기로 (Task 3).
- 표에 없는 검출 이름: 고를 수 없다 (Task 1).
- 책상 사진이 1초 넘게 낡음: 고르기를 그만두고 아무것도 안 보냄 (Task 1).
- 확인 중에 자식이 죽음: `cancel`을 보낸다 (Task 3).

## Task 0: 시작 전 (사람 확인)

- [ ] `backend`, `frontend` 등의 커밋 안 된 변경을 먼저 커밋할지 사용자에게 묻는다. 답 없이는 Task 3부터(같은 파일을 고침) 시작하지 않는다.
- [ ] `git status -sb`와 `pgrep -af 'pytest|colcon'`으로 다른 작업이 없는지 본다. 원격이 앞서 있으면 겹치는 파일을 확인한 뒤 당긴다.
- [ ] `venvs/bedside/bin/python -m pytest -q backend/tests` 기준값을 기록한다 (67 통과였음).

---

### Task 1: 고르기 상태기 (순수 코드)

**Files:**
- Create: `backend/app/desk_table.py`, `backend/app/desk_select.py`
- Test: `backend/tests/test_desk_select.py`

**Interfaces:**
- Produces `desk_table.Table(grid, eye, corners)`: `cm(u, v)`, `angle(x, y, z=0.0)`, `points`. `gaze_ui/gaze/gaze_real.py`의 `Table`에서 이 부분만 옮긴다 (그 파일은 `eyetrax`를 import해 가져다 쓸 수 없다).
- Produces `desk_select.default_table(width: int, height: int) -> Table`: 화면을 10% 들인 네 점, grid (45, 45), eye (55, 60).
- Produces `desk_select.Selector(look, ids: dict, clock=time.monotonic, align_at=None)`
  - `look() -> (items, err)`; item은 `{"label", "angle", "box", "poly"}`
  - `start()`, `stop()`, `watch(id: str | None)`
  - `tick(gaze: dict) -> list[dict]`: 낼 사건. `{"type": "pick", "id": ...}` 또는 `{"type": "lost", "id": ...}`
  - `snapshot() -> {"state": "off"|"align"|"select"|"picked", "message", "items": [{"id","label","box","poly"}], "progress": [float], "align": float}`
- Consumes: `flow.Dwell`, `flow.Align`, `flow.apart`, 상수 (`sys.path`에 `gaze_ui/web`).

- [ ] **Step 1: 실패하는 시험** (가짜 clock을 0.1초씩 밀며 `tick`)
  - `test_three_seconds_on_cup_picks_once`: 컵 각도를 3.5초 → 사건이 정확히 `[{"type":"pick","id":"cup"}]` 한 번, state `picked`.
  - `test_looking_elsewhere_picks_nothing`: 10초 → 사건 `[]`.
  - `test_unknown_label_is_not_selectable`: `{"label":"안경"}`만 있으면 `items == []`, state `off`, message에 "못 찾".
  - `test_two_cups_pick_one_name`: 컵 둘 중 하나를 보면 `id == "cup"` 한 번.
  - `test_stale_desk_aborts`: 고르는 중 `look`이 `([], "책상 카메라 사진이 없어요")` → state `off`, 사건 `[]`.
  - `test_align_shifts_gaze`: `align_at=[0,0]`, 시선 `[3,0]`을 안내 3초 + 2초 유지 → `select`로 넘어가고 이후 `[3+a, b]`가 각도 `[a, b]`의 물건을 고른다.
  - `test_moved_while_watching_is_lost`: `watch("cup")` 뒤 컵 각도 +10도 → `[{"type":"lost","id":"cup"}]` 한 번. +3도면 `[]`.
  - `test_gone_while_watching_is_lost_after_1_5s`: 1.0초 안 보임 → `[]`, 1.6초 → `lost`.
- [ ] **Step 2:** `venvs/bedside/bin/python -m pytest -q backend/tests/test_desk_select.py` → FAIL (모듈 없음).
- [ ] **Step 3: 구현.** `look`은 고르는 동안과 `watch` 중에 0.5초마다 부른다. 맞추기·응시 계산은 `flow`의 클래스를 쓰고 새로 만들지 않는다.
- [ ] **Step 4:** 같은 명령 → PASS.

### Task 2: 자식 프로그램

**Files:**
- Create: `backend/app/desk_child.py`
- Modify: `backend/app/gaze_proc.py` (`_receive`), `backend/tests/test_gaze_proc.py`
- Test: `backend/tests/test_desk_child.py`

**Interfaces:**
- Consumes: Task 1의 `Selector`, `default_table`, `Table`.
- Produces `GazeProcess(cmd, env, restart_s, on_event=None)`: `"type"`이 `pick`/`lost`인 줄은 `on_event(msg)`를 부른다. `"gaze"`, `"reply"`는 지금처럼.
- 자식 표준출력: `{"type":"gaze","t", "size":[w,h], ...Selector.snapshot()}`, 사건 줄. 표준입력 명령: `start`, `stop`, `watch`(`id`), `mouse`(`u`,`v` 또는 null), `frame` → `reply.jpeg`(base64).
- 자식 인자: `--desk <이미지 파일|카메라 번호|주소>`, `--seg <desk_seg spec, 기본 rfdetr>`, `--setup <gaze_real_setup.json>` (없으면 `default_table`), `--mouse` (1단계는 필수).
- `desk_child.mouse_angle(items, table, u, v) -> list`: 물건 상자 안이면 그 물건 각도, 아니면 `table.angle(*table.cm(u, v))`.

- [ ] **Step 1: 실패하는 시험**
  - `test_gaze_proc`: `test_event_lines_reach_callback` — `pick` 줄을 내는 가짜 자식 → callback이 그 dict를 받는다.
  - `test_child_with_still_image`: `--mouse --seg manual --desk <tmp.png>`로 띄우고 (manual 항목 파일은 `--items`로 tmp 경로) `frame` 답이 JPEG, `start` 뒤 gaze 줄의 `items[0]["id"] == "cup"`.
  - `test_mouse_inside_box_gives_item_angle`.
- [ ] **Step 2:** FAIL 확인.
- [ ] **Step 3: 구현.** 표준출력 분리는 `gaze_child.py`의 `main()`과 같은 방식(`os.dup`). 정지 이미지는 매 바퀴 다시 읽지 않고 시각만 새로 한다. 카메라가 끊기면 1초 뒤 다시 연다.
- [ ] **Step 4:** `venvs/bedside/bin/python -m pytest -q backend/tests` → PASS.

### Task 3: backend 연결과 안전

**Files:**
- Create: `backend/app/desk_gaze.py`
- Modify: `backend/app/main.py` (`make_app(..., desk=None)`, `main()`의 `--desk-mouse <이미지|번호|주소>`), `backend/config/backend.yaml` (`desk_gaze:` — `python: venvs/detect/bin/python`, `seg: rfdetr`, `ids:`, `screen_lost_s: 3.0`)
- Test: `backend/tests/test_desk_gaze.py`

**Interfaces:**
- Consumes: `GazeProcess(..., on_event=)`, `input.deliver`, `State.view()`.
- Produces `DeskGaze(state, send, stop, level: str, screen_lost_s: float, clock=time.monotonic)`
  - `on_event(msg)`, `polled()` (`/api/state`에서 부름), `tick(child_alive: bool)` (0.1초마다), `attach(proc)`
- HTTP: `POST /api/desk/start`, `/api/desk/stop`, `/api/desk/mouse`(`u`,`v`) — 모두 `read_json`(같은 출처) 검사, `desk is None`이면 404. `GET /api/desk.jpg`. `/api/state`에 `"desk": null | snapshot+size`.

- [ ] **Step 1: 실패하는 시험** (가짜 state, send/stop 기록, 가짜 clock)
  - `test_pick_sends_utterance`: 화면 `idle`에서 pick cup → `send` `["컵 줘"]`.
  - `test_safe_level_sends_nothing`: level `safe` → `[]`.
  - `test_pick_on_confirm_screen_sends_nothing`: 화면 `confirm` → `[]`, 자식에 `stop`.
  - `test_lost_during_confirm_cancels`: pick 뒤 화면 `confirm`, `lost` → `send` 마지막이 `"취소"`.
  - `test_lost_of_voice_request_is_ignored`: pick 없이 `lost` → `[]`.
  - `test_child_death_during_confirm_cancels`: pick 뒤 `confirm`, `tick(False)` → `"취소"` 한 번.
  - `test_screen_silent_while_moving_stops_once`: pick 뒤 `moving`, 3.1초 `polled` 없음 → `stop` 정확히 1번. 2.9초면 0번.
  - `test_screen_silent_after_voice_request_does_not_stop`: pick 없이 `moving` → 0번.
  - `test_ownership_ends_on_done`: pick → `moving` → `done` → 다시 `moving`(음성) → 조용해도 0번.
  - `test_desk_routes_need_same_origin`: 다른 Origin → 403.
- [ ] **Step 2:** FAIL 확인.
- [ ] **Step 3: 구현.** "내가 시작한 일"은 pick을 보낸 때부터 화면이 `confirm`/`busy`/`moving`을 지나 `idle`/`done`/`refused`/`failed`로 돌아올 때까지 (보낸 뒤 3초 안에 아무 변화가 없으면 버린다). `confirm`에 들어가면 자식에 `watch`. `--desk-mouse`는 `--input`일 때만 받고 (실제 로봇 1단계 제외), 켜면 옛 `GazeProcess(gaze_child)`를 띄우지 않는다.
- [ ] **Step 4:** `venvs/bedside/bin/python -m pytest -q backend/tests` → PASS.

### Task 4: 화면

**Files:**
- Create: `frontend/patient/desk.js`, `frontend/patient/desk.test.js`
- Modify: `frontend/patient/app.js` (`body()`, `render()`), `index.html`, `style.css`

**Interfaces:**
- Consumes: `/api/state`의 `desk`, `/api/desk.jpg`, `/api/desk/{start,stop,mouse}`.
- Produces `Desk.html(desk) -> string`, `Desk.toImage(rect, size, x, y) -> [u, v] | null`, `Desk.update(el, desk)`.

- [ ] **Step 1: 실패하는 시험** (`dwell.test.js`와 같은 방식)
  - `toImage`: 640x480 영상이 320x240 상자(왼쪽 위 0,0)에 있으면 (160,120) → `[320,240]`, 밖 → `null`.
  - `html`: state `off` → "바라보고 고르기" 버튼 (`data-desk="start"`), `select` → 물건마다 다각형과 이름, `progress` 0.5 → 그 물건에 `data-progress="0.5"`.
- [ ] **Step 2:** `node frontend/patient/desk.test.js` → FAIL.
- [ ] **Step 3: 구현.** `v.desk`가 있고 화면이 `idle`/`done`이면 `body()`는 `Desk.html` + 지금의 물건 타일(터치용) + 간호사. 영상은 0.2초마다 새로 받는다. 마우스는 0.1초 간격으로만 보낸다. `Gaze`(옛 화면 시선)는 `v.gaze_url`이 빈 값이라 켜지지 않는다.
- [ ] **Step 4:** `node frontend/patient/desk.test.js`, `dwell.test.js`, `calib.test.js` → PASS.

### Task 5: 모의에서 끝까지, 문서

**Files:**
- Modify: `docs/SETUP.md`, `docs/INTERFACES.md` (새 HTTP 경로)
- Create: `work_logs/…`

- [ ] **Step 1:** 터미널 셋 (도메인 77): `ros2 launch bedside_bringup mock.launch.py`, `venvs/bedside/bin/python backend/app/main.py --input --desk-mouse <컵이 보이는 사진>`, `ros2 run bedside_bringup fake_inputs`. 사진은 저장소 밖 임시 폴더에 두고 `--seg manual`용 항목 파일을 함께 만든다.
- [ ] **Step 2:** 화면에서 컵에 마우스를 3초 → "컵을 드릴까요?" → "예" → "가져다 드렸어요". 결과를 화면 캡처와 로그로 남긴다.
- [ ] **Step 3:** 옮기는 중 브라우저 탭을 닫는다 → 3초 뒤 로그에 정지.
- [ ] **Step 4:** `--touch safe`와 `--desk-mouse`를 함께 주면 시작을 거부하는지 확인.
- [ ] **Step 5:** `venvs/bedside/bin/python -m pytest -q backend/tests ros2_ws/src/bedside_manager/test` → PASS. `handover` 시험과 `leash_arm.run --mock --scenario all` 통과.
