# 시선 켬/끔 토글 Implementation Plan

> **For agentic workers:** superpowers:executing-plans (이 세션에서 직접). Steps use checkbox syntax.

**Goal:** 환자 화면 토글로 음성+시선 ↔ 음성만을 바꾼다. 화면 배치는 그대로.

**Architecture:** backend가 값을 갖고 `gaze_enabled` (std_msgs/Bool, TRANSIENT_LOCAL)로 알린다. manager의 Dialog가 시선 기록을 버리고, backend는 시선 자식을 멈추고, 화면은 시선 고르기를 끈다.

**Spec:** docs/superpowers/specs/2026-12-27-gaze-toggle-design.md

## Global Constraints
- 처음 값은 켬. 메시지를 받은 적 없는 manager는 지금과 같이 동작한다.
- 말하기, "멈춰"·"아파", 확인 단계, 안전 판단, 누르기 범위는 바꾸지 않는다. `backend.yaml`은 건드리지 않는다.
- 토글에는 `data-pick`을 붙이지 않는다.
- ROS 시험은 도메인 60, 77을 피한다. 내 파일만 다룬다. 커밋은 요청받을 때.

## Review Focus
- 끈 직후 시선 자식이 뜨는 중: 카메라를 잡은 자식이 남지 않는다 (Task 2 시험)
- 껐다 켠 뒤 예전 시선으로 "저거"를 고르지 않는다 (Task 1 시험)
- 늦게 켠 manager가 끔을 받는다 (Task 1 시험)
- 맞추기 화면이 열려 있을 때 끄면 닫힌다 (Task 3 화면 확인)
- 끈 화면에서 "바라보" 문구가 남지 않는다 (Task 3 화면 확인)

---

### Task 1: 대화와 manager
**Files:** `bedside_core/dialog/fsm.py`, `bedside_manager/manager_node.py`, `bedside_manager/package.xml`, `test_fsm.py`, `test_manager_node.py`, `docs/INTERFACES.md`, 기준 설계서
**Produces:** `Dialog.on_gaze_enabled(on: bool) -> list`; 토픽 `gaze_enabled` (구독 QoS depth 1, TRANSIENT_LOCAL)
- [ ] 시험: 시선 기록 있음 → `on_gaze_enabled(False)` → "저거 줘"가 `status.step == "choose"`, 말은 `POINT_OFF = "화면을 보고 이름을 말씀해 주세요"`. 끈 동안의 `on_gaze`·`on_ray`는 무시. 다시 켠 직후 "저거"는 예전 기록을 쓰지 않음
- [ ] 시험(manager): backend처럼 먼저 `False`를 보낸 뒤 만든 manager가 `dialog.gaze_on is False`
- [ ] 실패 확인 → 구현(끔: `gaze.seen`, `rays.seen` 비움. 진행 중인 요청은 그대로) → 통과
- [ ] 문서에 토픽 한 줄

### Task 2: backend
**Files:** `backend/app/{main,gaze_proc,ros_send,state}.py`, `backend/tests/{test_gaze_proc,test_input}.py`
**Produces:** `GazeProcess.set_enabled(on: bool)`, `Sender.gaze(on: bool)`, `POST /gaze-mode {"on": bool}`, `/api/state`의 `gaze_on: bool`, `gaze_toggle: bool`
- [ ] 시험(proc): off→자식 0개, `latest()` None, off→on→자식 1개(restart_s를 안 기다림), 뜨기 전에 off해도 0개
- [ ] 시험(route): 200이면 `sender.gaze(False)`와 `tracker.set_enabled(False)`, state에 `gaze_on False`; sender 없으면 404; 다른 Origin 403; `{"on":"no"}` 400; level `safe`에서 200
- [ ] 실패 확인 → 구현(같은 객체와 스레드 하나를 유지. 경로는 asyncio.Lock 아래 `run_in_threadpool`. `Sender`가 만들 때 True를 한 번 보냄) → 통과

### Task 3: 화면
**Files:** `frontend/patient/{index.html,app.js,gaze.js,style.css}`, `docs/SETUP.md`
**Consumes:** Task 2의 `gaze_on`, `gaze_toggle`, `/gaze-mode`
**Produces:** `Gaze.enable(on)`
- [ ] `#cGaze` 버튼 (`시선 켬`/`시선 끔`, `gaze_toggle`일 때만). 끔: `Gaze.enable(false)`, `cEye` 숨김, `Calib.close()`, `Calib.offer()` 안 함, 평소 문구 "말씀하세요", 고르기 문구 "이름을 말씀하세요". `#gaze=mouse`에도 적용
- [ ] `node --test frontend/patient/*.test.js` 통과
- [ ] 모의(`mock.launch.py screen:=true`, `#gaze=mouse`)에서: 켬은 올려 두면 골라짐, 끔은 안 골라지고 눌러서는 골라짐. 캡처 2장
- [ ] CLAUDE.md의 handover 시험과 모의 데모, 작업 로그
