"""시선으로 물건을 고르고 '예'를 받아 로봇에 보내는 흐름 (상태 전환). 카메라·화면·모델을 import하지 않는다.

  대기(idle) --[시작]--> 선택(select) --3초 응시--> 확인(confirm) --예--> 실행(run) --> 완료(done) / 실패(fail) / 중지(stopped) --> 대기
                            ^                         |
                            +-------- 아니오, 무응답 ---+   (로봇에는 아무것도 보내지 않는다)
  아니오: 고를 때 시선에 그다음으로 가까운 물건을 묻는다. 두 번 아니라고 하면 이름을 묻고 다시 고른다.

지킬 것:
  - robot.fetch는 _send 한 곳에서만 부른다. _send는 확인 입력이 'yes'를 낸 바로 그때만 불린다.
  - [되돌리기]: 사람이 버튼을 누를 때만 robot.undo를 보낸다. 고르거나 실행하는 중에는 받지 않는다.
  - [중지]: 실행 중이면 robot.stop을 먼저 보내고(잠금을 기다리지 않음) 중지 상태로. 선택·확인 중이면 대기로 (보낸 것 없음).
  - 얼굴·책상 카메라가 끊기거나 물건이 없으면 선택·확인을 그만두고 실패로 (보낸 것 없음).
  - 실행 중에 로봇 서버와 연결이 끊기면 실패로 표시한다. 로봇 서버는 화면이 /state를 안 물으면 스스로 멈춘다 (fetch_server.py).
이 화면의 중지 버튼은 비상정지 버튼을 대신하지 않는다.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

IDLE, SELECT, CONFIRM, RUN, DONE, FAIL, STOPPED = "idle", "select", "confirm", "run", "done", "fail", "stopped"
NAMES = {IDLE: "대기", SELECT: "물건 고르는 중", CONFIRM: "확인 중", RUN: "로봇 실행 중", DONE: "완료", FAIL: "실패", STOPPED: "중지"}
ROBOT_WORDS = {"idle": "기다리는 중", "working": "가져오는 중", "handover": "건네주는 중", "returning": "돌아가는 중",
               "stopping": "멈추는 중", "stopped": "멈춤 (직원 확인 필요)", "error": "멈춤 (오류, 직원 확인 필요)"}

HOLD = 3.0              # 물건을 이만큼 보면 고른다 (초)
CONFIRM_HOLD = 2.0      # 예/아니오 카드를 이만큼 보면 답 (gaze_real.confirm과 같음)
LIMIT = 8.0             # 시선이 대상에서 이 각도(도) 안이면 그 대상을 보는 것 (gaze_real.LIMIT)
SELECT_TIMEOUT = 20.0   # 이만큼 아무것도 안 고르면 책상을 다시 찍는다
NEXT_LIMIT = 16.0       # "아니오"면 고를 때 시선에서 이 각도(도) 안의 다음 물건을 묻는다. 임시값
MAX_NO = 2              # 이만큼 "아니오"면 이름을 묻는다 (bedside_core/dialog/fsm.py와 같음)
CONFIRM_TIMEOUT = 15.0  # 이만큼 답이 없으면 취소 (무응답)
LOST_S = 2.0            # 카메라가 이만큼 끊기면 그만둔다
ROBOT_LOST_S = 3.0      # 실행 중 로봇 서버 응답이 이만큼 없으면 실패로 표시
POLL_S = 0.3            # 실행 중 로봇 상태를 묻는 간격 (로봇 서버의 끊김 감시 2초보다 짧게)
SHOW_S = 5.0            # 결과를 보여 준 뒤 대기로


def apart(a, b) -> float:
    """두 시선 방향 (좌우, 위아래 도) 사이의 각도. gaze_real.apart와 같다."""
    (y1, p1), (y2, p2) = np.radians(a), np.radians(b)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(y1 - y2)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


class Dwell:
    """대상들 중 hold초 동안 본 것을 고른다. 보면 차오르고, 딴 데 보면 줄어든다. 짧은 깜빡임(0.5초)은 봐준다 (gaze_real.dwell과 같은 규칙)."""

    def __init__(self, targets: list, hold: float, limit: float, now: float):
        self.targets, self.hold, self.limit = [np.asarray(t, float) for t in targets], hold, limit
        self.score, self.last, self.blink_from, self.cur = np.zeros(len(targets)), now, None, None
        self.seen: deque = deque()

    def step(self, now: float, gaze: dict) -> int | None:
        dt, self.last = min(max(now - self.last, 0.0), 0.2), now
        st, ang = gaze.get("state"), gaze.get("angle")
        self.blink_from = (self.blink_from or now) if st == "blink" else None
        self.cur = None
        if st == "ok" and ang is not None:
            self.seen.append((now, ang))
            while now - self.seen[0][0] > self.hold:
                self.seen.popleft()
            far = [apart(ang, t) for t in self.targets]
            if far and min(far) < self.limit:
                self.cur = int(np.argmin(far))
        if self.blink_from is None or now - self.blink_from > 0.5:
            for i in range(len(self.targets)):
                self.score[i] = max(0.0, self.score[i] + (dt if i == self.cur else -dt))
        if len(self.targets) and self.score.max() >= self.hold:
            return int(self.score.argmax())
        return None

    def progress(self) -> list:
        return [round(float(min(s / self.hold, 1.0)), 3) for s in self.score]


class Flow:
    def __init__(self, robot, look, confirm, say=lambda text: None, clock=time.monotonic, hold=HOLD, limit=LIMIT):
        """robot: robot_link.RobotLink 또는 mock_robot.MockRobot (enabled, state, fetch, undo, stop).
        look(): 책상을 찍어 (물건 목록, 뺀 것, 오류 글). 물건은 {"label", "angle", "poly", ...}. 오류가 있으면 물건을 쓰지 않는다.
        confirm: confirm.Confirm (지금은 GazeCards)."""
        self.robot, self.look, self.confirm, self.say, self.clock = robot, look, confirm, say, clock
        self.hold, self.limit = hold, limit
        self.lock = threading.RLock()
        self.state, self.message, self.items, self.skipped = IDLE, "시작 버튼을 누르세요", [], []
        self.queue, self.said_no = [], 0                      # "아니오"면 물어볼 다음 물건
        self.target, self.dwell, self.since, self.seq = None, None, clock(), 0
        self.robot_state, self.robot_seen, self.last_poll, self.sent = {}, clock(), 0.0, 0
        self.lost = {"face": None, "desk": None}
        self.history: deque = deque(maxlen=20)

    # ───────── 밖에서 부르는 것 ─────────

    def start(self) -> tuple:
        """(됐는지, 이유)."""
        with self.lock:
            if self.state in (SELECT, CONFIRM, RUN):
                return False, "이미 진행 중이에요"
            if self.robot.enabled:
                d = self.robot.state()
                if not d.get("connected"):
                    return False, "로봇 서버에 연결이 안 돼요"
                if d.get("state") != "idle":
                    return False, f"로봇이 {ROBOT_WORDS.get(d.get('state'), d.get('state'))} 상태예요"
            self._select(self.clock())
            return True, ""

    def undo(self, i: str) -> tuple:
        """마지막으로 건넨 물건을 원래 자리로. i: 버튼에 보이던 일의 id. (됐는지, 이유)."""
        with self.lock:
            if self.state in (SELECT, CONFIRM, RUN):
                return False, "진행 중에는 되돌릴 수 없어요"
            now, out = self.clock(), self.robot.undo(i)
            if not out.get("accepted"):
                return False, out.get("error") or "로봇이 받지 않았어요"
            self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": "되돌리기", "result": "예"})
            self.robot_seen, self.last_poll, self.robot_state = now, 0.0, {"state": "working"}
            self._set(RUN, "원래 자리로 돌려놓을게요")
            self.say(self.message)
            return True, ""

    def stop(self, by: str = "버튼") -> dict:
        """멈춤은 잠금을 기다리지 않고 먼저 보낸다."""
        out = self._robot_stop() if self.state == RUN else None
        with self.lock:
            if self.state == RUN:                            # 잠금을 기다리는 사이에 실행으로 넘어왔으면 여기서 보낸다
                out = out or self._robot_stop()
                self._end(STOPPED, f"중지했어요 ({by})" + ("" if out.get("ok") else " · 로봇에 멈춤을 못 보냈어요. 비상정지 버튼을 누르세요"))
            elif self.state in (SELECT, CONFIRM):
                self._set(IDLE, f"중지했어요 ({by}). 로봇에는 아무것도 보내지 않았어요")
            return {"ok": True, "state": self.state, "robot": out}

    def tick(self, gaze: dict, face_ok: bool, desk_ok: bool) -> None:
        """얼굴 카메라 한 장마다 (초당 약 10~30번) 부른다."""
        with self.lock:
            now = self.clock()
            if not face_ok:                                  # 끊긴 카메라의 마지막 시선으로 차오르지 않게
                gaze = {"state": "noface", "angle": None}
            if self.state in (SELECT, CONFIRM):
                why = self._cams(now, face_ok, desk_ok)
                if why:
                    return self._end(FAIL, why + ". 로봇에는 아무것도 보내지 않았어요")
            if self.state == SELECT:
                got = self.dwell.step(now, gaze)
                if got is not None:
                    self.queue, self.said_no = self._others(got), 0
                    return self._pick(now, got)
                if now - self.since > SELECT_TIMEOUT:
                    self.say("다시 볼게요. 필요한 물건을 바라봐 주세요")
                    return self._select(now)
            elif self.state == CONFIRM:
                ans = self.confirm.step(now, gaze)
                if ans == "yes":
                    return self._send(now)
                if ans == "no" or now - self.since > CONFIRM_TIMEOUT:
                    self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": self.items[self.target]["label"],
                                             "result": "아니오" if ans == "no" else "무응답"})
                    self.said_no += ans == "no"
                    if ans == "no" and self.queue and self.said_no < MAX_NO:
                        return self._pick(now, self.queue.pop(0))
                    self.say("답이 없어 취소했어요" if ans != "no" else "알겠어요. 어느 것인지 이름을 말씀해 주세요" if self.said_no >= MAX_NO else "취소했어요")
                    return self._select(now)
            elif self.state == RUN:
                self._follow(now)
            elif self.state in (DONE, FAIL, STOPPED) and now - self.since > SHOW_S:
                self._set(IDLE, "시작 버튼을 누르세요")

    def snapshot(self) -> dict:
        with self.lock:
            prog = []
            if self.state == SELECT and self.dwell:
                prog = self.dwell.progress()
            conf = self.confirm.progress() if self.state == CONFIRM else {}
            return {"state": self.state, "name": NAMES[self.state], "message": self.message, "seq": self.seq,
                    "items": [{k: it[k] for k in ("label", "poly", "box") if k in it} for it in self.items],
                    "skipped": [{k: it[k] for k in ("label", "poly", "box", "why") if k in it} for it in self.skipped],
                    "target": self.target, "progress": prog, "confirm": conf,
                    "looking": self.dwell.cur if self.state == SELECT and self.dwell else None,
                    "robot": self.robot_state, "sent": self.sent, "history": list(self.history),
                    "elapsed": round(self.clock() - self.since, 1)}

    # ───────── 안에서만 ─────────

    def _set(self, state: str, message: str) -> None:
        self.state, self.message, self.since, self.seq = state, message, self.clock(), self.seq + 1

    def _end(self, state: str, message: str) -> None:
        self._set(state, message)
        self.say(message)
        self.dwell = None

    def _cams(self, now, face_ok, desk_ok) -> str:
        for k, ok in (("face", face_ok), ("desk", desk_ok)):
            self.lost[k] = None if ok else (self.lost[k] or now)
            if self.lost[k] is not None and now - self.lost[k] > LOST_S:
                return "얼굴 카메라가 끊겼어요" if k == "face" else "책상 카메라가 끊겼어요"
        return ""

    def _select(self, now) -> None:
        items, skipped, err = self.look()
        self.lost = {"face": None, "desk": None}
        if err:
            return self._end(FAIL, err + ". 로봇에는 아무것도 보내지 않았어요")
        if not items:
            self.items, self.skipped = [], skipped
            return self._end(FAIL, "물건을 찾지 못했어요. 로봇에는 아무것도 보내지 않았어요")
        self.items, self.skipped, self.target = items, skipped, None
        self.dwell = Dwell([i["angle"] for i in items], self.hold, self.limit, now)
        self._set(SELECT, "필요한 물건을 바라봐 주세요")
        self.say(self.message)

    def _others(self, i: int) -> list:
        """고를 때 본 방향에서 가까운 순서로 다른 물건들."""
        at = np.median([a for _, a in self.dwell.seen], axis=0) if self.dwell.seen else self.items[i]["angle"]
        far = sorted((apart(at, it["angle"]), k) for k, it in enumerate(self.items) if k != i)
        return [k for a, k in far if a <= NEXT_LIMIT]

    def _pick(self, now, i: int) -> None:
        self.target = i
        self.confirm.begin(self.items[i], now)
        self._set(CONFIRM, f"{self.items[i]['label']}, 이걸 가져다드릴까요? 예 카드나 아니오 카드를 봐 주세요")
        self.say(self.message)

    def _send(self, now) -> None:
        """로봇에 보내는 유일한 곳. 확인 입력이 'yes'를 낸 바로 그때만 온다."""
        assert self.state == CONFIRM and self.target is not None
        it = self.items[self.target]
        self.sent += 1
        out = self.robot.fetch(it["label"])
        self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": it["label"], "result": "예"})
        if not out.get("accepted"):
            return self._end(FAIL, out.get("error") or "로봇이 받지 않았어요")
        self.robot_seen, self.last_poll, self.robot_state = now, 0.0, {"state": "working"}
        self._set(RUN, f"{it['label']}, 가져올게요")
        self.say(self.message)

    def _follow(self, now) -> None:
        if now - self.last_poll < POLL_S:
            return
        self.last_poll = now
        d = self.robot.state()
        if not d.get("connected"):
            if now - self.robot_seen > ROBOT_LOST_S:
                self._end(FAIL, "로봇 서버와 연결이 끊겼어요. 로봇은 스스로 멈춰요. 직원을 불러 주세요")
            return
        self.robot_seen = now
        old, self.robot_state = self.robot_state.get("state"), d
        st, res = d.get("state"), d.get("result")
        if st == "handover" and old != "handover":
            self.message = "살짝 위로 당기면 놓아요"
            self.say(self.message)
        elif st in ("working", "handover", "returning") and d.get("message"):
            self.message = d["message"]
        if st == "idle" and res == "handed":
            self._end(DONE, "건네드렸어요")
        elif st == "idle" and res in ("returned", "already"):
            self._end(DONE, d.get("message") or "제자리에 돌려놓았어요")
        elif st == "idle" and res in ("refused", "missed"):          # missed: 못 집고 빈손으로 돌아옴 (글에 직원을 부르라고 적혀 있다)
            self._end(FAIL, d.get("message") or "로봇이 출발하지 않았어요")
        elif st in ("stopped", "error") or (st == "idle" and res in ("stopped", "failed", "recovered")):
            self._end(STOPPED if st == "stopped" or res == "stopped" else FAIL, d.get("message") or "로봇이 멈췄어요")

    def _robot_stop(self) -> dict:
        """멈춤은 못 보내면 다시 보낸다."""
        d = {}
        for _ in range(3):
            d = self.robot.stop() or {}
            if d.get("ok", True) and "error" not in d:
                return {**d, "ok": True}
            time.sleep(0.1)
        return {**d, "ok": False}
