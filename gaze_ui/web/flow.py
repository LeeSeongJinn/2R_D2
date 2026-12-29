"""시선으로 물건을 고르고 '예'를 받아 로봇에 보내는 흐름 (상태 전환). 카메라·화면·모델을 import하지 않는다.

  대기(idle) --[시작]--> 맞추기(align) --> 선택(select) --3초 응시--> 확인(confirm) --예--> 실행(run) --> 완료(done) / 실패(fail) / 중지(stopped) --> 대기
                                            ^                         |
                                            +-------- 아니오, 무응답 ---+   (로봇에는 아무것도 보내지 않는다)
  맞추기: 시작할 때마다 책상 가운데 점(5번)을 보게 하고, 어긋난 각도(shift)를 그 뒤의 시선에 더한다. 사람이나 자세가 바뀌어도
          9점 보정을 다시 하지 않으려는 것 (gaze_real.recenter와 같은 계산). align=None이면 건너뛴다. 저장하지 않는다.
  음성 모드(mode="voice"): 맞추기와 시선 없이, 말한 이름의 물건을 고른다(ask_name). 확인부터는 같다. 얼굴 카메라가 없어도 된다.
  아니오: 고를 때 시선에 그다음으로 가까운 물건을 묻는다. 두 번 아니라고 하면 이름을 묻고 다시 고른다.
  따라가기: seen이 있으면 선택·확인 중에도 책상을 계속 다시 본 결과로 물건 자리를 바꾼다 (2026-12-28 사용자: 시작할 때 자리를 기억해 옮기면 못 따라간다).
          같은 이름의 가장 가까운 물건을 같은 것으로 보고 응시를 이어서 센다. 확인 중인 물건이 사라지거나 많이 옮겨지면 확인을 그만두고 다시 고른다.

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

IDLE, ALIGN, SELECT, CONFIRM, RUN, DONE, FAIL, STOPPED = "idle", "align", "select", "confirm", "run", "done", "fail", "stopped"
NAMES = {IDLE: "대기", ALIGN: "시선 맞추는 중", SELECT: "물건 고르는 중", CONFIRM: "확인 중", RUN: "로봇 실행 중", DONE: "완료", FAIL: "실패", STOPPED: "중지"}
ROBOT_WORDS = {"idle": "기다리는 중", "working": "가져오는 중", "handover": "건네주는 중", "returning": "돌아가는 중",
               "stopping": "멈추는 중", "stopped": "멈춤 (직원 확인 필요)", "error": "멈춤 (오류, 직원 확인 필요)"}

HOLD = 3.0              # 물건을 이만큼 보면 고른다 (초)
CONFIRM_HOLD = 2.0      # 예/아니오 카드를 이만큼 보면 답 (gaze_real.confirm과 같음)
LIMIT = 8.0             # 시선이 대상에서 이 각도(도) 안이면 그 대상을 보는 것 (gaze_real.LIMIT)
SELECT_TIMEOUT = 20.0   # 이만큼 아무것도 안 고르면 책상을 다시 찍는다
NEXT_LIMIT = 16.0       # "아니오"면 고를 때 시선에서 이 각도(도) 안의 다음 물건을 묻는다. 임시값
MAX_NO = 2              # 이만큼 "아니오"면 이름을 묻는다 (bedside_core/dialog/fsm.py와 같음)
CONFIRM_TIMEOUT = 20.0  # 이만큼 답이 없으면 취소 (무응답). 음성은 안내(약 6초)가 끝난 뒤부터 들어서 15에서 늘렸다
ALIGN_WAIT = 3.0        # 맞추기 안내를 듣고 눈을 옮기는 시간. 이동안의 시선은 쓰지 않는다. 아래 ALIGN_* 는 모두 임시값 (실제 얼굴로 확인 전)
ALIGN_HOLD = 2.0        # 가운데 점을 이만큼 가만히 봐야 맞춘다
ALIGN_STEADY = 3.0      # 그동안의 시선 90%가 가운데 값에서 이 각도(도) 안이어야 "가만히 본 것"
ALIGN_MAX = 8.0         # 이보다 크게 어긋나면 고치지 않는다 (딴 곳을 봤거나 웹캠·책상이 움직인 것)
ALIGN_TIMEOUT = 20.0    # 이만큼 못 맞추면 그만둔다
LOST_S = 2.0            # 카메라가 이만큼 끊기면 그만둔다
ROBOT_LOST_S = 3.0      # 실행 중 로봇 서버 응답이 이만큼 없으면 실패로 표시
POLL_S = 0.3            # 실행 중 로봇 상태를 묻는 간격 (로봇 서버의 끊김 감시 2초보다 짧게)
ANSWER_S = 1.8          # 대답(예/아니오)을 화면에 크게 보여 주는 시간
SHOW_S = 5.0            # 결과를 보여 준 뒤 대기로
MATCH_DEG = 20.0        # 다시 본 물건이 전 자리에서 이 각도(도) 안이고 이름이 같으면 같은 물건 (임시값)
GONE_S = 1.5            # 물건이 이만큼 안 보이면 없어진 것 (한두 장 못 찾은 것은 봐준다)
MOVED_DEG = 8.0         # 확인 중인 물건이 물을 때 자리에서 이 각도(도)보다 옮겨지면 다시 고른다 (= LIMIT)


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


class Align:
    """한 점(target)을 가만히 보는 동안의 시선으로 어긋난 각도를 잰다. step()은 맞춰지면 shift(좌우, 위아래 도), 아니면 None."""

    def __init__(self, target, now: float):
        self.target, self.begin = np.asarray(target, float), now + ALIGN_WAIT
        self.seen: deque = deque()
        self.far = None                                        # 가만히 봤지만 너무 멀 때 그 각도 (안내 글에 쓴다)

    def step(self, now: float, gaze: dict) -> np.ndarray | None:
        st, ang = gaze.get("state"), gaze.get("angle")
        if now < self.begin or st == "noface":
            self.seen.clear()
            return None
        if st != "ok" or ang is None:                          # 깜빡임: 짧으면 이어서 센다
            return None
        if self.seen and now - self.seen[-1][0] > 0.5:         # 오래 끊겼으면 처음부터
            self.seen.clear()
        self.seen.append((now, ang))
        while now - self.seen[0][0] > ALIGN_HOLD:
            self.seen.popleft()
        if now - self.seen[0][0] < ALIGN_HOLD * 0.9 or len(self.seen) < 8:
            return None
        a = np.array([x for _, x in self.seen], float)
        mid = np.median(a, axis=0)
        if np.percentile([apart(x, mid) for x in a], 90) > ALIGN_STEADY:
            return None
        off = apart(mid, self.target)
        self.far = off if off > ALIGN_MAX else None
        return None if self.far else self.target - mid

    def progress(self) -> float:
        return round(min((self.seen[-1][0] - self.seen[0][0]) / (ALIGN_HOLD * 0.9), 1.0), 3) if self.seen else 0.0


class Flow:
    def __init__(self, robot, look, confirm, say=lambda text: None, clock=time.monotonic, hold=HOLD, limit=LIMIT, align=None, seen=None):
        """robot: robot_link.RobotLink 또는 mock_robot.MockRobot (enabled, state, fetch, undo, stop).
        look(): 책상을 찍어 (물건 목록, 뺀 것, 오류 글). 물건은 {"label", "angle", "poly", ...}, 가운데 점을 가리면 "on_center". 오류가 있으면 물건을 쓰지 않는다.
        confirm: confirm.Confirm (지금은 GazeCards).
        align: 시작할 때 볼 책상 가운데 점의 각도 (좌우, 위아래 도). None이면 맞추기를 건너뛴다.
        seen(): 기다리지 않고 최근에 다시 본 책상 (물건 목록, 뺀 것, 오류 글, 찍은 때 clock 기준) 또는 None. 없으면 시작할 때 본 자리를 그대로 쓴다."""
        self.robot, self.look, self.confirm, self.say, self.clock, self.seen = robot, look, confirm, say, clock, seen
        self.looked, self.missing, self.asked_at = 0.0, [], None      # 마지막으로 쓴 다시 본 때, 물건마다 처음 안 보인 때(보이면 None), 물을 때 자리
        self.hold, self.limit = hold, limit
        self.align_at, self.align, self.shift = align, None, np.zeros(2)
        self.lock = threading.RLock()
        self.mode = "gaze"                                     # "gaze" 보고 고르기 / "voice" 말로 고르기. 진행 중이 아닐 때만 바꾼다
        self.state, self.message, self.items, self.skipped = IDLE, "시작 버튼을 누르세요", [], []
        self.queue, self.said_no = [], 0                      # "아니오"면 물어볼 다음 물건
        self.target, self.dwell, self.since, self.seq = None, None, clock(), 0
        self.robot_state, self.robot_seen, self.last_poll, self.sent = {}, clock(), 0.0, 0
        self.lost = {"face": None, "desk": None}
        self.history: deque = deque(maxlen=20)
        self.answer = None                                     # 마지막 대답 (예/아니오, 때). 화면에 잠깐 크게 띄운다

    # ───────── 밖에서 부르는 것 ─────────

    def start(self) -> tuple:
        """(됐는지, 이유)."""
        with self.lock:
            if self.state in (ALIGN, SELECT, CONFIRM, RUN):
                return False, "이미 진행 중이에요"
            if self.robot.enabled:
                d = self.robot.state()
                if not d.get("connected"):
                    return False, "로봇 서버에 연결이 안 돼요"
                if d.get("state") != "idle":
                    return False, f"로봇이 {ROBOT_WORDS.get(d.get('state'), d.get('state'))} 상태예요"
            now, self.shift = self.clock(), np.zeros(2)       # 지난번 사람의 값은 쓰지 않는다
            if self.align_at is None or self.mode == "voice":
                self._select(now)
            else:
                items, skipped, err = self.look()              # 맞추기 전에 책상을 한 번 봐서 가운데 점이 보이는지 확인
                hide = next((it for it in [*items, *skipped] if it.get("on_center")), None)
                if hide and not err:
                    self._set(IDLE, f"가운데 점이 {hide['label']}에 가려져 있어요. 옆으로 옮기고 다시 시작해 주세요")
                    self.say(self.message)
                    return False, self.message
                self.lost = {"face": None, "desk": None}
                self.items, self.skipped, self.target = [], [], None
                if err:
                    self._end(FAIL, err + ". 로봇에는 아무것도 보내지 않았어요")
                    return True, ""
                now = self.clock()
                self.align = Align(self.align_at, now)
                self._set(ALIGN, "시작할게요. 책상 가운데 점을 봐 주세요")
                self.say(self.message)
            return True, ""

    def undo(self, i: str) -> tuple:
        """마지막으로 건넨 물건을 원래 자리로. i: 버튼에 보이던 일의 id. (됐는지, 이유)."""
        with self.lock:
            if self.state in (ALIGN, SELECT, CONFIRM, RUN):
                return False, "진행 중에는 되돌릴 수 없어요"
            now, out = self.clock(), self.robot.undo(i)
            if not out.get("accepted"):
                return False, out.get("error") or "로봇이 받지 않았어요"
            self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": "되돌리기", "result": "예"})
            self.robot_seen, self.last_poll, self.robot_state = now, 0.0, {"state": "working"}
            self.target = None
            self._set(RUN, "원래 자리로 돌려놓을게요")
            self.say(self.message)
            return True, ""

    def stop(self, by: str = "버튼") -> dict:
        """멈춤은 잠금을 기다리지 않고 먼저 보낸다."""
        always = getattr(self.robot, "stop_always", False)
        out = self._robot_stop() if self.state == RUN or always else None
        with self.lock:
            if self.state == RUN:                            # 잠금을 기다리는 사이에 실행으로 넘어왔으면 여기서 보낸다
                out = out or self._robot_stop()
                self._end(STOPPED, f"중지했어요 ({by})" + ("" if out.get("ok") else " · 로봇에 멈춤을 못 보냈어요. 비상정지 버튼을 누르세요"))
            elif self.state in (ALIGN, SELECT, CONFIRM):
                self._set(IDLE, f"중지했어요 ({by}). " + ("로봇에도 멈춤을 보냈어요" if always else "로봇에는 아무것도 보내지 않았어요"))
            return {"ok": True, "state": self.state, "robot": out}

    def tick(self, gaze: dict, face_ok: bool, desk_ok: bool) -> None:
        """얼굴 카메라 한 장마다 (초당 약 10~30번) 부른다."""
        with self.lock:
            now = self.clock()
            if self.mode == "voice":                         # 시선을 쓰지 않는다: 얼굴 카메라가 없어도 되고, 눈으로는 고르지 않는다
                face_ok, gaze = True, {"state": "noface", "angle": None}
            if not face_ok:                                  # 끊긴 카메라의 마지막 시선으로 차오르지 않게
                gaze = {"state": "noface", "angle": None}
            if self.state in (ALIGN, SELECT, CONFIRM):
                why = self._cams(now, face_ok, desk_ok)
                if why:
                    return self._end(FAIL, why + ". 로봇에는 아무것도 보내지 않았어요")
            if self.state == ALIGN:
                return self._aligning(now, gaze)
            gaze = self.fixed(gaze)
            if self.state in (SELECT, CONFIRM) and self.seen and self._track(now):
                return
            if self.state == SELECT:
                got = self.dwell.step(now, gaze)
                if got is not None:
                    self.queue, self.said_no = self._others(got), 0
                    return self._pick(now, got)
                if now - self.since > SELECT_TIMEOUT:
                    if self.mode == "gaze":
                        self.say("다시 볼게요. 필요한 물건을 바라봐 주세요")
                    return self._select(now)
            elif self.state == CONFIRM:
                ans = self.confirm.step(now, gaze)
                if ans:
                    self.answer = ("예" if ans == "yes" else "아니오", now)
                if ans == "yes":
                    return self._send(now)
                if ans == "no" or now - self.since > CONFIRM_TIMEOUT:
                    self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": self.items[self.target]["label"],
                                             "result": "아니오" if ans == "no" else "무응답"})
                    self.said_no += ans == "no"
                    if self.mode == "voice":
                        self.said_no = 0
                        self.say("답이 없어 취소했어요" if ans != "no" else "알겠어요")
                        return self._select(now)
                    if ans == "no" and self.queue and self.said_no < MAX_NO:
                        return self._pick(now, self.queue.pop(0))
                    self.say("답이 없어 취소했어요" if ans != "no" else "알겠어요. 어느 것인지 이름을 말씀해 주세요" if self.said_no >= MAX_NO else "취소했어요")
                    return self._select(now)
            elif self.state == RUN:
                self._follow(now)
            elif self.state in (DONE, FAIL, STOPPED) and now - self.since > SHOW_S:
                self._set(IDLE, "시작 버튼을 누르세요")

    def ask_name(self, names: list, t0: float) -> None:
        """names(같은 물건의 이름들)를 말했다. t0: 말을 시작한 때 (clock 기준). 음성 모드이거나, 두 번 아니라고 해서 이름을 물은 뒤에만 고른다."""
        with self.lock:
            if self.state != SELECT or t0 < self.since or not (self.mode == "voice" or self.said_no >= MAX_NO):
                return
            got = [i for i, it in enumerate(self.items) if it["label"] in names]
            if len(got) != 1:
                self.since = self.clock()
                self.message = f"{names[0]} 물건이 " + ("책상에 안 보여요. 다른 것을 말씀해 주세요" if not got else "여러 개 보여요. 하나만 남기고 다시 말씀해 주세요")
                return self.say(self.message)
            self.queue, self.said_no = [], 0
            self._pick(self.clock(), got[0])

    def fixed(self, gaze: dict) -> dict:
        """시작할 때 맞춘 만큼 옮긴 시선."""
        ang = gaze.get("angle")
        return gaze if ang is None else {**gaze, "angle": [float(v) for v in np.asarray(ang, float) + self.shift]}

    def snapshot(self) -> dict:
        with self.lock:
            prog = []
            if self.state == SELECT and self.dwell:
                prog = self.dwell.progress()
            conf = self.confirm.progress() if self.state == CONFIRM else {}
            return {"mode": self.mode, "state": self.state, "name": NAMES[self.state], "message": self.message, "seq": self.seq,
                    "items": [{k: it[k] for k in ("label", "poly", "box") if k in it} for it in self.items],
                    "skipped": [{k: it[k] for k in ("label", "poly", "box", "why") if k in it} for it in self.skipped],
                    "target": self.target, "progress": prog, "confirm": conf,
                    "align": self.align.progress() if self.state == ALIGN and self.align else 0.0,
                    "shift": [round(float(v), 1) for v in self.shift],
                    "looking": self.dwell.cur if self.state == SELECT and self.dwell else None,
                    "answer": self.answer[0] if self.answer and self.clock() - self.answer[1] < ANSWER_S else "",
                    "robot": self.robot_state, "sent": self.sent, "history": list(self.history),
                    "elapsed": round(self.clock() - self.since, 1)}

    # ───────── 안에서만 ─────────

    def _track(self, now) -> bool:
        """다시 본 책상으로 물건 자리를 바꾼다. 확인을 그만두고 다시 고르게 했으면 True."""
        got = self.seen()
        if not got or got[3] <= self.looked:
            return False
        items, skipped, err, t = got
        self.looked = t
        if err:
            return False                                       # 카메라가 끊긴 것은 _cams가 본다
        new, used = [], set()
        for i, old in enumerate(self.items):                   # 전 물건마다 같은 이름의 가장 가까운 것
            near = sorted((apart(old["angle"], it["angle"]), j) for j, it in enumerate(items) if j not in used and it["label"] == old["label"])
            if near and near[0][0] <= MATCH_DEG:
                used.add(near[0][1])
                new.append((i, items[near[0][1]], None))
            elif t - (self.missing[i] or t) <= GONE_S:
                new.append((i, old, self.missing[i] or t))     # 한두 장 못 찾은 것: 전 자리 그대로
        if self.state == CONFIRM:
            mine = next((it for i, it, _ in new if i == self.target), None)
            why = (f"{self.items[self.target]['label']} 물건이 안 보여요" if mine is None
                   else f"{mine['label']} 물건이 옮겨졌어요" if apart(mine["angle"], self.asked_at) > MOVED_DEG else "")
            if why:
                self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": self.items[self.target]["label"], "result": "옮겨짐"})
                self.say(why + ". 다시 골라 주세요")
                self._select(now)
                return True
        score = {i: self.dwell.score[i] for i, _, _ in new} if self.dwell else {}
        keep = [i for i, _, _ in new]
        target = keep.index(self.target) if self.target in keep else None
        self.items = [it for _, it, _ in new] + [it for j, it in enumerate(items) if j not in used]
        self.missing = [ts for _, _, ts in new] + [None] * (len(self.items) - len(new))
        self.skipped, self.target = skipped, target
        if self.dwell:
            self.dwell.targets = [np.asarray(it["angle"], float) for it in self.items]
            self.dwell.score = np.array([score.get(i, 0.0) for i in keep] + [0.0] * (len(self.items) - len(keep)))
        self.queue = [keep.index(k) for k in self.queue if k in keep]
        return False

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

    def _aligning(self, now, gaze) -> None:
        got = self.align.step(now, gaze)
        if got is not None:
            self.shift = got
            print(f"시선 맞추기: 좌우 {got[0]:+.1f}도, 위아래 {got[1]:+.1f}도", flush=True)
            return self._select(now)
        if now - self.since > ALIGN_TIMEOUT:
            why = ("시선이 가운데 점에서 많이 벗어나 있어요. 웹캠이나 책상이 움직였는지 직원이 확인해 주세요" if self.align.far
                   else "시선을 맞추지 못했어요. 가운데 점을 보고 다시 시작해 주세요")
            self._end(FAIL, why + ". 로봇에는 아무것도 보내지 않았어요")

    def _select(self, now) -> None:
        items, skipped, err = self.look()
        self.lost = {"face": None, "desk": None}
        if err:
            return self._end(FAIL, err + ". 로봇에는 아무것도 보내지 않았어요")
        if not items:
            self.items, self.skipped = [], skipped
            return self._end(FAIL, "물건을 찾지 못했어요. 로봇에는 아무것도 보내지 않았어요")
        self.items, self.skipped, self.target = items, skipped, None
        self.missing, self.looked = [None] * len(items), now
        self.dwell = Dwell([i["angle"] for i in items], self.hold, self.limit, now)
        self._set(SELECT, "필요한 물건을 말씀해 주세요. 예를 들면, " + ((items[0].get("do") or {}).get("say") or items[0]["label"]) + " 줘" if self.mode == "voice" else "필요한 물건을 바라봐 주세요")
        self.say(self.message)

    def _others(self, i: int) -> list:
        """고를 때 본 방향에서 가까운 순서로 다른 물건들."""
        at = np.median([a for _, a in self.dwell.seen], axis=0) if self.dwell.seen else self.items[i]["angle"]
        far = sorted((apart(at, it["angle"]), k) for k, it in enumerate(self.items) if k != i)
        return [k for a, k in far if a <= NEXT_LIMIT]

    def _pick(self, now, i: int) -> None:
        self.target, self.asked_at = i, self.items[i]["angle"]
        self.confirm.begin(self.items[i], now)
        self._set(CONFIRM, f"{self._do('ask') or self.items[i]['label'] + ', 이걸 가져다드릴까요?'} {self.confirm.ask}")
        self.say(self.message)

    def _do(self, key: str) -> str:
        """고른 물건으로 할 일(actions.py)의 말. 가져다주는 물건이면 ""."""
        return (self.items[self.target].get("do") or {}).get(key, "") if self.target is not None and self.target < len(self.items) else ""

    def _send(self, now) -> None:
        """로봇에 보내는 유일한 곳. 확인 입력이 'yes'를 낸 바로 그때만 온다."""
        assert self.state == CONFIRM and self.target is not None
        it = self.items[self.target]
        self.sent += 1
        out = self.robot.fetch(self._do("send") or it["label"])
        self.history.appendleft({"t": time.strftime("%H:%M:%S"), "item": it["label"], "result": "예"})
        if not out.get("accepted"):
            return self._end(FAIL, out.get("error") or "로봇이 받지 않았어요")
        self.robot_seen, self.last_poll, self.robot_state = now, 0.0, {"state": "working"}
        self._set(RUN, self._do("go") or f"{it['label']}, 가져올게요")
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
            self.message = self._do("hand") or "살짝 위로 당기면 놓아요"
            self.say(self.message)
        elif st in ("working", "handover", "returning") and d.get("message"):
            self.message = d["message"]
        if st == "idle" and res == "handed":
            self._end(DONE, self._do("done") or "건네드렸어요")
        elif st == "idle" and res == "poured":
            self._end(DONE, self._do("done") or d.get("message") or "컵에 물을 따랐어요")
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
