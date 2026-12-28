"""로봇 서버 없이 화면 흐름을 시험하는 가짜 로봇. RobotLink와 같은 모양 (enabled, state, fetch, undo, stop, camera). 장비를 안 움직인다.

실제 순서(fetch_server.py)를 시간으로만 흉내 낸다: 가져오기 → 건네주기(당기기 기다림) → 돌아가기 → 기다림.
배운 모델이 없는 물건은 fetch_server.py처럼 거부한다. 진짜 팔 검사까지 보려면 fetch_server.py(모의)를 켜고 --robot으로 잇는다.
"""
from __future__ import annotations

import threading
import time

THINGS = ("휴지", "티슈", "곽티슈", "화장지")            # fetch_server.py act.yaml fetch.items 중 한글 이름
PHASES = (("working", 4.0, "(모의) 휴지 뽑는 중"), ("handover", 3.0, "(모의) 건네줄 곳에서 기다리는 중"),
          ("returning", 2.0, "(모의) 홈으로 돌아가는 중"))
POUR = (("working", 3.0, "(모의) 병을 잡는 중"), ("working", 4.0, "(모의) 컵에 물을 따르는 중"), ("working", 2.0, "(모의) 병을 제자리에 두는 중"))
FEED = (("working", 3.0, "(모의) 과자를 집는 중"), ("handover", 4.0, "(모의) 입 앞에서 기다리는 중"), ("returning", 2.0, "(모의) 홈으로 돌아가는 중"))
JOBS = {**{name: (PHASES, "handed", "(모의) 건네드렸어요") for name in THINGS},
        "물 따르기": (POUR, "poured", "(모의) 컵에 물을 따랐어요"), "과자": (FEED, "handed", "(모의) 과자를 드렸어요")}
ITEMS = tuple(JOBS)


class MockRobot:
    enabled = True
    url = "모의 (장비 안 움직임)"

    def __init__(self, speed: float = 1.0):
        self.speed, self.lock = speed, threading.Lock()
        self.d = {"state": "idle", "item": "", "message": "기다리는 중", "result": "", "seq": 0, "items": list(ITEMS), "mode": "mock"}
        self.stop_ev, self.fetches, self.stops = threading.Event(), [], 0

    def _set(self, **kw):
        with self.lock:
            self.d.update(kw)
            self.d["seq"] += 1

    def state(self) -> dict:
        with self.lock:
            return {**self.d, "connected": True}

    def camera(self):
        return None

    def fetch(self, item: str) -> dict:
        with self.lock:
            busy = self.d["state"] != "idle"
        if busy:
            return {"ok": False, "accepted": False, "error": "로봇이 기다리는 상태가 아니에요"}
        if item not in ITEMS:
            return {"ok": False, "accepted": False, "error": f"'{item}'은(는) 아직 가져올 수 없어요 (배운 모델이 없어요)"}
        self.fetches.append(item)
        self.stop_ev.clear()
        self._set(state="working", item=item, result="", message=JOBS[item][0][0][2])
        threading.Thread(target=self._run, args=JOBS[item], daemon=True).start()
        return {"ok": True, "accepted": True}

    def undo(self, i: str = "") -> dict:
        return {"ok": False, "accepted": False, "error": "되돌릴 것이 없어요"}         # 뽑은 휴지, 따른 물, 드신 과자는 되돌릴 수 없다

    def _run(self, phases, result, done) -> None:
        for st, s, msg in phases:
            self._set(state=st, message=msg)
            if self.stop_ev.wait(s / self.speed):
                self._set(state="stopped", result="stopped", message="(모의) 중지 버튼으로 멈췄어요")
                time.sleep(2.0 / self.speed)
                self._set(state="idle", result="recovered", message="(모의) 다시 고를 수 있어요")
                return
        self._set(state="idle", result=result, message=done)

    def stop(self) -> dict:
        self.stops += 1
        self.stop_ev.set()
        return {"ok": True}
