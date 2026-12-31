"""받은 ROS 값을 모아 환자 화면이 그릴 내용으로 바꾼다. ROS를 모른다.

화면 규칙 (docs/superpowers/specs/2026-12-24-patient-screen-design.md):
  - "듣고 있어요"·"멈춰"는 voice 생존 신호가 최신일 때만.
  - 호출은 NurseCall을 받은 뒤에만 "보냈어요"라고 한다.
  - manager나 robot 소식이 끊기면 연결 끊김으로 본다.
"""
from __future__ import annotations

import threading
import time
import uuid

STEPS = ["알아듣기", "찾기", "확인", "안전 살피기", "잡기", "건네기"]
AT = {"find": 1, "confirm": 2, "safety": 3, "grasp": 4, "done": 6}
HAND_PHASES = ("이동", "놓기")
WATCH_S = 10.0       # 알림 화면이 이만큼 안에 물었으면 받는 사람이 있다고 본다 (뒤에 둔 탭은 늦게 묻는다)
CALLS_MAX = 50
HOLDS = "쥐고 섬"                                   # 통합 프로그램이 [멈춤] 뒤 물건을 쥔 채 서 있다 (tools/integrated/voice.py HOLDS)
# 통합 프로그램만의 일. 물건을 가져다주는 것이 아니라서 단계와 말이 따로 있다. checks(옆 사람 확인)는 여러 번 나오므로 막대에 없다
JOBS = {
    "plug": {"tile": "충전기 꽂기", "word": "충전기 꽂아", "steps": ["알아듣기", "자리 보기", "잡기", "꽂기", "끝까지 누르기"],
             "at": {"find": 1, "grasp": 2, "plug": 3, "press": 4, "done": 5},
             "says": {"find": "충전기 자리를 보고 있어요", "plug_check": "옆 사람이 확인하고 있어요", "grasp": "충전기를 잡고 있어요",
                      "plug": "충전기를 꽂고 있어요", "press": "충전기를 끝까지 누르고 있어요"},
             "done": "충전기를 꽂았어요", "refused": "지금은 충전기를 꽂을 수 없어요", "failed": "충전기를 꽂지 못했어요"},
    "feed": {"tile": "간식", "word": "과자", "card": "snack", "steps": ["알아듣기", "확인", "집기", "얼굴 보기", "먹기"],
             "at": {"find": 1, "pick": 2, "face": 3, "eat": 4, "done": 5},
             "says": {"find": "책상을 보고 있어요", "feed_check": "옆 사람이 확인하고 있어요", "pick": "과자를 집고 있어요", "face": "얼굴을 보며 가고 있어요",
                      "eat": "과자를 드세요", "back": "로봇이 물러나고 있어요", "back_check": "옆 사람이 확인하면 물러나요"},
             "done": "맛있게 드세요", "refused": "지금은 과자를 드릴 수 없어요", "failed": "과자를 드리지 못했어요"},
}
CHECKS = ("plug_check", "feed_check", "back_check")     # 이 단계의 이유 칸은 "번호\n질문"이다 (tools/integrated/voice.py confirm)


def question(task: dict) -> dict | None:
    """옆 사람에게 묻고 있는 것 {id, text}. 없으면 None."""
    n, _, text = task["reason"].partition("\n")
    return {"id": int(n), "text": text} if task["result"] == "running" and task["step"] in CHECKS and n.isdigit() and text else None


NAMES = {"water": "물통", "cup": "컵", "tissue": "휴지", "charger": "충전기", "snack": "간식"}
ENDED = ("done", "refused", "failed", "cancelled", "not_found", "no_answer")


def josa(word: str, with_final: str, without: str) -> str:
    last = ord(word[-1]) - 0xAC00 if word else -1
    return word + (with_final if 0 <= last < 11172 and last % 28 else without)


# robot의 정지 이유(일부) → 화면 말. 앞의 것이 먼저. 모르는 이유(오류 원문 등)는 보이지 않는다
STOP_WHY = (("긴급", "긴급 호출로 멈췄어요"), ("화면 정지", "화면에서 멈춤을 눌렀어요"),
            ("음성 정지", "멈춰 달라고 하셔서 섰어요"), ("voice 생존", "마이크 신호가 끊겼어요"),
            ("사람 감시", "사람 감시가 끊겼어요"), ("gaze 생존", "사람 감시가 끊겼어요"),
            ("가까이에 사람", "가까이에 사람이 있어요"))


class State:
    def __init__(self, cfg: dict, items: dict, clock=time.monotonic, plug: bool = False, feed: bool = False):
        """items: label → 이름들. cfg: backend.yaml. plug, feed: [충전기 꽂기], [과자] 칸을 보인다. 눈으로는 책상의 멀티탭(꽂기)이나 과자를 본다 (통합 프로그램의 화면에서만)."""
        self.cfg, self.clock, self.lock = cfg, clock, threading.Lock()
        self.items = items
        twin = {k for k, on in (("snack", feed), ("charger", plug)) if on}      # 같은 물건의 칸이 둘이 되지 않게. 충전기는 꽂기만 보인다 (2026-12-31 사용자)
        self.tiles = [{"id": i, "name": NAMES.get(i, items[i][0])} for i in cfg["tiles"] if i in items and i not in twin]
        self.jobs = [k for k, on in (("plug", plug), ("feed", feed)) if on]
        self.tiles += [{"id": k, "name": JOBS[k]["tile"], "card": JOBS[k].get("card", k)} for k in self.jobs]      # card: 줄 수 없는 이유를 찾을 물건 이름
        self.picks = {**items, **{k: (JOBS[k]["word"],) for k in self.jobs}}      # 누를 수 있는 것 → 이름들
        self.job_at = 1                             # 그 일을 어디까지 했나 (JOBS의 at)
        self.task = {"request_id": "", "step": "", "result": "idle", "item": "", "reason": ""}
        self.task_at = self.changed_at = None
        self.robot = {"stopped": False, "needs_release": False, "phase": "", "reason": ""}
        self.robot_at = self.voice_at = self.call_at = None
        self.prompt = ""
        self.calls: dict = {}                       # call_id → 호출. 메모리에만 둔다 (환자가 한 말은 받지 않는다)
        self.watch_at = None                        # 소리를 켠 간호사 알림 화면이 마지막으로 물은 때
        self.image, self.image_at = None, None      # 최신 카메라 화면 한 장. 메모리에만 둔다
        self.boxes: dict = {}                       # label → (x, y, w, h, 받은 시각). 화면에서 고를 곳

    def on_task(self, **task) -> None:
        with self.lock:
            if task["item"] in JOBS:
                last = self.job_at if task["request_id"] == self.task["request_id"] else 1
                self.job_at = JOBS[task["item"]]["at"].get(task["step"], last)
            key = lambda t: (t["request_id"], t["step"], t["result"])
            if key(task) != key(self.task):
                self.changed_at = self.clock()
                if task["result"] == "idle":
                    self.prompt = ""
            self.task, self.task_at = task, self.clock()

    def on_robot(self, stopped: bool, needs_release: bool, phase: str, reason: str = "") -> None:
        with self.lock:
            self.robot = {"stopped": stopped, "needs_release": needs_release, "phase": phase, "reason": reason}
            self.robot_at = self.clock()

    def on_voice(self) -> None:
        with self.lock:
            self.voice_at = self.clock()

    def on_prompt(self, text: str) -> None:
        with self.lock:
            self.prompt = text

    def on_call(self, call_id: str = "", reason: str = "", urgent: bool = False, sent: float = 0.0) -> None:
        """sent: 보낸 시각(벽시계 초). 0이면 방금. 다시 온 지난 호출은 환자 화면에 '보냈어요'를 띄우지 않는다."""
        with self.lock:
            sent = sent or time.time()
            if time.time() - sent <= self.cfg["call_show_s"]:
                self.call_at = self.clock()
            key = call_id or uuid.uuid4().hex
            if key not in self.calls:               # 긴급은 두 번 온다. 확인한 것은 되살리지 않는다
                self.calls[key] = {"id": key, "reason": reason, "urgent": urgent, "at": time.strftime("%H:%M:%S", time.localtime(sent)), "acked": False}
                while len(self.calls) > CALLS_MAX:
                    self.calls.pop(next(iter(self.calls)))

    def nurse_poll(self, sound: bool) -> dict:
        """간호사 알림 화면이 읽는다. 긴급이 먼저, 그다음 온 순서."""
        with self.lock:
            now = self.clock()
            if sound:
                self.watch_at = now
            waiting = [c for c in self.calls.values() if not c["acked"]]
            alive = all(at is not None and now - at <= self.cfg["fresh_s"] for at in (self.task_at, self.robot_at))
            return {"calls": [{k: v for k, v in c.items() if k != "acked"} for c in sorted(waiting, key=lambda c: not c["urgent"])], "alive": alive}

    def ack(self, call_id: str) -> bool:
        with self.lock:
            call = self.calls.get(call_id)
            if call is None or call["acked"]:
                return False
            call["acked"] = True
            return True

    def on_frame(self, jpeg: bytes) -> None:
        with self.lock:
            self.image, self.image_at = jpeg, self.clock()

    def on_boxes(self, boxes: list) -> None:
        """boxes: (label, x, y, w, h). 같은 물건이 둘이면 큰 것 하나만 (이름으로 고르므로 둘을 가릴 수 없다).
        한 번 놓친 것은 fresh_s 동안 남긴다."""
        with self.lock:
            now, got = self.clock(), {}
            for label, *box in boxes:
                if label in self.items and (label not in got or box[2] * box[3] > got[label][2] * got[label][3]):
                    got[label] = box
            self.boxes.update({k: (*v, now) for k, v in got.items()})

    def _boxes(self, fresh) -> list:
        if not fresh(self.image_at):
            return []
        return [{"id": k, "name": NAMES.get(k, self.items[k][0]), "x": round(x, 3), "y": round(y, 3), "w": round(w, 3), "h": round(h, 3)}
                for k, (x, y, w, h, at) in sorted(self.boxes.items()) if fresh(at)]

    def frame(self):
        """fresh_s 안에 받은 화면. 없으면 None."""
        with self.lock:
            fresh = self.image_at is not None and self.clock() - self.image_at <= self.cfg["fresh_s"]
            return self.image if fresh else None

    def resting(self) -> bool:
        """로봇이 쉬고 있나 (환자를 바꿔도 되는 때). manager와 robot이 둘 다 꺼져 있어도 된다. 하나만 끊겼으면 모르는 것이라 안 된다."""
        with self.lock:
            now = self.clock()
            alive = [at is not None and now - at <= self.cfg["fresh_s"] for at in (self.task_at, self.robot_at)]
            busy = bool(self.robot["phase"]) or self.task["result"] == "running"
        return not any(alive) or all(alive) and not busy and self.view()["screen"] in ("idle", "done", "refused", "failed")

    def view(self) -> dict:
        with self.lock:
            now, c = self.clock(), self.cfg
            fresh = lambda at, s=c["fresh_s"]: at is not None and now - at <= s
            manager, robot, voice = fresh(self.task_at), fresh(self.robot_at), fresh(self.voice_at)
            called = fresh(self.call_at, c["call_show_s"])
            t, result = self.task, self.task["result"]
            if result in ENDED and not fresh(self.changed_at, c["result_show_s"]):
                result = "idle"
            name = NAMES.get(t["item"], "물건")
            stopped = self.robot["stopped"] or self.robot["needs_release"] or result == "stopped"
            job = JOBS.get(t["item"])
            done, mark, screen, title, sub = 0, "", "idle", "무엇을 가져다 드릴까요?", "눌러서 고르거나 말씀하세요"
            if not manager or not robot:
                screen, title, sub = "offline", "화면 연결이 끊겼어요", "병상의 호출 버튼으로 간호사를 불러 주세요"
            elif stopped:
                screen, title, sub = "stopped", "로봇이 멈췄어요", "직원이 확인할 때까지 움직이지 않아요"
                why = next((said for key, said in STOP_WHY if key in self.robot["reason"]), "")
                if why:
                    sub = f"{why} · {sub}"
                if job:
                    done, mark = self.job_at, "fail"
                elif t["step"] in AT and t["step"] != "done":
                    done, mark = AT[t["step"]], "fail"
            elif job and result == "running" and t["step"] in job["says"]:
                # 취소는 find에서만 통합 프로그램에 닿는다. 그 뒤(moving)에는 멈춤만 있다
                screen, title, done, mark = {"find": "busy", "eat": "eating"}.get(t["step"], "moving"), job["says"][t["step"]], self.job_at, "now"
                sub = "잠시만 기다려 주세요" if t["step"] in ("find", *CHECKS) else "입으로 물고 살짝 당기세요" if t["step"] == "eat" else "가만히 계세요" if t["item"] == "feed" else "손은 가만히 두세요"
            elif job and result == "done":
                screen, title, sub, done = "done", job["done"], "더 필요한 것이 있으면 말씀하세요", len(job["steps"])
            elif job and result in ("refused", "failed"):
                screen, title, sub, done, mark = result, job[result], t["reason"], self.job_at, "fail"
            elif result == "running" and t["step"] == "choose":
                screen, title, sub, done, mark = "choose", "어느 것을 드릴까요?", "누르거나 이름을 말씀하세요", 1, "now"
            elif result == "running" and t["step"] == "find":
                screen, title, sub, done, mark = "busy", josa(name, "을", "를") + " 찾고 있어요", "잠시만 기다려 주세요", 1, "now"
            elif result == "running" and t["step"] == "confirm":
                screen, title, sub, done, mark = "confirm", josa(name, "을", "를") + " 드릴까요?", "“응” 또는 “아니”라고 말하거나 누르세요", 2, "now"
            elif result == "running" and t["step"] == "grasp":
                done, mark = (5 if self.robot["phase"] in HAND_PHASES else 4), "now"
                screen, title, sub = "moving", josa(name, "을", "를") + " 가져가고 있어요", "손은 가만히 두세요"
            elif result == "done":
                screen, title, sub, done = "done", josa(name, "을", "를") + " 가져다 드렸어요", "더 필요한 것이 있으면 말씀하세요", 6
            elif result == "refused":
                screen, title, sub, done, mark = "refused", "지금은 드릴 수 없어요", t["reason"], 3, "fail"
            elif result == "failed":
                screen, title, sub, done, mark = "failed", "가져다 드리지 못했어요", t["reason"], 4, "fail"
            elif result == "not_found":
                screen, title, sub, done, mark = "failed", josa(name, "이", "가") + " 안 보여요", "다시 말씀해 주세요", 1, "fail"
            elif result == "cancelled":
                title, sub = "멈추고 취소했어요" if t["reason"] == "화면 정지" else "취소했어요", "무엇을 드릴지 다시 고르세요"
            elif result == "no_answer":
                title, sub = "대답이 없어서 취소했어요", "필요하면 다시 고르세요"
            held = screen == "idle" and self.robot["phase"] == HOLDS
            if held:
                title, sub = "로봇이 물건을 쥐고 있어요", "쥔 것을 손으로 받친 뒤 [놓기]를 누르세요"
            return {"screen": screen, "held": held, "title": title, "sub": sub, "steps": job["steps"] if job else STEPS, "ask": question(t) if screen == "moving" else None, "done": done, "mark": mark,
                    "show_steps": bool(done or mark), "tiles": self.tiles, "restore": bool(self.jobs), "item": t["item"], "voice": voice,
                    "robot": robot, "called": called, "nurse_watching": fresh(self.watch_at, WATCH_S), "prompt": self.prompt if voice else "",
                    "camera": fresh(self.image_at),
                    "boxes": self._boxes(fresh) if screen in ("choose", "idle", "done") else []}
