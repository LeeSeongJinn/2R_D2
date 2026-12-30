"""받은 ROS 값을 모아 환자 화면이 그릴 내용으로 바꾼다. ROS를 모른다.

화면 규칙 (docs/superpowers/specs/2026-12-24-patient-screen-design.md):
  - "듣고 있어요"·"멈춰"는 voice 생존 신호가 최신일 때만.
  - 호출은 NurseCall을 받은 뒤에만 "보냈어요"라고 한다.
  - manager나 robot 소식이 끊기면 연결 끊김으로 본다.
"""
from __future__ import annotations

import threading
import time

STEPS = ["알아듣기", "찾기", "확인", "안전 살피기", "잡기", "건네기"]
AT = {"find": 1, "confirm": 2, "safety": 3, "grasp": 4, "done": 6}
HAND_PHASES = ("이동", "놓기")
HOLDS = "쥐고 섬"                                   # 통합 프로그램이 [멈춤] 뒤 물건을 쥔 채 서 있다 (tools/integrated/voice.py HOLDS)
# 충전기 꽂기 (통합 프로그램만). 물건이 아니라 일이라서 단계와 말이 따로 있다. plug_check(옆 사람 확인)는 여러 번 나오므로 막대에 없다
PLUG_STEPS = ["알아듣기", "자리 보기", "잡기", "꽂기", "끝까지 누르기"]
PLUG_AT = {"find": 1, "grasp": 2, "plug": 3, "press": 4, "done": 5}
PLUG_SAYS = {"find": "충전기 자리를 보고 있어요", "plug_check": "옆 사람이 확인하고 있어요", "grasp": "충전기를 잡고 있어요",
             "plug": "충전기를 꽂고 있어요", "press": "충전기를 끝까지 누르고 있어요"}
NAMES = {"water": "물통", "cup": "컵", "airpods": "에어팟", "tissue": "휴지", "charger": "충전기", "snack": "과자"}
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
    def __init__(self, cfg: dict, items: dict, clock=time.monotonic, plug: bool = False):
        """items: label → 이름들. cfg: backend.yaml. plug: [충전기 꽂기] 칸을 보인다 (보기만. items에 없어 누를 수 없다)."""
        self.cfg, self.clock, self.lock = cfg, clock, threading.Lock()
        self.items = items
        self.tiles = [{"id": i, "name": NAMES.get(i, items[i][0])} for i in cfg["tiles"] if i in items]
        if plug:
            self.tiles.append({"id": "plug", "name": "충전기 꽂기"})
        self.plug_at = 1                            # 꽂기를 어디까지 했나 (PLUG_AT)
        self.task = {"request_id": "", "step": "", "result": "idle", "item": "", "reason": ""}
        self.task_at = self.changed_at = None
        self.robot = {"stopped": False, "needs_release": False, "phase": "", "reason": ""}
        self.robot_at = self.voice_at = self.call_at = None
        self.prompt = ""
        self.image, self.image_at = None, None      # 최신 카메라 화면 한 장. 메모리에만 둔다
        self.boxes: dict = {}                       # label → (x, y, w, h, 받은 시각). 화면에서 고를 곳

    def on_task(self, **task) -> None:
        with self.lock:
            if task["item"] == "plug":
                last = self.plug_at if task["request_id"] == self.task["request_id"] else 1
                self.plug_at = PLUG_AT.get(task["step"], last)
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

    def on_call(self) -> None:
        with self.lock:
            self.call_at = self.clock()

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
            plug = t["item"] == "plug"
            done, mark, screen, title, sub = 0, "", "idle", "무엇을 가져다 드릴까요?", "눌러서 고르거나 말씀하세요"
            if not manager or not robot:
                screen, title, sub = "offline", "화면 연결이 끊겼어요", "병상의 호출 버튼으로 간호사를 불러 주세요"
            elif stopped:
                screen, title, sub = "stopped", "로봇이 멈췄어요", "직원이 확인할 때까지 움직이지 않아요"
                why = next((said for key, said in STOP_WHY if key in self.robot["reason"]), "")
                if why:
                    sub = f"{why} · {sub}"
                if plug:
                    done, mark = self.plug_at, "fail"
                elif t["step"] in AT and t["step"] != "done":
                    done, mark = AT[t["step"]], "fail"
            elif plug and result == "running" and t["step"] in PLUG_SAYS:
                # 취소는 find에서만 통합 프로그램에 닿는다. 그 뒤(moving)에는 멈춤만 있다
                screen, title, done, mark = "busy" if t["step"] == "find" else "moving", PLUG_SAYS[t["step"]], self.plug_at, "now"
                sub = "잠시만 기다려 주세요" if t["step"] in ("find", "plug_check") else "손은 가만히 두세요"
            elif plug and result == "done":
                screen, title, sub, done = "done", "충전기를 꽂았어요", "더 필요한 것이 있으면 말씀하세요", len(PLUG_STEPS)
            elif plug and result in ("refused", "failed"):
                title = "지금은 충전기를 꽂을 수 없어요" if result == "refused" else "충전기를 꽂지 못했어요"
                screen, sub, done, mark = result, t["reason"], self.plug_at, "fail"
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
            return {"screen": screen, "held": held, "title": title, "sub": sub, "steps": PLUG_STEPS if plug else STEPS, "done": done, "mark": mark,
                    "show_steps": bool(done or mark), "tiles": self.tiles, "item": t["item"], "voice": voice,
                    "robot": robot, "called": called, "prompt": self.prompt if voice else "",
                    "camera": fresh(self.image_at),
                    "boxes": self._boxes(fresh) if screen in ("choose", "idle", "done") else []}
