"""과자 한 번 먹여 드리기: 홈에서 접시의 과자를 찾고 → 얼굴을 재고 → 과자를 위에서 쥐어 들고 → 손을 눕히며 올라와 한 번 더 재고 →
입 쪽으로 가며 손목 카메라로 입을 다시 재고 → 입 앞에 서서 사람이 물고 당기면 그리퍼를 열고 → 홈으로 간다. 안 물면 과자를 접시에 도로 세운다.
입 쪽으로 가는 동안 얼굴이 움직이거나, 너무 가까워지거나, 안 보이면 멈추고 온 길로 물러나 과자를 도로 세운다 (2026-12-28 사용자: 고정 카메라로는 머리가 안 보인다).

⚠ 실제 팔을 넘겨받으면 로봇과 그리퍼를 움직인다. 로봇 서버(tools/act/fetch_server.py)가 부른다. 두산 드라이버를 import하지 않는다.
로봇은 과자를 입에 넣지 않는다. 입 앞에 서 있으면 환자가 앞으로 와서 문다. 움직이는 입을 따라가지 않는다.
이동은 ActRun과 같은 검사(구간 전체의 길, 힘, 잰 손끝 속도, 정지, 사람 감시)를 받는다. 걸리면 고쳐 가지 않고 그 자리에 선다. 실물 미검증.
홈을 오가는 것은 처음과 끝 한 번씩이다 (2026-12-28 사용자: 쓸데없이 왔다갔다 하지 않기). 재는 자세에서 과자 위로 바로 내려가 쥔다.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

from bedside_core.safety import joint_path

from ..act_run import ActRun
from . import look, path
from .head import HeadWatch

ASK = "입으로 물고 살짝 당기세요"


class Halted(RuntimeError):
    """움직이다가 그 자리에 섬."""


def _plan(c: dict) -> tuple:
    """(재는 자세까지, 집는 길들, 든 뒤 올리는 길). 과자를 들 수 있는지부터 본다. 못 들면 사람 쪽으로 가지 않는다. 안 되면 NoWay."""
    to_look, legs = look.way(c), path.pick(c)
    lifted = path.rise(legs["up"][-1], c)                    # 든 뒤 손을 눕히며 재는 자리로
    why = path.bad(legs["up"][-1], {"rise": lifted}, c)
    if why:
        raise path.NoWay(why)
    return to_look, legs, lifted


class Feeder:
    def __init__(self, arm, c: dict, measure, heads=None, mock: bool = False, bite=None, find=None):
        """arm: ActArm 또는 MockJointArm. c: path.settings(). measure(): 지금 자세에서 잰 입 (bedside_perception.mouth.Mouth). 못 재면 NoWay.
        heads(): 고정 카메라가 본 머리 점들 (있으면 더 본다). 없어도 된다: 입 쪽으로 갈 때는 손목 카메라로 입을 다시 잰다 (feeding.yaml guard).
        bite(t): 기다리기 시작한 지 t초에 사람이 물고 당겼는지 (모의·시험). None이면 손목 힘 센서로 본다 (feeding.yaml pull).
        find(): 홈에서 찾은 과자 (x, y, 쥘 방향[도] 또는 None[, 찾은 접시 {at, radius, top}]). 못 찾으면 NoWay. None이면 접시 가운데에 있다고 본다 (모의만)."""
        self.arm, self.c, self.measure, self.heads, self.mock, self.bite, self.find = arm, c, measure, heads, mock, bite, find
        self.done: list = []             # 떠나온 길 [(이름, [출발 자세, 점들...])]. 비면 홈에서 움직이지 않은 것
        self.served = False              # 과자를 놓아 사람에게 건넸는지

    # ── 한 번 ──
    def run(self, watch, say, state, hold) -> tuple:
        """(결과, 글). handed: 건네고 홈에 옴. missed: 못 건네고(과자는 접시에) 홈에 옴. refused: 출발 안 함. halted·gone: 그 자리에 섬 (gone은 건넨 뒤)."""
        self.done, self.served = [], False
        try:
            return self._run(watch, say, state, hold)
        except path.NoWay as e:
            why = str(e)
        except Halted as e:
            return "gone" if self.served else "halted", str(e)
        if not self.done:
            return "refused", why
        try:                                                 # 움직이기는 했지만 건네기 전에 그만둠. 들고 있으면 쥐었던 자리에 도로 세운다
            self._back(watch)
        except Halted as e:
            return "halted", f"{why} / {e}"
        return "missed", why

    def _run(self, watch, say, state, hold) -> tuple:
        c, head = self.c, HeadWatch(self.c["head"]["moved"])
        if not (self.mock or c["approved"] is True):
            raise path.NoWay("먹여주기는 아직 승인 전이에요 (feeding.yaml approved)")
        if not self.mock and self.find is None:
            raise path.NoWay("과자를 찾을 카메라가 없어요")
        if not self._home() or self.arm.width() < c["gripper"]["open_min"]:
            raise path.NoWay("홈 자세가 아니거나 그리퍼가 닫혀 있어요. 로봇 터미널에서 확인해 주세요")
        if self.find is not None:                            # 홈에서 손목 카메라로 접시의 과자를 찾는다
            x, y, yaw, *found = self.find()
            if found and found[0] is not None:               # 함께 찾은 접시 {at, radius, top}. 그리퍼가 피할 곳과 과자 높이가 이것으로 정해진다
                c = {**c, "plate": {**c["plate"], **found[0]}}
            if np.hypot(x - c["plate"]["at"][0], y - c["plate"]["at"][1]) > c["snack"]["near"]:
                raise path.NoWay("과자가 접시 가운데에 없어요")
            for i, az in enumerate([None] if yaw is None else [yaw, yaw + 180.0]):   # 그리퍼는 앞뒤가 같아 반 바퀴 돌려 쥐어도 된다. 6번 관절 범위에 드는 쪽
                try:
                    to_look, legs, lifted = _plan(path.snack_settings(c, (x, y), az))
                    break
                except path.NoWay as e:
                    if yaw is None:
                        raise
                    if i == 1:                               # 2026-12-28 계산: 약 -30~-6도는 두 쪽 다 관절 범위 밖
                        raise path.NoWay(f"이 방향({yaw:.0f}도)으로 선 과자는 팔이 쥘 수 없어요. 과자를 조금 돌려 세워 주세요 ({e})") from e
            self.c = c = path.snack_settings(c, (x, y), az)
        else:
            to_look, legs, lifted = _plan(c)
        if watch():
            raise path.NoWay(watch())
        say("얼굴을 볼게요. 가만히 계세요")
        self._go("look", to_look, watch)
        m = self.measure()
        why = head.start(self.heads(), m.point) if self.heads else ""
        if why:
            raise path.NoWay(why)
        path.offer(m.point, m.facing, lifted[-1], c)         # 입 앞까지 갈 수 있는지 과자를 들기 전에 본다
        say(f"입을 찾았어요 ({', '.join(f'{v * 100:.0f}' for v in m.point)}cm)")

        say("과자를 가지러 가요")
        self._go("back", [*to_look[-2:0:-1], to_look[0]], watch)       # 홈에 들르지 않고 과자 위로 바로 내려간다
        self._go("down", legs["down"], watch)
        self.arm.close_gripper()
        low, high = c["snack"]["hold"]
        if self.arm.width() > high:
            self.arm.open_gripper()
            raise Halted("과자보다 큰 것이 잡혔어요. 그리퍼를 열고 섰어요")
        if self.arm.width() < low:
            raise path.NoWay("과자가 제자리에 없어요")
        self._go("up", legs["up"], watch)
        self._holding()
        self._go("rise", lifted, watch)
        self._holding()

        m = self.measure()                                   # 든 채로 한 번 더 잰다. 새로 잰 자리로 간다
        moved = head.moved(self.heads()) if self.heads else ""
        if moved:
            raise path.NoWay(f"{moved}. 다시 말씀해 주세요")
        out = path.offer(m.point, m.facing, self.arm.joints(), c)
        still = (lambda: watch() or head.moved(self.heads())) if self.heads else watch
        say("과자를 드릴게요")
        self._approach("carry", out["carry"], still, m.point)
        self._approach("near", out["near"], still, m.point, c["near_tip"])
        if out.get("turn"):                                      # 손목만 돌려 과자의 넓은 면을 가로로 (사용자 2026-12-28). 과자 끝은 제자리
            self._go("turn", out["turn"][-1:], still, joint=math.radians(c["stop"]["turn_speed_deg"]))      # 한 번에. 6번만 도니 이 속도로도 그리퍼 끝이 near 손끝 속도 안
        state("handover")
        hold.begin(feeding=True, settle=c["settle_s"])
        took = self._wait(watch, hold, say)
        state("returning")
        if not took:
            say("과자를 접시에 도로 둘게요")
            self._back(watch)
            return "missed", "안 드셔서 과자를 접시에 도로 두었어요"
        self.arm.open_gripper()
        self.served = True
        end = time.monotonic() + c["pull"]["after_open_s"]
        while time.monotonic() < end:
            self._stop_if(watch)
            time.sleep(c["loop"]["poll_s"])
        self._clear(watch, hold)
        say("홈으로 돌아갈게요")
        self._leave(watch)
        return "handed", "과자를 드리고 홈으로 왔어요"

    def _approach(self, name: str, points, watch, mouth, tip: float | None = None) -> None:
        """입 쪽으로 가는 길을 손끝 guard.step마다 끊어 가고, 설 때마다 손목 카메라로 입을 다시 잰다.
        입이 guard.moved보다 움직였거나, 과자 끝이 stop.gap보다 가깝거나, 얼굴이 안 보이면 NoWay: run이 온 길로 물러나 과자를 도로 세운다."""
        c, g, links = self.c, self.c["guard"], self.c["limits"]["links"]
        start, chunk, run = np.asarray(self.arm.joints(), float), [], 0.0
        last = joint_path.frame(start, links)[0]
        for q in points:
            p = joint_path.frame(q, links)[0]
            run, last = run + float(np.linalg.norm(p - last)), p
            chunk.append(q)
            if run >= g["step"] or q is points[-1]:
                self._go(name, chunk, watch, tip)
                self._holding()
                self._check_mouth(mouth)
                chunk, run = [], 0.0

    def _check_mouth(self, mouth) -> None:
        c, g = self.c, self.c["guard"]
        try:
            m = self.measure()
        except path.NoWay as e:
            if g["lost"]:
                raise path.NoWay(f"얼굴이 안 보여요 ({e}). 물러날게요") from e
            return
        if np.linalg.norm(np.asarray(m.point) - mouth) > g["moved"]:
            raise path.NoWay("움직이셨어요. 물러날게요. 다시 말씀해 주세요")
        tip = path.tips([self.arm.joints()], c)[0]
        if np.linalg.norm(tip - np.asarray(m.point)) < c["stop"]["gap"] - g["closer"]:
            raise path.NoWay("과자가 입에 너무 가까워요. 물러날게요")

    def _wait(self, watch, hold, say) -> bool:
        """사람이 물고 당기면 True. 다 드셨다(그만)고 하거나 wait_s가 지나면 False. 팔은 움직이지 않는다."""
        c, p = self.c, self.c["pull"]
        toward = joint_path.frame(self.arm.joints(), c["limits"]["links"])[1][:, 2]       # 과자가 향한 쪽 = 사람 쪽
        base, t0 = np.asarray(self.arm.force(), float), time.monotonic()                     # 알리기 전에 잰다 (give.py와 같은 이유)
        say(ASK)
        while time.monotonic() - t0 < c["wait_s"]:
            self._stop_if(watch)
            if hold.finished():
                return False
            if self.bite is not None:
                if self.bite(time.monotonic() - t0):
                    return True
            else:
                pull = float((np.asarray(self.arm.force(), float) - base) @ toward) * p["sign"]
                if not np.isfinite(pull):
                    self.arm.stop()
                    raise Halted("힘 센서 값이 이상해요")
                if pull >= p["n"]:
                    return True
            time.sleep(c["loop"]["poll_s"])
        return False

    def _clear(self, watch, hold) -> None:
        """놓은 뒤 사람이 비켜나야 물러난다. clear_s가 지나도 가까이 있으면 그 자리에 선다."""
        end, near = time.monotonic() + self.c["clear_s"], hold()
        while near:
            self._stop_if(watch)
            if time.monotonic() > end:
                self.arm.stop()
                raise Halted(f"{near}. 물러나지 않고 그 자리에 있어요")
            time.sleep(self.c["loop"]["poll_s"])
            near = hold()

    def _leave(self, watch) -> None:
        """건넨 뒤 홈으로: 입 앞에서 곧게 물러나고, 홈까지 곧장 갈 수 있으면 곧장 간다. 안 되면 온 길로 한 구간씩 (과자를 들지 않아 접시에 들르지 않아도 된다)."""
        while self.done and self.done[-1][0] in ("turn", "near"):      # 손목을 되돌리고, 입 앞에서 천천히 곧게 물러난다
            self._back(watch, legs=1)
        for _ in range(len(self.done)):
            now, home = np.asarray(self.arm.joints(), float), np.asarray(self.c["start_joints"], float)
            if not path.bad(now, {"back": [home]}, self.c):
                self._go("home", [home], watch)
                self.done.clear()
                break
            self._back(watch, legs=1)
        if not self._home():
            raise Halted("홈에 도착하지 못했어요")

    # ── 움직이기 ──
    def _home(self) -> bool:
        return bool(np.abs(self.arm.joints() - self.c["start_joints"]).max() <= self.c["loop"]["start_tol"])

    def _holding(self) -> None:
        low, high = self.c["snack"]["hold"]
        if not low <= self.arm.width() <= high:
            self.arm.stop()
            raise Halted("과자를 놓친 것 같아 멈췄어요. 과자를 확인해 주세요")

    def _stop_if(self, watch) -> None:
        why = watch()
        if why:
            self.arm.stop()
            raise Halted(why)

    def _move(self, points, watch, tip: float | None = None, joint: float | None = None) -> None:
        """검사한 길을 간다. 문제면 멈추고 Halted. tip: 이 구간만 더 느린 손끝 속도. joint: 이 구간만의 관절 속도 (손목만 돌릴 때)."""
        c, now = self.c, np.asarray(self.arm.joints(), float)
        if tip is not None or joint is not None:
            c = {**c, "speed": copy.deepcopy(c["speed"])}
        if tip is not None:
            for k in (c["speed"], c["speed"]["low"]):
                k["tip"] = min(k["tip"], tip)
        if joint is not None:
            c["speed"]["joint"] = joint
        run = ActRun(c, self.arm, None, None, watch)
        run.end, run.force0 = time.monotonic() + c["loop"]["max_s"], np.asarray(self.arm.force(), float)
        try:
            run._move(now, path.split(now, points, c))
        except BaseException as e:                           # 무엇이 잘못되든 먼저 멈춘다
            try:
                self.arm.stop()
            except Exception as bad:
                raise Halted(f"{e} / 정지를 확인하지 못했어요 ({bad}). 비상정지를 누르세요") from e
            if not isinstance(e, Exception):
                raise
            raise Halted(str(e) or type(e).__name__) from e

    def _go(self, name: str, points, watch, tip: float | None = None, joint: float | None = None) -> None:
        now = np.asarray(self.arm.joints(), float)
        self.done.append((name, [now, *path.split(now, points, self.c)]))      # 도중에 서도 온 길을 안다
        self._move(points, watch, tip, joint)

    def _back(self, watch, ask=None, legs: int | None = None) -> None:
        """온 길을 거꾸로 홈까지 (legs를 주면 그만큼의 길만). 과자를 들고 있으면 쥐었던 자리에 도로 꽂는다.
        ask: 멈춘 뒤 사람이 확인하며 돌아올 때, 그리퍼를 열어도 되는지 묻는 함수."""
        left = len(self.done) if legs is None else min(legs, len(self.done))
        while left:
            left -= 1
            name, points = self.done[-1]
            fine = joint_path.split(points[0], points[1:], 0.02)
            off = np.abs(fine - self.arm.joints()).max(1)
            if off.min() > self.c["strayed"]:
                raise Halted("팔이 온 길 위에 있지 않아요. 펜던트로 홈에 옮겨 주세요")
            if name == "down" and self.arm.width() < self.c["gripper"]["open_min"]:
                if ask and not ask("그리퍼를 엽니다. 과자가 접시에 서 있거나 손으로 받치고 있나요?"):
                    raise Halted("그리퍼를 열지 않았어요")
                self.arm.open_gripper()
                if self.arm.width() < self.c["gripper"]["open_min"]:
                    raise Halted("그리퍼가 열리지 않았어요. 그 자리에 있어요")
            back = list(fine[:int(off.argmin())][::-1])
            if back:
                self._move(back, watch, self.c["near_tip"] if name in ("near", "down") else None)
            self.done.pop()
        if legs is None and not self._home():
            raise Halted("홈에 도착하지 못했어요")

    # ── 멈춘 뒤 ──
    def recover(self, ask, watch) -> bool:
        """사람이 확인한 뒤 온 길로 돌아간다. 들고 있던 과자는 쥐었던 자리(접시)에서만 놓는다."""
        if not ask("비상정지 옆에 있고 로봇 근처에 아무도 없습니까? 온 길로 돌아갑니다"):
            return False
        try:
            self._back(watch, ask)
        except Halted as e:
            print("돌아가지 못함:", e, flush=True)
            return False
        return True
