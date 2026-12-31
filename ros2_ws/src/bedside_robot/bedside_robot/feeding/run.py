"""과자 한 번 먹여 드리기: 접시의 과자를 찾고 → 위에서 쥐어 들고 → 손을 눕히며 올라와 얼굴을 재고 →
입 쪽으로 가며 손목 카메라로 입을 계속 재고 → 입 앞에 서서 사람이 물고 당기면 그리퍼를 열고 → 홈으로 간다. 안 물면 과자를 접시에 도로 세운다.
입 쪽으로 가는 동안 얼굴이 움직이거나, 너무 가까워지거나, 안 보이면 멈추고 온 길로 물러나 과자를 도로 세운다 (2026-12-28 사용자: 고정 카메라로는 머리가 안 보인다).

⚠ 실제 팔을 넘겨받으면 로봇과 그리퍼를 움직인다. 로봇 서버(tools/act/fetch_server.py)가 부른다. 두산 드라이버를 import하지 않는다.
로봇은 과자를 입에 넣지 않는다. 입 앞에 서 있으면 환자가 앞으로 와서 문다. 움직이는 입을 따라가지 않는다.
이동은 ActRun과 같은 검사(구간 전체의 길, 힘, 잰 손끝 속도, 정지, 사람 감시)를 받는다. 걸리면 고쳐 가지 않고 그 자리에 선다. 실물 미검증.
홈을 오가는 것은 처음과 끝 한 번씩이다 (2026-12-28 사용자: 쓸데없이 왔다갔다 하지 않기). 과자를 먼저 쥐고 얼굴을 본다.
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
    """(집는 길들, 든 뒤 재는 자리로 올리는 길). 안 되면 NoWay."""
    legs = path.pick(c)
    lifted = path.rise(legs["up"][-1], c)                    # 든 뒤 손을 눕히며 재는 자리로
    why = path.bad(legs["up"][-1], {"rise": lifted}, c)
    if why:
        raise path.NoWay(why)
    return legs, lifted


class _Rebase:
    """힘의 기준을 손끝 step마다 새로 잡는 팔. 전에는 step마다 서서 새로 출발했으므로 그때마다 기준이 새로 잡혔다.
    이어서 갈 때도 같은 만큼만 보게 한다 (자세가 바뀌며 천천히 변하는 값에 헛멈추지 않게. 한계 값은 그대로)."""

    def __init__(self, arm, links, step: float, times: float = math.inf):
        """times: 기준을 새로 잡는 횟수."""
        self._arm, self._links, self._step, self._left, self._first = arm, links, step, times, None

    def __getattr__(self, name):
        return getattr(self._arm, name)

    def force(self):
        raw, tip = np.asarray(self._arm.force(), float), joint_path.frame(self._arm.joints(), self._links)[0]
        if self._first is None:
            self._first, self._base, self._at = raw, raw, tip
        elif self._left > 0 and np.linalg.norm(tip - self._at) >= self._step:
            self._base, self._at, self._left = raw, tip, self._left - 1
        return self._first + (raw - self._base)


class Feeder:
    def __init__(self, arm, c: dict, measure, heads=None, mock: bool = False, bite=None, find=None, scan: bool = False, follow=None):
        """arm: ActArm 또는 MockJointArm. c: path.settings(). measure(): 지금 자세에서 잰 입 (bedside_perception.mouth.Mouth). 못 재면 NoWay.
        heads(): 고정 카메라가 본 머리 점들 (있으면 더 본다). 없어도 된다: 입 쪽으로 갈 때는 손목 카메라로 입을 다시 잰다 (feeding.yaml guard).
        bite(t): 기다리기 시작한 지 t초에 사람이 물고 당겼는지 (모의·시험). None이면 손목 힘 센서로 본다 (feeding.yaml pull).
        find(): 홈에서 찾은 과자 (x, y, 쥘 방향[도] 또는 None[, 찾은 접시 {at, radius, top}]). 못 찾으면 NoWay. None이면 접시 가운데에 있다고 본다 (모의만)."""
        self.arm, self.c, self.measure, self.heads, self.mock, self.bite, self.find = arm, c, measure, heads, mock, bite, find
        self.follow, self.rebase = follow, None             # follow: 움직이면서 입을 재는 것 (follow.py). 없으면 guard.step마다 서서 잰다
        self.scan = scan                                     # True면 홈이 아니라 과자 위(feeding.yaml scan)로 가서 find()하고, 홈에 들르지 않고 거기서 바로 이어 간다 (2026-12-28 사용자: 홈에서는 조금만 움직여도 못 찾는다, 홈에 안 들르게)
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

    def way(self) -> list:
        """홈 → 스캔 자리의 관절 점. 갈 수 없으면 NoWay."""
        c, s, why = self.c, self.c["scan"], "스캔 자리에 팔이 닿지 않아요"
        for seed in path._seeds(c["start_joints"]):
            q = joint_path.reach(seed, np.array(s["at"], float), path.hand(np.radians(s["az_deg"]), 0.0), c["limits"]["links"])
            if q is not None:
                why = path.bad(c["start_joints"], {"look": [q]}, c)
                if not why:
                    return [q]
        raise path.NoWay(why)

    def _find_person(self, start, c: dict, watch, say, holding: bool = False) -> tuple:
        """입을 재고, 거기까지 갈 수 있으면 (잰 입, 가는 길). 못 가는 자리면 팔을 세워 둔 채 어디로 옮길지 알리고 다시 잰다. find.wait_s가 지나면 NoWay.
        start: 과자를 들고 떠날 자세."""
        end, told = time.monotonic() + c["find"]["wait_s"], -math.inf
        while True:
            try:
                m = self.measure()
            except path.NoWay as e:
                why = tell = f"{e}"
            else:
                try:
                    return m, path.offer(m.point, m.facing, start, c)
                except path.NoWay as e:
                    why = str(e)
                    tell = path.advice(m.point, c) or why
            self._stop_if(watch)
            if holding:
                self._holding()
            if time.monotonic() >= end:
                raise path.NoWay(why)
            if time.monotonic() - told >= c["find"]["tell_s"]:
                say(tell)
                told = time.monotonic()
            time.sleep(c["loop"]["poll_s"])

    def _seen(self, early, c: dict):
        """올라오면서 이미 잰 입과 거기까지 가는 길. 덜 쟀거나 갈 수 없으면 None: 서서 다시 잰다."""
        m = early.settled(c["guard"]["fresh_s"]) if early else None
        try:
            return m and (m, path.offer(m.point, m.facing, self.arm.joints(), c))
        except path.NoWay:
            return None

    def _look_down(self, watch) -> tuple:
        """과자 위로 가서 잰 find()의 답. 그 자리에 서 있다. 못 찾으면 NoWay (run이 홈으로 돌려보낸다)."""
        self._go("scan", self.way(), watch)
        time.sleep(self.c["scan"]["settle_s"])
        self._stop_if(watch)
        try:
            return self.find()
        except RuntimeError as e:                            # NoWay, 카메라가 끊긴 것
            raise path.NoWay(str(e)) from e

    def _close(self, watch) -> None:
        """그리퍼를 닫는다. 과자는 닫는 시간 제한이 없으니(snack.close_still_s) 닫는 동안에도 멈춤을 본다."""
        g = getattr(self.arm, "g", None)
        if g is None:
            return self.arm.close_gripper()
        old, g.on_width = getattr(g, "on_width", None), lambda w: self._stop_if(watch)
        try:
            self.arm.close_gripper()
        finally:
            g.on_width = old

    def _run(self, watch, say, state, hold) -> tuple:
        c, head = self.c, HeadWatch(self.c["head"]["moved"])
        if not (self.mock or c["approved"] is True):
            raise path.NoWay("먹여주기는 아직 승인 전이에요 (feeding.yaml approved)")
        if not self.mock and self.find is None:
            raise path.NoWay("과자를 찾을 카메라가 없어요")
        if not self._home() or self.arm.width() < c["gripper"]["open_min"]:
            raise path.NoWay("홈 자세가 아니거나 그리퍼가 닫혀 있어요. 로봇 터미널에서 확인해 주세요")
        if self.find is not None:                            # 홈에서 손목 카메라로 접시의 과자를 찾는다
            if watch():
                raise path.NoWay(watch())
            x, y, yaw, *found = self._look_down(watch) if self.scan else self.find()
            if found and found[0] is not None:               # 함께 찾은 접시 {at, radius, top}. 그리퍼가 피할 곳과 과자 높이가 이것으로 정해진다
                c = {**c, "plate": {**c["plate"], **found[0]}}
            if np.hypot(x - c["plate"]["at"][0], y - c["plate"]["at"][1]) > c["snack"]["near"]:
                raise path.NoWay("과자가 접시 가운데에 없어요")
            wrong = [o for o in c.get("doubt") or () if np.hypot(o.x - x, o.y - y) < c["snack"]["near"]]      # 과자를 충전기나 휴지 갑으로 잘못 본 것. 진짜면 가운데가 이보다 멀다
            c = {**c, "others": [o for o in c.get("others") or () if not any(o is w for w in wrong)]}
            blocked = ""
            for i, az in enumerate([None] if yaw is None else [yaw, yaw + 180.0]):   # 그리퍼는 앞뒤가 같아 반 바퀴 돌려 쥐어도 된다. 6번 관절 범위에 드는 쪽
                try:
                    legs, lifted = _plan({**path.snack_settings(c, (x, y), az), "start_joints": self.arm.joints()})      # 지금 자세(홈 또는 스캔 자리)에서 출발
                    break
                except path.NoWay as e:
                    if yaw is None:
                        raise
                    blocked = blocked or (str(e) if any(o.name in str(e) for o in c.get("others") or ()) else "")
                    if i == 1 and blocked:                   # 관절 범위가 아니라 옆 물건이 막았다. 과자를 돌리라고 하지 않는다
                        raise path.NoWay(f"다른 물건이 막아 과자를 집을 수 없어요. 옮겨 주세요 ({blocked})") from e
                    if i == 1:                               # 2026-12-28 계산: 약 -30~-6도는 두 쪽 다 관절 범위 밖
                        raise path.NoWay(f"이 방향({yaw:.0f}도)으로 선 과자는 팔이 쥘 수 없어요. 과자를 조금 돌려 세워 주세요 ({e})") from e
            self.c = c = path.snack_settings(c, (x, y), az)
        else:
            legs, lifted = _plan(c)
        if watch():
            raise path.NoWay(watch())
        say("과자를 가지러 가요")                             # 얼굴은 과자를 든 뒤에 한 번만 본다 (2026-12-28 사용자: 동선 최적화. 전에는 먼저 올라가 보고 다시 내려왔다)
        self._go("above", legs["above"], watch)
        self._go("down", legs["down"], watch)
        self._close(watch)
        low, high = c["snack"]["hold"]
        if self.arm.width() > high:
            self.arm.open_gripper()
            raise Halted("과자보다 큰 것이 잡혔어요. 그리퍼를 열고 섰어요")
        if self.arm.width() < low:
            raise path.NoWay("과자가 제자리에 없어요")
        self.rebase = (c["lift_z"] - c["grip_at"][2], 1)     # 전에 나눠 가던 자리(접시에서 뗀 높이)에서 힘의 기준을 한 번 새로 잡는다
        say("얼굴을 볼게요. 가만히 계세요")
        early = self.follow if hasattr(self.follow, "settled") else None
        if early:
            early.start()                                    # 얼굴은 올라오는 끝 약 2초부터 화면에 든다. 그때부터 재서, 다 올라오면 서지 않고 이어 간다 (2026-12-31 사용자)
        try:
            self._go("up", [*legs["up"], *lifted], watch)    # 접시에서 떼기와 손을 눕히며 올리기를 한 번에
            self._holding()
            m, out = self._seen(early, c) or self._find_person(self.arm.joints(), c, watch, say, holding=True)
        finally:
            self.rebase = None
            if early:
                early.stop()
        why = head.start(self.heads(), m.point) if self.heads else ""
        if why:
            raise path.NoWay(why)
        say(f"입을 찾았어요 ({', '.join(f'{v * 100:.0f}' for v in m.point)}cm)")
        still = (lambda: watch() or head.moved(self.heads())) if self.heads else watch
        say("과자를 드릴게요")
        if self.follow:
            self.follow.start()
        try:
            self._approach("carry", out["carry"], still, m.point)
            self._approach("near", out["near"], still, m.point, c["near_tip"])
        finally:
            if self.follow:
                self.follow.stop()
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
        """입 쪽으로 간다. follow가 있으면 움직이면서 재고(_smooth), 없으면 손끝 guard.step마다 끊어 가고, 설 때마다 손목 카메라로 입을 다시 잰다.
        입이 guard.moved보다 움직였거나, 과자 끝이 stop.gap보다 가깝거나, 얼굴이 안 보이면 NoWay: run이 온 길로 물러나 과자를 도로 세운다."""
        if self.follow:
            points = self._smooth(name, points, watch, mouth, tip)
            if not points:
                return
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

    def _smooth(self, name: str, points, watch, mouth, tip) -> list:
        """서지 않고 가면서 follow가 잰 입을 본다. 이상하면(움직임, 너무 가까움, 손끝이 guard.step 가는 동안 못 잼) 서서 _check_mouth로 다시 재고, 괜찮으면 이어 간다.
        물러날지는 선 뒤에 잰 것으로만 정한다. guard.pauses번 넘게 서면 남은 점들을 돌려준다: 전처럼 끊어 간다."""
        c, g, links = self.c, self.c["guard"], self.c["limits"]["links"]
        points = list(points)
        for _ in range(g["pauses"]):
            pause, seen, at = [], 0.0, None

            def look() -> str:
                nonlocal seen, at
                why = watch()
                if why:
                    return why
                q = np.asarray(self.arm.joints(), float)
                p, good = joint_path.frame(q, links)[0], self.follow.recent()
                if at is None or (good and good[-1][0] > seen):
                    at, seen = p, good[-1][0] if good else seen
                if np.linalg.norm(p - at) > g["step"]:
                    pause.append("못 잼")
                elif len(good) >= 3:                         # 한 장이 튀는 것에 서지 않게 세 장의 가운데 값
                    m = np.median([x[1] for x in good], axis=0)
                    if np.linalg.norm(m - mouth) > g["moved"]:
                        pause.append("움직임")
                    elif np.linalg.norm(path.tips([q], c)[0] - m) < c["stop"]["gap"] - g["closer"]:
                        pause.append("가까움")
                return "얼굴을 다시 재려고 멈춤" if pause else ""
            now, self.rebase = np.asarray(self.arm.joints(), float), (g["step"],)
            try:
                self._go(name, points, look, tip)
            except Halted:
                if not pause or watch():                     # 사람이 멈춤, 힘, 속도 등은 전처럼 그 자리에 선다
                    raise
            finally:
                self.rebase = None
            self._holding()
            good = self.follow.recent()
            if not pause and len(good) >= 3 and good[-1][0] > time.monotonic() - g["fresh_s"]:
                return []                                    # 끝까지 재면서 왔다
            self._check_mouth(mouth)
            if not pause:
                return []
            fine = joint_path.split(now, points, 0.02)
            points = list(fine[int(np.abs(fine - self.arm.joints()).max(1).argmin()) + 1:])
            if not points:
                return []
        return points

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

    def _force(self, points, tip=None, joint=None) -> dict:
        """이 구간의 힘 한계 (act.yaml force 모양). 빈손으로, 과자보다 높이 지나가면서, 사람에게서 멀거나(손끝 x가 empty.max_x 안) 멀어지기만 하는 구간만 empty.n.
        과자로 내려가기, 과자 옆에서 빠져나오기, 과자를 들고 가기, 입 앞에서 천천히 물러나기, 손목 돌리기는 원래 한계."""
        c, e = self.c, self.c["empty"]
        p = np.array([joint_path.frame(q, c["limits"]["links"])[0] for q in joint_path.split(self.arm.joints(), points, 0.05)])
        x = p[:, 0]
        away = x[-1] < x[0] - 0.02 and x.max() <= x[0] + 0.01             # 사람은 앞(+x)에 있다
        free = (tip is None and joint is None and self.arm.width() >= c["gripper"]["open_min"]
                and (x.max() <= e["max_x"] or away) and p[:, 2].min() >= c["grip_at"][2] + e["over"])
        return {**c["force"], "down": e["n"], "travel": e["n"], "total": e["n"], "open_above": c.get("open_above")} if free else c["force"]

    def _move(self, points, watch, tip: float | None = None, joint: float | None = None) -> None:
        """검사한 길을 간다. 문제면 멈추고 Halted. tip: 이 구간만 더 느린 손끝 속도. joint: 이 구간만의 관절 속도 (손목만 돌릴 때)."""
        c, now = {**self.c, "force": self._force(points, tip, joint)}, np.asarray(self.arm.joints(), float)
        if tip is not None or joint is not None:
            c = {**c, "speed": copy.deepcopy(c["speed"])}
        if tip is not None:
            for k in (c["speed"], c["speed"]["low"]):
                k["tip"] = min(k["tip"], tip)
        if joint is not None:
            c["speed"]["joint"] = joint
        arm = _Rebase(self.arm, c["limits"]["links"], *self.rebase) if self.rebase else self.arm
        run = ActRun(c, arm, None, None, watch)
        run.end, run.force0 = time.monotonic() + c["loop"]["max_s"], np.asarray(arm.force(), float)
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
        try:
            self._back_on(watch, ask, legs)
        finally:
            self.rebase = None

    def _back_on(self, watch, ask, legs) -> None:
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
                self.rebase = (self.c["guard"]["step"],) if name in ("carry", "near") else None      # 전에 나눠 가던 만큼
                self._move(back, watch, self.c["near_tip"] if name in ("near", "down") else None,
                           math.radians(self.c["stop"]["turn_speed_deg"]) if name == "turn" else None)      # 손목은 돌릴 때와 같은 속도로 되돌린다
            self.rebase = None
            self.done.pop()
        if legs is None and not self._home():
            raise Halted("홈에 도착하지 못했어요")

    # ── 멈춘 뒤 ──
    def homeward(self, watch) -> str:
        """온 길을 모를 때 (프로그램을 다시 켬) 물러난 뒤 홈으로. 사람이 비켜났는지는 부르는 쪽이 먼저 묻는다. 그리퍼는 건드리지 않는다. 못 간 이유, 도착하면 "".
        갈 길이 없으면 움직이지 않고 NoWay."""
        away, rest = path.homeward(self.arm.joints(), self.c)
        try:
            self._stop_if(watch)
            if away:
                self._move(away, watch, self.c["near_tip"])
            self._stop_if(watch)
            self._move(rest, watch)
        except Halted as e:
            return str(e)
        return "" if self._home() else "홈에 도착하지 못했어요"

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
