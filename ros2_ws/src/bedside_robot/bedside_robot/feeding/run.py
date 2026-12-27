"""과자 한 번 먹여 드리기: 얼굴을 보고 → 홀더를 잡아 → 입 앞에 서서 기다리고 → 온 길로 물러나 홀더를 제자리에 둔다.

⚠ 실제 팔을 넘겨받으면 로봇과 그리퍼를 움직인다. 로봇 서버(tools/act/fetch_server.py)가 부른다. 두산 드라이버를 import하지 않는다.
로봇은 과자를 입에 넣지 않는다. 입 앞에 서 있으면 환자가 앞으로 와서 먹는다. 움직이는 입을 따라가지 않는다.
이동은 ActRun과 같은 검사(구간 전체의 길, 힘, 잰 손끝 속도, 정지, 사람 감시)를 받는다. 걸리면 고쳐 가지 않고 그 자리에 선다. 실물 미검증.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from bedside_core.safety import joint_path

from ..act_run import ActRun
from . import look, path
from .head import HeadWatch

ASK = "앞으로 와서 드세요"


class Halted(RuntimeError):
    """움직이다가 그 자리에 섬."""


class Feeder:
    def __init__(self, arm, c: dict, measure, heads=None, mock: bool = False):
        """arm: ActArm 또는 MockJointArm. c: path.settings(). measure(): 지금 자세에서 잰 입 (bedside_perception.mouth.Mouth). 못 재면 예외.
        heads(): 고정 카메라가 본 머리 점들. None이면 사람 감시가 없는 것이라 실제 팔은 출발하지 않는다."""
        self.arm, self.c, self.measure, self.heads, self.mock = arm, c, measure, heads, mock
        self.done: list = []             # 떠나온 길 [(이름, [출발 자세, 점들...])]. 비면 홈에서 움직이지 않은 것
        self.served = False              # 입 앞에 서서 기다리기 시작했는지 (드셨을 수 있다)

    # ── 한 번 ──
    def run(self, watch, say, state, hold) -> tuple:
        """(결과, 글). handed: 드렸고 홀더를 제자리에 둠. missed: 못 드리고 홈에 돌아옴. refused: 출발 안 함. halted·gone: 그 자리에 섬 (gone은 기다린 뒤)."""
        self.done, self.served = [], False
        try:
            return self._run(watch, say, state, hold)
        except path.NoWay as e:
            why = str(e)
        except Halted as e:
            return "gone" if self.served else "halted", str(e)
        if not self.done:
            return "refused", why
        try:                                                 # 움직이기는 했지만 과자를 들기 전이나 옮기기 전에 그만둠
            self._back(watch)
        except Halted as e:
            return "halted", f"{why} / {e}"
        return "missed", why

    def _run(self, watch, say, state, hold) -> tuple:
        c, head = self.c, HeadWatch(self.c["head"]["moved"])
        if not (self.mock or c["approved"] is True):
            raise path.NoWay("먹여주기는 아직 승인 전이에요 (feeding.yaml approved)")
        if not self.mock and self.heads is None:
            raise path.NoWay("사람 감시가 없어 출발하지 않았어요 (로봇 서버를 --human으로 켜 주세요)")
        if not self._home() or self.arm.width() < c["gripper"]["open_min"]:
            raise path.NoWay("홈 자세가 아니거나 그리퍼가 닫혀 있어요. 로봇 터미널에서 확인해 주세요")
        to_look, legs = look.way(c), path.pick(c)            # 과자를 들 수 있는지부터 본다. 못 들면 사람 쪽으로 가지 않는다
        if watch():
            raise path.NoWay(watch())
        say("얼굴을 볼게요. 가만히 계세요")
        self._go("look", to_look, watch)
        m = self.measure()
        why = head.start(self.heads(), m.point) if self.heads else ""
        if why:
            raise path.NoWay(why)
        out = path.offer(m.point, m.facing, legs, c)         # 입 앞까지 갈 수 있는지 과자를 들기 전에 다 본다
        say(f"입을 찾았어요 ({', '.join(f'{v * 100:.0f}' for v in m.point)}cm)")
        self._back(watch)

        say("과자를 가지러 가요")
        self._go("above", legs["above"], watch)
        self._go("down", legs["down"], watch)
        self.arm.close_gripper()
        low, high = c["holder"]["hold"]
        if self.arm.width() > high:
            self.arm.open_gripper()
            raise Halted("홀더보다 큰 것이 잡혔어요. 그리퍼를 열고 섰어요")
        if self.arm.width() < low:
            raise path.NoWay("홀더가 제자리에 없어요")
        self._go("up", legs["up"], watch)
        self._holding()

        still = (lambda: watch() or head.moved(self.heads())) if self.heads else watch
        moved = head.moved(self.heads()) if self.heads else ""
        if moved:                                            # 과자를 가지러 간 사이에 자리를 옮겼다. 재지 않은 곳으로 가지 않는다
            raise path.NoWay(f"{moved}. 다시 말씀해 주세요")
        say("과자를 드릴게요")
        self._go("carry", out["carry"], still)
        self._holding()
        self._go("near", out["near"], still, c["near_tip"])
        state("handover")
        self.served = True
        hold.begin(feeding=True, settle=c["settle_s"])
        say(ASK)
        self._wait(watch, hold)
        state("returning")
        say("과자를 제자리에 둘게요")
        self._back(watch)
        return "handed", "과자를 드리고 제자리에 두었어요"

    def _wait(self, watch, hold) -> None:
        """다 드셨다고 하거나 wait_s가 지날 때까지 서 있는다. 그 뒤에도 사람이 비켜나야 물러난다."""
        c, end = self.c, time.monotonic() + self.c["wait_s"]
        while time.monotonic() < end and not hold.finished():
            self._stop_if(watch)
            time.sleep(c["loop"]["poll_s"])
        end, near = time.monotonic() + c["clear_s"], hold()
        while near:
            self._stop_if(watch)
            if time.monotonic() > end:
                self.arm.stop()
                raise Halted(f"{near}. 물러나지 않고 그 자리에 있어요")
            time.sleep(c["loop"]["poll_s"])
            near = hold()

    # ── 움직이기 ──
    def _home(self) -> bool:
        return bool(np.abs(self.arm.joints() - self.c["start_joints"]).max() <= self.c["loop"]["start_tol"])

    def _holding(self) -> None:
        low, high = self.c["holder"]["hold"]
        if not low <= self.arm.width() <= high:
            self.arm.stop()
            raise Halted("홀더를 놓친 것 같아 멈췄어요. 과자를 확인해 주세요")

    def _stop_if(self, watch) -> None:
        why = watch()
        if why:
            self.arm.stop()
            raise Halted(why)

    def _move(self, points, watch, tip: float | None = None) -> None:
        """검사한 길을 간다. 문제면 멈추고 Halted. tip: 이 구간만 더 느린 손끝 속도."""
        c, now = self.c, np.asarray(self.arm.joints(), float)
        if tip is not None:
            c = {**c, "speed": copy.deepcopy(c["speed"])}
            for k in (c["speed"], c["speed"]["low"]):
                k["tip"] = min(k["tip"], tip)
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

    def _go(self, name: str, points, watch, tip: float | None = None) -> None:
        now = np.asarray(self.arm.joints(), float)
        self.done.append((name, [now, *path.split(now, points, self.c)]))      # 도중에 서도 온 길을 안다
        self._move(points, watch, tip)

    def _back(self, watch, ask=None) -> None:
        """온 길을 거꾸로 홈까지. 홀더를 들고 있으면 잡았던 자리에 내려놓는다. ask: 멈춘 뒤 사람이 확인하며 돌아올 때, 그리퍼를 열어도 되는지 묻는 함수."""
        while self.done:
            name, points = self.done[-1]
            fine = joint_path.split(points[0], points[1:], 0.02)
            off = np.abs(fine - self.arm.joints()).max(1)
            if off.min() > self.c["strayed"]:
                raise Halted("팔이 온 길 위에 있지 않아요. 펜던트로 홈에 옮겨 주세요")
            if name == "down" and self.arm.width() < self.c["gripper"]["open_min"]:
                if ask and not ask("그리퍼를 엽니다. 홀더가 받침에 닿아 있거나 손으로 받치고 있나요?"):
                    raise Halted("그리퍼를 열지 않았어요")
                self.arm.open_gripper()
                if self.arm.width() < self.c["gripper"]["open_min"]:
                    raise Halted("그리퍼가 열리지 않았어요. 그 자리에 있어요")
            back = list(fine[:int(off.argmin())][::-1])
            if back:
                self._move(back, watch, self.c["near_tip"] if name in ("near", "down") else None)
            self.done.pop()
        if not self._home():
            raise Halted("홈에 도착하지 못했어요")

    # ── 멈춘 뒤 ──
    def recover(self, ask, watch) -> bool:
        """사람이 확인한 뒤 온 길로 돌아간다. 들고 있던 홀더는 잡았던 자리에서만 놓는다."""
        if not ask("비상정지 옆에 있고 로봇 근처에 아무도 없습니까? 온 길로 돌아갑니다"):
            return False
        try:
            self._back(watch, ask)
        except Halted as e:
            print("돌아가지 못함:", e, flush=True)
            return False
        return True
