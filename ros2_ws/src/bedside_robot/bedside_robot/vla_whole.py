"""모델(SmolVLA)이 옆에서 다가가기부터 닫기, 들어 올리기까지 다 한다. ROS 없음, 길이 m, 각도 rad.

vla_side.py는 가까이 가는 길까지만 모델에 맡긴다. 여기서는 가까이에서 다시 재지 않고, 어디서 닫을지도 모델이 정한다 (2026-12-29 사용자 요청).
근거: 안 배운 녹화에서 닫기 1초 전 답의 닫는 자리 오차 컵 8~10mm, 병 4~14mm, 닫는 때는 모두 0.4초 안 (cup-pour-smolvla v1, 5회씩).
코드로 남기는 것: 움직이기 전 검사(관절·작업 범위, 탁자, 잡을 물건, 옆 물건), 힘·속도 감시, 닫은 폭 확인, 제자리에 내려놓고 온 길로 돌아오기.
"""
from __future__ import annotations

import copy

import numpy as np

from bedside_core.safety import joint_path

from .act_run import choose
from .side_pick import Halt, Miss, guard, held_by
from .vla_side import VlaSideRun

GAP = 0.0            # 잡을 물건에 이만큼까지 다가가도 된다 [m]. 규칙 길은 5mm지만 모델은 몇 mm 비껴 들어간다. 겹치는 길은 여전히 거부한다 (임시값)
CLOSE_OFF = 0.060    # 닫겠다는 자리가 홈에서 잰 물건에서 이보다 멀면 다른 것을 잡는 것이다 [m] (임시값)
STEP_NEAR = 0.020    # side.look보다 이만큼 먼 데까지는 이미 가까이 온 것으로 치고 다음 글(close)로 묻는다 [m]. 배울 때 close는 0.03 먼저 시작한다
MOST = 20            # 이만큼 물어도 못 끝내면 헤매는 것이다. 녹화한 길은 6~8번이면 끝난다 (임시값)
PIECE = 80           # 돌아오는 길이 이보다 많은 점이면 나눠 간다. 길면 한 번에 보낼 때 점 사이가 벌어져 거부된다
LIFTED = 0.8         # side.lift의 이 비율만큼 올렸으면 다 든 것 (모델이 배운 높이가 조금 다르다)


class WholeVlaRun(VlaSideRun):
    """SideRun과 같은 모양: pick()으로 잡아 올리고 leave()로 제자리에 놓고 돌아온다."""

    def __init__(self, cfg: dict, *a, **kw):
        super().__init__({**cfg, "side": {**cfg["side"], "gap": min(GAP, cfg["side"]["gap"])}}, *a, **kw)
        self.rule, self.gap = self.p, cfg["side"]["gap"]         # 모델이 막혔을 때 이어 갈 잰 길과, 그 길이 지키는 틈
        self.p = copy.copy(self.p)

    def _bad(self, now, points) -> str:
        return joint_path.check(now, points, self.c["limits"]) or guard(now, points, self.c, None if self.held else self.post, self.load if self.held else None)

    def _policy(self, now):
        """지금 단계의 글로 묻는 것: reach 가까이 가기, close 다가가 닫기, lift 들어 올리기 (tools/act/convert.py parts). 단계를 모르는 모델이면 그대로."""
        if not hasattr(self.policy, "step"):
            return self.policy
        far = np.linalg.norm(joint_path.pose(now, self.c["limits"]["links"])[0] - [self.spot.x, self.spot.y, self.spot.z])
        step = "lift" if self.held else "reach" if far > self.c["side"]["look"] + STEP_NEAR else "close"
        if getattr(self.policy, "place", False):                 # 물건 자리도 받는 모델: 홈에서 잰 자리. 가까이 가면 물건이 화면에서 사라진다
            return self.policy.step(step, at=(self.spot.x, self.spot.y, self.spot.top))
        return self.policy.step(step)

    def _ask(self, now) -> tuple:
        """(이번에 갈 점들, 그 끝에서 닫을지). 막히는 답이면 막히기 전까지만 가서 다시 본다. 한 점도 못 가면 Miss."""
        img = self._look()
        path, grip = self._policy(now).ask(img, now, self.arm.width())
        path, links, s = np.asarray(path, float), self.c["limits"]["links"], self.c["side"]
        lc, mid = self.c["loop"], np.array([self.spot.x, self.spot.y, self.spot.z])
        off = lambda q: float(np.linalg.norm(joint_path.pose(q, links)[0] - mid))  # noqa: E731
        n = lc["use_steps"]
        if self.held:
            if (np.asarray(grip)[:n] > 0.5).any():
                raise Miss("모델이 든 채로 그리퍼를 열려 해요")
        elif off(now) > s["look"]:                               # 멀 때는 길게 가되, 물건 앞에 들어서면 멈춰 다시 본다
            n = lc["far_steps"]
            near = [i for i in range(min(n, len(path))) if np.isfinite(path[i]).all() and off(path[i]) < s["look"]]
            n = max(near[0], 1) if near else n
        points, shut = choose(path, np.asarray(grip), now, self.held, {**lc, "use_steps": n})
        why = self._bad(now, points) if points else ""
        while why and len(points) > 1:
            points, shut = points[:-1], False
            if not self._bad(now, points):
                self.say(f"모델의 답 끝이 막혀 있어 그 앞까지만 가서 다시 봅니다 ({why})")
                return points, False
        if why:
            raise Miss(f"모델이 갈 수 없는 길로 가려 해요: {why}")
        if shut and off(points[-1] if points else now) > CLOSE_OFF:
            raise Miss(f"모델이 물건에서 {off(points[-1] if points else now) * 100:.0f}cm 떨어진 곳에서 닫으려 해요")
        return points, shut

    def _go(self, points, text: str) -> None:
        for i in range(0, max(len(points or []), 1), PIECE):
            super()._go(points[i:i + PIECE] if points else points, text)

    def _drive(self, leg: str, text: str, done) -> None:
        """done(닫을지)이 참이 될 때까지 모델을 따라 간다. 지나온 점은 legs[leg]에 쌓아, 돌아올 때 거꾸로 쓴다."""
        still = 0
        for _ in range(min(MOST, self.c["loop"]["max_segments"])):
            now = np.asarray(self.arm.joints(), float)
            points, shut = self._ask(now)
            if points:
                self.p.legs[leg] += list(joint_path.split(now, points, 0.05)[1:])      # 촘촘히: 거꾸로 갈 때 튀는 길로 보이지 않게
                self._go(points, f"{text} (모델)")
            if done(shut):
                return
            still = 0 if points else still + 1
            if still >= self.c["loop"]["stuck"]:
                raise Miss("모델이 움직이지 않으려 해요")
        raise Miss("모델이 정한 횟수 안에 끝내지 못했어요")

    def _pick(self) -> None:
        name, links = self.thing["name"], self.c["limits"]["links"]
        home = np.asarray(self.arm.joints(), float)
        if np.abs(home - self.c["start_joints"]).max() > self.c["loop"]["start_tol"]:
            raise Halt("홈 자세가 아니에요")
        if self.arm.width() < self.c["gripper"]["open_min"]:
            raise Halt("그리퍼가 열려 있지 않아요")
        self.force0 = np.asarray(self.arm.force(), float)
        self.p.legs = {"far": [home], "front": [], "near": [], "up": []}
        self.leg = "far"
        try:
            self._drive("far", f"{name} 잡으러 가기", lambda shut: shut)
        except Miss as e:
            return self._take_over(e)
        self._rest()
        why = self.before("그리퍼 닫기 (모델)")
        if why:
            raise Halt(why)
        self._stop_if()
        now = np.asarray(self.arm.joints(), float)               # 여기가 잡은 자리다. 내려놓기와 붓기가 이 자세를 쓴다
        tip, r = joint_path.frame(now, links)
        down = joint_path.reach(now, tip + [0, 0, self.c["side"]["drop"]], r, links)
        self.p.legs.update(front=[now], near=[now], up=[now])
        self.p.grasp, self.p.down, self.leg = tip, now if down is None else down, "near"
        self.r.closed_at = tip.tolist()
        self.say(f"모델이 닫은 자리: 홈에서 잰 가운데에서 {np.hypot(tip[0] - self.spot.x, tip[1] - self.spot.y) * 1000:.0f}mm")
        self._event("close")
        self.held, self.load = True, held_by(self.p, self.spot, self.thing, links)
        self.arm.close_gripper()
        self._check_held("close_done", "빈손이에요")
        self.leg = "up"
        high = tip[2] + self.c["side"]["lift"] * LIFTED
        self._drive("up", "들어 올리기", lambda shut: self._tip(self.arm.joints())[0][2] >= high)
        self._rest()
        try:
            self._check_held("lift_done", "올리다가 놓쳤어요")
        except Miss:
            self.lost = True
            raise

    def _take_over(self, e) -> None:
        """모델이 막혀 그만두면(움직이기 전에 거부한 답, 아직 안 쥠) 코드가 이어받아 잰 자리에 맞춰 잡아 올린다 (2026-12-31 사용자).
        온 길을 되짚어, 다시 재는 자리로 갈 길이 열리는 데까지만 물러난다. 홈까지 물러나면 출발 전에 찾은 길이 있다."""
        gone, rule = [np.asarray(q, float) for q in self.p.legs["far"]], self.rule
        c, far = {**self.c, "side": {**self.c["side"], "gap": self.gap}}, [np.asarray(q, float) for q in rule.legs["far"]]
        k, more = 0, far[1:]
        for i in [*range(len(gone) - 1, 0, -4), 0]:
            way = list(joint_path.split(gone[i], [far[-1]], 0.05)[1:])
            if not (joint_path.check(gone[i], way, c["limits"]) or guard(gone[i], way, c, self.post)):
                k, more = i, way
                break
        self.say(f"모델이 막혀 코드가 이어받습니다 ({e})")
        self._event("model_left", why=str(e), segments=self.r.segments)
        back = gone[k:-1][::-1]
        if back:
            self._go(back, "조금 물러나기")
        self.c, self.p = c, copy.copy(rule)
        self.p.legs = {**rule.legs, "far": [*gone[:k + 1], *more]}      # 온 길로 돌아갈 때 쓴다
        if more:
            self._go(more, "재는 자리로")
        self._finish()
        self._shut()
        self._to("up", "들어 올리기")
        self._rest()
        try:
            self._check_held("lift_done", "올리다가 놓쳤어요")
        except Miss:
            self.lost = True
            raise

    def _leave(self) -> None:
        super()._leave()
        if self.short and self.leg == "far":
            self._clear()

    def _clear(self) -> None:
        """놓은 물건을 손가락이 감싼 자리에서, 온 길로 side.look만큼 떨어질 때까지만 물러난다. 거기서 다음 물건으로 간다 (2026-12-30).
        SideRun은 far의 끝이 이미 물건에서 떨어진 곳이지만, 여기서는 모델이 온 길의 끝이 잡은 자리다."""
        side = self.c["side"]
        c = {**self.c, "others": [*self.c.get("others", ()), self.post], "side": {**side, "space": side["space"] + side["spare"]}}
        back = self._back("far")
        links, mid = c["limits"]["links"], np.array([self.spot.x, self.spot.y, self.spot.z])
        k = next((i for i, q in enumerate(back) if np.linalg.norm(joint_path.pose(q, links)[0] - mid) >= side["look"] and not guard(q, [q], c)), len(back) - 1)
        if back:
            self._go(back[:k + 1], "물러나기")
            leg = np.array(self.p.legs["far"])
            self.p.legs["far"] = list(leg[:int(np.abs(leg - back[k]).max(1).argmin()) + 1])


__all__ = ["WholeVlaRun"]
