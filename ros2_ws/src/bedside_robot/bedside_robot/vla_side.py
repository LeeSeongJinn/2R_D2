"""모델(SmolVLA)이 옆에서 잡을 물건 가까이까지 데려가고, 거기서 다시 재어 잡는다. ROS 없음, 길이 m, 각도 rad.

티슈와 같은 나눔이다 (2026-12-24 사용자 결정): 모델은 가까이 가는 길까지만, 마지막은 깊이로 잰 자리에 맞춘다.
모델이 하는 구간은 SideRun의 "far"뿐이다. 다시 재기, 앞에 서기, 다가가기, 닫기, 올리기, 제자리에 내려놓고 돌아오기는 SideRun 그대로다.
출발 전에 규칙으로 만든 길(Plan)이 있어야 한다: 규칙으로도 못 잡는 자리면 모델에게 시키지 않는다.
"""
from __future__ import annotations

import numpy as np

from bedside_core.safety import joint_path

from .act_run import Halt, choose
from .side_pick import Miss, Plan, SideRun, Spot


def approach(path, grip, now, spot: Spot, cfg: dict) -> tuple:
    """모델의 답에서 이번에 지나갈 점들과, 그 끝이 다시 잴 자리인지. 물건에 side.look보다 가까워지거나 side.split_z보다 낮아지기 전에서 자른다."""
    s, c, links = cfg["side"], cfg["loop"], cfg["limits"]["links"]
    n, mid, there = min(c["far_steps"], len(path)), np.array([spot.x, spot.y, spot.z]), False
    path = np.asarray(path, float)
    for i in range(n):
        if not np.isfinite(path[i]).all():
            return [path[i]], False                      # 숫자가 아닌 답은 길 검사가 거부한다
        p = joint_path.pose(path[i], links)[0]
        if p[2] < s["split_z"] or np.linalg.norm(p - mid) < s["look"]:
            if i == 0 and np.abs(path[0] - now).max() > cfg["limits"]["first_jump"]:
                return [path[0]], False                  # 지금 자리에서 먼 점이다. 도착한 것이 아니라 튄 답이니 길 검사가 거부한다
            n, there = i, True
            break
    shut = np.flatnonzero(np.asarray(grip)[:n] < 0.5)
    if len(shut):
        raise Miss("모델이 물건에서 먼 곳에서 닫으려 해요")
    return (choose(path[:n], np.ones(n), now, False, {**c, "use_steps": n})[0] if n else []), there


class VlaSideRun(SideRun):
    def __init__(self, cfg: dict, arm, camera, policy, p: Plan, spot: Spot, thing: dict, **kw):
        """camera(): (BGR 그림, 찍힌 시각 monotonic). policy.ask(그림, 관절, 폭): PolicyClient와 같은 모양. 나머지는 SideRun과 같다."""
        super().__init__(cfg, arm, p, spot, thing, **kw)
        self.camera, self.policy = camera, policy

    def _to(self, name: str, text: str, look=None) -> None:
        if name != "far":
            return super()._to(name, text, look)
        self.leg = "far"
        self._far(text)

    def _far(self, text: str) -> None:
        gone, still, most = [np.asarray(self.arm.joints(), float)], 0, self.c["loop"]["max_segments"]
        self.p.legs["far"] = gone                          # 온 길로 돌아갈 때 쓴다. 가다가 멈춰도 여기까지는 남는다
        for _ in range(most):
            img = self._look()
            now = np.asarray(self.arm.joints(), float)
            points, there = approach(*self.policy.ask(img, now, self.arm.width()), now, self.spot, self.c)
            if points:
                gone += [np.asarray(q, float) for q in points]
                self._go(points, f"{text} (모델)")
            if there:
                self._event("model_done", segments=self.r.segments)
                return
            still = 0 if points else still + 1
            if still >= self.c["loop"]["stuck"]:
                raise Miss("모델이 움직이지 않으려 해요")
        raise Miss("모델이 정한 횟수 안에 물건 가까이 가지 못했어요")
