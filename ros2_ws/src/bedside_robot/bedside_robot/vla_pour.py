"""모델(SmolVLA)이 든 병을 컵 옆까지 옮기고, 거기서부터는 잰 컵 자리에 맞춰 기울인다. ROS 없음, 길이 m, 각도 rad.

vla_side.py와 같은 나눔이다: 모델은 가까이 가는 길까지만, 마지막은 깊이로 잰 자리에 맞춘다.
기울이기를 모델에 맡기지 않는 이유: 모델은 사진 한 장과 관절값만 본다. 병이 반쯤 기운 자세는 기울이는 중에도 세우는 중에도 똑같아, 멈춰서 다시 물으면 어느 쪽인지 알 수 없다.
출발 전에 규칙으로 만든 붓는 길(pour.Pour)이 있어야 한다: 규칙으로도 못 붓는 자리면 모델에게 시키지 않는다.
"""
from __future__ import annotations

import time

import numpy as np

from bedside_core.safety import joint_path

from .act_run import Halt, choose
from .pour import Pouring, lean
from .side_pick import LEGS


def carry(path, grip, now, p, axis, cfg: dict) -> tuple:
    """모델의 답에서 이번에 지나갈 점들과, 그 끝이 기울이기 시작할 자리인지. 병이 기울기 시작하거나 붓는 길의 시작에 near만큼 가까워지기 전에서 자른다."""
    c, links, v = cfg["loop"], cfg["limits"]["links"], cfg["side"]["pour"]["vla"]
    path, n, there = np.asarray(path, float), min(c["far_steps"], len(path)), False
    goal, level = joint_path.frame(p.tilt[0], links)[0], lean(now, axis, links)
    for i in range(n):
        if not np.isfinite(path[i]).all():
            return [path[i]], False                      # 숫자가 아닌 답은 길 검사가 거부한다
        tips = lean(path[i], axis, links) > max(level, 0.0) + v["lean"]
        if tips or np.linalg.norm(joint_path.frame(path[i], links)[0] - goal) < v["near"]:
            if i == 0 and np.abs(path[0] - now).max() > cfg["limits"]["first_jump"]:
                return [path[0]], False                  # 도착한 것이 아니라 튄 답이니 길 검사가 거부한다
            n, there = i, True
            break
    if (np.asarray(grip)[:n + there] > 0.5).any():
        raise Halt("모델이 병을 든 채로 그리퍼를 열려 해요")
    return (choose(path[:n], np.zeros(n), now, True, {**c, "use_steps": n})[0] if n else []), there


class VlaPouring(Pouring):
    def __init__(self, ref: Pouring, axis, camera, policy):
        """ref: 규칙으로 만든 붓기 (pour.for_episode). axis: 병의 위쪽 방향, 손끝 좌표계 (pour.mouth_in_hand). policy.ask(그림, 관절, 폭): PolicyClient와 같은 모양."""
        super().__init__(ref.run, ref.p, ref.hold_s, ref.rec)
        self.axis, self.camera, self.policy = axis, camera, policy
        self.start = self.path[0]
        self.path = [self.start]                          # 실제로 지나온 길. 돌아올 때와 멈춘 뒤 되돌아올 때 쓴다

    def _add(self, points) -> None:
        """지나갈 점들을 온 길에 잘게 나눠 더한다. 가다가 멈춰도 그 자리를 길에서 찾을 수 있게."""
        self.path += list(joint_path.split(self.path[-1], points, 0.02)[1:])

    def _carry(self) -> None:
        run, still = self.run, 0
        run.camera = self.camera
        goal = joint_path.frame(self.p.tilt[0], run.c["limits"]["links"])[0]
        for _ in range(run.c["loop"]["max_segments"]):
            img = run._look()
            now = np.asarray(run.arm.joints(), float)
            points, there = carry(*self.policy.ask(img, now, run.arm.width()), now, self.p, self.axis, run.c)
            if points:
                self._add(points)
                run._go(points, "컵 옆으로 옮기기 (모델)")
            if there:
                off = float(np.linalg.norm(joint_path.frame(run.arm.joints(), run.c["limits"]["links"])[0] - goal))
                self._event("model_done", off=round(off * 1000, 1))
                if off > run.c["side"]["pour"]["vla"]["off_max"]:
                    raise Halt(f"모델이 부을 자리에서 {off * 100:.0f}cm 떨어진 곳에서 기울이려 해요")
                run.say(f"모델이 온 자리는 부을 자리에서 {off * 1000:.0f}mm")
                return
            still = 0 if points else still + 1
            if still >= run.c["loop"]["stuck"]:
                raise Halt("모델이 움직이지 않으려 해요")
        raise Halt("모델이 정한 횟수 안에 컵 옆으로 가지 못했어요")

    def _pour(self) -> None:
        run = self.run
        if run.leg != LEGS[-1] or not run.held:
            raise Halt("병을 들어 올린 뒤에만 부어요")
        if np.abs(np.asarray(run.arm.joints(), float) - self.start).max() > run.c["loop"]["start_tol"]:
            raise Halt("들어 올린 자리가 아니에요")
        self._carry()
        there = [self.p.tilt[0]]
        self._add(there)
        run._go(there, "부을 자리로 맞추기")
        back = self.path[::-1]                             # 기울이기 전까지 온 길을 거꾸로
        self._event("pour_tilt")
        self._add(self.p.tilt[1:])
        run._go(self.p.tilt[1:], "병 기울이기")
        end = time.monotonic() + self.hold_s
        while time.monotonic() < end:
            run._stop_if()
            time.sleep(run.c["loop"]["poll_s"])
        self._event("pour_upright")
        run._go(self.p.tilt[-2::-1], "병 세우기")
        run._go(back[1:], "들어 올린 자리로")
        self._event("pour_done")


__all__ = ["VlaPouring", "carry"]
