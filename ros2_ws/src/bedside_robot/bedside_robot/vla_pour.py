"""모델(SmolVLA)이 든 병을 컵 옆까지 옮기고, 기울이고, 세운다. ROS 없음, 길이 m, 각도 rad.

기울이기 전에 한 번 잰 컵 자리에 맞춘다: 병을 들면 카메라에 컵이 거의 안 보여 모델이 온 자리가 몇 cm 틀린다.
모델은 사진 한 장과 관절값만 봐서, 반쯤 기운 자세가 기울이는 중인지 세우는 중인지 모를 때가 있다. 어느 쪽인지는 코드가 기억하고, 반대로 가려는 답은 쓰지 않는다.
모델의 답은 잰 길에서 가까울 때만 따르고, 벗어나면 거기서부터 잰 길로 코드가 끝낸다.
출발 전에 규칙으로 만든 붓는 길(pour.Pour)이 있어야 한다: 규칙으로도 못 붓는 자리면 모델에게 시키지 않는다.
"""
from __future__ import annotations

import time

import numpy as np

from bedside_core.safety import joint_path

from .act_run import Halt, choose
from .pour import Pouring, lean
from .side_pick import LEGS, guard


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
    if not there and n:
        # near 안에 못 들고 옆을 지나쳐 멀어지면 가장 가까운 데까지만. 나머지는 잰 자리에 맞춘다. 전에는 약 4cm 옆을 지난 뒤 계속 물어 로봇 쪽으로 14cm 더 갔다 (실물 2026-12-31 16:08)
        far = np.array([np.linalg.norm(joint_path.frame(q, links)[0] - goal) for q in (now, *path[:n])])
        best = int(far.argmin())
        if far[best] <= v["off_max"] and far[best:].max() > far[best] + v["past"] and (best or np.abs(path[0] - now).max() <= cfg["limits"]["first_jump"]):
            n, there = best, True
    if (np.asarray(grip)[:n + there] > 0.5).any():
        raise Halt("모델이 병을 든 채로 그리퍼를 열려 해요")
    return (choose(path[:n], np.zeros(n), now, True, {**c, "use_steps": n})[0] if n else []), there


def part(q, p) -> float:
    """기울이기 시작할 자리(0)에서 다 기울인 자리(1)까지 가운데 어디인지. 6번 관절로 본다."""
    a, b = p.tilt[0][5], p.tilt[-1][5]
    return float((np.asarray(q, float)[5] - a) / (b - a))


def planned(f: float, p) -> np.ndarray:
    """잰 길에서 f만큼 기운 자세."""
    at = np.array([part(q, p) for q in p.tilt])
    return np.array([np.interp(f, at, np.array(p.tilt)[:, j]) for j in range(6)])


def turn(path, grip, now, p, up: bool, cfg: dict) -> list:
    """모델의 답에서 병을 기울이는(up이면 세우는) 쪽으로 나아가는 점들만. back보다 많이 되돌거나, 같은 만큼 기울인 잰 자세에서 drift보다 벗어나거나, 그리퍼를 열려는 데서 자른다.
    모델은 떠나기 전에 몇 % 되돌았다가 나아가는 버릇이 있어, 그만큼은 건너뛴다.
    사진 한 장으로는 기울이는 중인지 세우는 중인지 모를 때가 있어, 어느 쪽인지는 코드가 기억한다."""
    c, links, v = cfg["loop"], cfg["limits"]["links"], cfg["side"]["pour"]["vla"]
    path, way, last, keep = np.asarray(path, float), -1 if up else 1, part(now, p), []
    for i in range(min(c["far_steps"], len(path))):
        if not np.isfinite(path[i]).all() or grip[i] > 0.5:
            break
        f = part(path[i], p)
        off = np.linalg.norm(joint_path.frame(path[i], links)[0] - joint_path.frame(planned(f, p), links)[0])
        if (f - last) * way < -v["back"] or off > v["drift"]:
            break
        if (f - last) * way > 0 and 0.0 <= f <= 1.0:
            keep.append(path[i])
            last = f
    n = len(keep)
    return choose(np.array(keep), np.zeros(n), now, True, {**c, "use_steps": n})[0] if n else []


class VlaPouring(Pouring):
    def __init__(self, ref: Pouring, axis, camera, policy, tilt=None, upright=None):
        """ref: 규칙으로 만든 붓기 (pour.for_episode). axis: 병의 위쪽 방향, 손끝 좌표계 (pour.mouth_in_hand). policy.ask(그림, 관절, 폭): PolicyClient와 같은 모양."""
        super().__init__(ref.run, ref.p, ref.hold_s, ref.rec)
        self.axis, self.camera, self.policy = axis, camera, policy
        self.turns = {False: tilt or policy, True: upright or policy}      # 기울일 때와 세울 때 물을 곳. 글이 단계마다 다르다
        self.cup = ref.cup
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

    def _blocked(self, now, points) -> str:
        """길 검사와 충돌 검사. 컵은 언제나 피할 물건이다 (pour.plan과 같다)."""
        c = self.run.c
        if self.cup is not None:
            c = {**c, "others": [o for o in c.get("others", ()) if o.name != self.cup.name] + [self.cup]}
        return joint_path.check(now, points, c["limits"]) or guard(now, points, c, None, self.run.load)

    def _uprighting(self, base: list, now, points) -> None:
        """세우다가 멈추면 다시 기울이지 않고 세우는 쪽으로 이어 가도록 온 길을 고쳐 쓴다: 온 길, 잰 길에서 덜 기운 자세들, 이번에 지나갈 점들(거꾸로)."""
        f = part(points[-1], self.p)
        self.path = list(base)
        self._add([q for q in self.p.tilt if part(q, self.p) < f] + list(joint_path.split(now, points, 0.02))[::-1])

    def _turn(self, up: bool) -> None:
        """모델이 병을 기울인다 (up이면 세운다). 쓸 수 없는 답이면 거기서부터 잰 길로 코드가 끝낸다: 기운 채로 서 있는 것보다 낫다."""
        run, v, name = self.run, self.run.c["side"]["pour"]["vla"], "병 세우기" if up else "병 기울이기"
        way, base, why = -1 if up else 1, self.base, "정한 횟수 안에 끝내지 못함"
        left = lambda q: part(q, self.p) if up else 1 - part(q, self.p)  # noqa: E731
        for _ in range(run.c["loop"]["max_segments"]):
            if left(run.arm.joints()) <= v["done"]:
                why = ""
                break
            img = run._look()
            now = np.asarray(run.arm.joints(), float)
            path, grip = self.turns[up].ask(img, now, run.arm.width())
            points = turn(path, np.asarray(grip), now, self.p, up, run.c)
            if not points or (part(points[-1], self.p) - part(now, self.p)) * way < v["least"]:
                why = "모델이 반대로 돌거나 잰 길에서 벗어나려 함"
                break
            why = self._blocked(now, points)
            if why:
                break
            if up:
                self._uprighting(base, now, points)
            else:
                self._add(points)
            run._go(points, f"{name} (모델)")
        now = np.asarray(run.arm.joints(), float)
        did = 1 - max(0.0, min(1.0, left(now)))
        self._event("model_upright" if up else "model_tilt", did=round(did, 2), why=why)
        run.say(f"{name}: 모델이 {did * 100:.0f}%, 나머지는 코드" + (f" ({why})" if why else ""))
        f = part(now, self.p)
        rest = [q for q in (self.p.tilt[::-1] if up else self.p.tilt) if (part(q, self.p) - f) * way > 1e-6] or [self.p.tilt[0 if up else -1]]
        if up:
            self._uprighting(base, now, rest)
        else:
            self._add(rest)
        why = self._blocked(now, rest)
        if why:
            raise Halt(why)
        run._go(rest, name)

    def _pour(self) -> None:
        run = self.run
        if run.leg != LEGS[-1] or not run.held:
            raise Halt("병을 들어 올린 뒤에만 부어요")
        if np.abs(np.asarray(run.arm.joints(), float) - self.start).max() > run.c["loop"]["start_tol"]:
            raise Halt("들어 올린 자리가 아니에요")
        self._carry()
        there = [self.p.tilt[0]]
        why = self._blocked(np.asarray(run.arm.joints(), float), there)
        if why:
            raise Halt(why)
        self._add(there)
        run._go(there, "부을 자리로 맞추기")
        self.base = list(self.path)                        # 기울이기 전까지 온 길
        self._event("pour_tilt")
        self._turn(up=False)
        end = time.monotonic() + self.hold_s
        while time.monotonic() < end:
            run._stop_if()
            time.sleep(run.c["loop"]["poll_s"])
        self._event("pour_upright")
        self._turn(up=True)
        self.path = self.base
        run._go(self.base[-2::-1], "들어 올린 자리로")
        self._event("pour_done")


__all__ = ["VlaPouring", "carry"]
