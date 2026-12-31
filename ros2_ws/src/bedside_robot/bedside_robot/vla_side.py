"""모델(SmolVLA)이 옆에서 잡을 물건 가까이까지 데려가고, 거기서 다시 재어 잡는다. ROS 없음, 길이 m, 각도 rad.

티슈와 같은 나눔이다 (2026-12-24 사용자 결정): 모델은 가까이 가는 길까지만, 마지막은 깊이로 잰 자리에 맞춘다.
모델이 하는 구간은 SideRun의 "far"뿐이다. 다시 재기, 앞에 서기, 다가가기, 닫기, 올리기, 제자리에 내려놓고 돌아오기는 SideRun 그대로다.
출발 전에 규칙으로 만든 길(Plan)이 있어야 한다: 규칙으로도 못 잡는 자리면 모델에게 시키지 않는다.
"""
from __future__ import annotations

import numpy as np

from bedside_core.safety import joint_path

from .act_run import choose
from .side_pick import Miss, Plan, SideRun, Spot, guard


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
    rescue = False                     # True면 모델이 물건에서 벗어나거나 답이 검사에 걸릴 때 멈추지 않고, 홈에서 잰 길로 이어 간다 (여러 물건을 함께 놓을 때, 2026-12-29 사용자 요청)
    STRAY = 0.05                       # 모델이 물건에서 이만큼 더 멀어지려 하면 벗어난 것 [m] (임시값)
    THERE = 0.10                       # 다 왔다는 곳이 side.look보다 이만큼 넘게 멀면 다른 물건 앞이다 [m] (임시값)

    def __init__(self, cfg: dict, arm, camera, policy, p: Plan, spot: Spot, thing: dict, **kw):
        """camera(): (BGR 그림, 찍힌 시각 monotonic). policy.ask(그림, 관절, 폭): PolicyClient와 같은 모양. 나머지는 SideRun과 같다."""
        super().__init__(cfg, arm, p, spot, thing, **kw)
        self.camera, self.policy = camera, policy

    def _to(self, name: str, text: str, look=None) -> None:
        if name != "far":
            return super()._to(name, text, look)
        self.leg = "far"
        self._far(text)

    def _policy(self, now):
        """다가갈 때 묻는 것. 물건 자리도 받는 모델에는 홈에서 잰 자리를 준다."""
        if getattr(self.policy, "place", False):
            return self.policy.step("reach", at=(self.spot.x, self.spot.y, self.spot.top))
        return self.policy

    def _far(self, text: str) -> None:
        gone, still, most = [np.asarray(self.arm.joints(), float)], 0, self.c["loop"]["max_segments"]
        end = np.asarray(self.p.legs["far"][-1], float)    # 규칙으로 만든 길에서 다시 재는 자리
        self.p.legs["far"] = gone                          # 온 길로 돌아갈 때 쓴다. 가다가 멈춰도 여기까지는 남는다
        for _ in range(most):
            img = self._look()
            now = np.asarray(self.arm.joints(), float)
            answer = self._policy(now).ask(img, now, self.arm.width())
            if self.rescue:
                points, there, why = self._try(answer, now)
                if why:
                    self.say(f"모델이 벗어나서({why}) 홈에서 잰 길로 이어 갑니다")
                    self._event("model_left", why=why, segments=self.r.segments)
                    return self._by_rule(now, end, gone, text)
            else:
                points, there = approach(*answer, now, self.spot, self.c)
            if points:
                gone += [np.asarray(q, float) for q in points]
                self._go(points, f"{text} (모델)")
            if there:
                self._event("model_done", segments=self.r.segments)
                if self.rescue:
                    self._to_look(end, gone)
                return
            still = 0 if points else still + 1
            if still >= self.c["loop"]["stuck"]:
                raise Miss("모델이 움직이지 않으려 해요")
        raise Miss("모델이 정한 횟수 안에 물건 가까이 가지 못했어요")

    def _try(self, answer, now) -> tuple:
        """(점들, 다 왔는지, 모델을 그만 쓸 이유). 움직이지 않는다."""
        try:
            points, there = approach(*answer, now, self.spot, self.c)
        except Miss as e:
            return [], False, str(e)
        if points:
            why = joint_path.check(now, points, self.c["limits"]) or guard(now, points, self.c, self.post)
            if why:
                return [], False, why
        mid, links = np.array([self.spot.x, self.spot.y, self.spot.z]), self.c["limits"]["links"]
        off, was = (float(np.linalg.norm(joint_path.pose(q, links)[0] - mid)) for q in (points[-1] if points else now, now))
        if there and off > self.c["side"]["look"] + self.THERE:
            return [], False, f"물건에서 {off * 100:.0f}cm 떨어진 곳에서 다 왔다고 함"
        if off > was + self.STRAY:
            return [], False, f"물건에서 {(off - was) * 100:.0f}cm 멀어지려 함"
        if not points and not there:
            return [], False, "움직이지 않으려 함"
        return points, there, ""

    def _to_look(self, end, gone: list) -> None:
        """모델이 다 온 뒤, 다시 재는 자리(규칙 길의 끝)로 옮긴다. 길이 막히면 온 자리에서 그대로 잰다.
        v3가 멈춘 자리는 병을 거의 바로 위에서 봐서(카메라 기울기 7~10도) 투명한 병의 깊이가 비어 두 번 다 못 쟀다. 잰 사진들은 13~19도 (실물 2026-12-30, 31)."""
        now = np.asarray(self.arm.joints(), float)
        points = list(joint_path.split(now, [end], 0.05)[1:])
        why = joint_path.check(now, points, self.c["limits"]) or guard(now, points, self.c, self.post)
        if why:
            self.say(f"재는 자리로 옮길 길이 없어 여기서 잽니다 ({why})")
            return
        gone += [np.asarray(q, float) for q in points]
        self._go(points, "재는 자리로")

    def _by_rule(self, now, end, gone: list, text: str) -> None:
        """지금 자리에서 규칙 길의 다시 재는 자리로 곧장. 길이 막히면 Miss (아무것도 건드리지 않았으니 온 길로 홈에 돌아간다)."""
        points = list(joint_path.split(now, [end], 0.05)[1:])
        why = joint_path.check(now, points, self.c["limits"]) or guard(now, points, self.c, self.post)
        if why:
            raise Miss(f"모델이 벗어났는데 잰 길로 이어 갈 수도 없어요: {why}")
        gone += [np.asarray(q, float) for q in points]
        self._go(points, text)
