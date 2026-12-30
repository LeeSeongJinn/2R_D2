"""옆에서 잡아 든 병을 컵 위로 옮겨 기울였다 세우고, 들어 올린 자리로 돌아오는 길. ROS 없음, 길이 m, 각도 rad.

순서: side_pick으로 잡아 올린 자세(now) → 손의 기울기는 그대로 두고 컵 옆으로 옮긴다 (put_back._carry, 막히면 더 든 다음 돈다)
→ 6번 관절만 돌려 병을 기울인다 → side.pour.hold_s 멈춘다 → 거꾸로 세운다 → 온 길로 now에 돌아온다. 그 뒤 내려놓기는 SideRun.leave() 그대로.
6번 관절은 손끝 z축을 축으로 돌므로 손끝(병 가운데 가까이)은 제자리이고 병 입구만 옆으로 돈다. 손끝 높이·기울기 검사는 기울이는 동안 바뀌지 않는다.
side.pour.angle은 병이 세운 자세에서 기운 각도다. 손이 수평에서 side.tilt만큼 아래를 보므로 6번 관절은 그보다 더 돌아야 한다 (20도 아래면 100도 → 약 110도).
기울였을 때 병의 가장 낮은 곳(네모난 상자로 본 병의 모서리. 실제 입구는 목이 좁아 이보다 높다)이 컵 테두리보다 side.pour.above 위,
병 윗면 가운데가 컵 가운데에서 기우는 반대쪽으로 side.pour.pull 당긴 곳 바로 위에 오게 손끝 자리를 정한다 (실물에서 입구가 기우는 쪽으로 넘어가 2026-12-28 2cm로 정함). 길은 움직이기 전에 끝까지 만들어 관절 범위, 높이, 바닥, 금지 구역, 컵을 포함한 옆 물건을 검사한다.
2026-12-27 계산으로 만든 것이고 실물 미확인.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from bedside_core.safety import body, joint_path

from . import put_back
from .act_run import Halt
from .side_pick import LEGS, NoWay, SideRun, Spot, guard, no_way


@dataclass
class Pour:
    carry: list           # now에서 컵 옆(병을 세운 채)까지 관절 점들. 첫 점은 now
    tilt: list            # 컵 옆에서 기울인 자세까지 관절 점들. 첫 점은 carry의 끝
    turn: float           # 옮기며 손을 돌린 각도 (위에서 본 회전)
    side: int             # 6번 관절을 돌린 방향 (+1, -1)
    mouth: np.ndarray     # 기울였을 때 병 윗면 가운데 (로봇 기준). 컵 가운데에서 pull만큼 당긴 곳
    turn6: float          # 6번 관절을 돌린 각도 (부호 포함)
    low: float            # 기울였을 때 병의 가장 낮은 곳 높이
    moved: bool = False   # 기울이는 동안 손끝도 교시한 만큼 옮겨 가는지 (pour.start)

    def there(self) -> list:
        """now에서 기울인 자세까지 이어진 관절 점들."""
        return [*self.carry, *self.tilt[1:]]


def cup_of(spot: Spot, thing: dict) -> body.Post:
    """카메라로 잰 컵 자리 → 둥근 물건. 지나갈 때의 틈은 가장 넓은 곳(widest)으로 본다."""
    return body.Post(thing["name"], spot.x, spot.y, thing.get("widest", thing["half"]), 0.0, spot.top, round=True)


def mouth_in_hand(bottle: Spot, grasp_q, links) -> tuple:
    """(병 윗면 가운데, 밑면 가운데에서 윗면 쪽 단위 방향)을 손끝 좌표계로. 잡은 뒤로 손과 함께 움직인다."""
    top, bottom = body.in_hand(np.array([[bottle.x, bottle.y, bottle.top], [bottle.x, bottle.y, bottle.table]]), grasp_q, links)
    return top, (top - bottom) / np.linalg.norm(top - bottom)


def lean(q, axis, links) -> float:
    """자세 q에서 병이 위에서 기운 각도."""
    a = joint_path.frame(q, links)[1] @ axis
    return math.acos(max(-1.0, min(1.0, float(a[2]))))


def turn_for(now, axis, side: int, angle: float, links) -> float | None:
    """병이 angle만큼 기울 때까지 6번 관절을 side 쪽으로 돌릴 각도 (부호 포함). 손을 위에서 보아 돌려도 같다. 반 바퀴 안에 안 되면 None."""
    q = np.asarray(now, float)

    def at(d):
        t = q.copy()
        t[5] += side * d
        return lean(t, axis, links)
    if at(math.pi) < angle:
        return None
    lo, hi = 0.0, math.pi
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if at(mid) < angle else (lo, mid)
    return side * hi


def _yaw(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _over(now, r, d: float, held, mouth, cup: body.Post, c: dict, links, to):
    """손 방향 r로 세운 채 컵 옆에 선 관절과, 6번 관절을 d만큼 돌린 관절. 기울였을 때 병 윗면 가운데가 to(보통 컵 가운데)에서 pull만큼 기우는 반대쪽에,
    병의 가장 낮은 곳이 컵 테두리보다 above 위에 오도록 손끝 자리를 고친다. 손끝 자리만 바꾸면 병의 점들이 그만큼 그대로 옮겨지므로 몇 번이면 맞는다. 닿지 않으면 None.
    기우는 쪽 = 6번을 돌릴 때 윗면 가운데가 옆으로 움직인 방향 (세운 때 → 기울인 때)."""
    p, seed = np.array([cup.x, cup.y, cup.top + c["above"] + 0.10]), np.asarray(now, float)
    pull = float(c.get("pull", 0.0))
    for _ in range(6):
        q = joint_path.reach(seed, p, r, links)
        if q is None:
            return None
        t = q.copy()
        t[5] += d
        pt, rt = joint_path.frame(t, links)
        m, low = pt + rt @ mouth, float((held @ rt.T + pt)[:, 2].min())
        p0, r0 = joint_path.frame(q, links)
        way = (m - (p0 + r0 @ mouth))[:2]
        way = way / max(float(np.linalg.norm(way)), 1e-9)
        aim = np.asarray(to) - pull * way
        err = np.array([aim[0] - m[0], aim[1] - m[1], cup.top + c["above"] - low])
        if np.abs(err).max() < 5e-4:
            return q, t, m, low
        p, seed = p + err, q
    return None


def _tilt(q, d: float, c: dict) -> list:
    n = max(1, math.ceil(abs(d) / c["step"]))
    return [q + np.r_[0, 0, 0, 0, 0, d * i / n] for i in range(n + 1)]


def room(now, points, cfg: dict, held) -> float:
    """길을 가는 동안 그리퍼·카메라·손목과 쥔 병이 옆 물건, 금지 구역, 바닥(side.floor)에서 떨어진 가장 작은 거리 (m). 클수록 여유 있는 길."""
    from bedside_core.safety.joint_path import split
    links, side = cfg["limits"]["links"], cfg["side"]
    parts = np.concatenate([np.concatenate([body.skin(b, 0.015) for b in boxes]) for boxes in cfg["body"].values()])
    least = float("inf")
    for q in split(now, points, 0.035):
        p, r = joint_path.frame(q, links)
        arm, load = parts @ r.T + p, held @ r.T + p
        least = min(least, float(arm[:, 2].min()) - side["floor"])
        for at in (arm, load):
            for o in cfg.get("others", ()):
                least = min(least, float(body.distance(at, o).min()))
            for x in cfg["limits"].get("forbidden_boxes", ()):
                e = np.maximum(np.asarray(x["min"], float) - at, at - np.asarray(x["max"], float))
                least = min(least, float((np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0)).min()))
    return least


def travel(path) -> float:
    """관절이 도는 양의 합 (rad). 작을수록 덜 돌아가는 길."""
    q = np.asarray(path, float)
    return float(np.abs(np.diff(q, axis=0)).sum())


def _tilt_from(q, t, start, r, d: float, c: dict, links) -> list | None:
    """기울인 자세 t(q에서 6번만 돌린 것)의 손끝에서 start만큼 떨어진 곳에 세우고 서서, 기울이면서 곧게 t로 옮겨 가는 관절 점들. 닿지 않으면 None."""
    p1 = joint_path.frame(t, links)[0]                 # 6번 관절 축이 손끝에서 1mm쯤 비껴 있어 q의 손끝과 조금 다르다
    p0 = p1 + start
    at = joint_path.line(q, p0, links)
    if at is None:
        return None
    at, n = at[-1], max(1, math.ceil(max(abs(d) / c["step"], float(np.linalg.norm(start)) / 0.01)))
    out = [at]
    for i in range(1, n + 1):
        seed = out[-1] + np.r_[0, 0, 0, 0, 0, d / n]
        at = joint_path.reach(seed, p0 + (p1 - p0) * i / n, r @ _yaw(d * i / n), links)
        if at is None:
            return None
        out.append(at)
    return out


def plan(now, held, mouth, cup: body.Post, cfg: dict, every: bool = False):
    """검사를 모두 통과한 붓는 길 가운데 가장 나은 것: 여유(room)가 side.pour.room_step 단위로 큰 것, 같으면 관절을 덜 도는 것.
    기울이기 시작할 자리(start)나 교시한 방향(az)이 있으면 그것을 지키는 길이 먼저다.
    now: 병을 들어 올린 관절, held: 쥔 병의 점들 (body.in_hand), mouth: mouth_in_hand의 (윗면, 방향). 없으면 NoWay(처음 이유).
    every: 통과한 것 전부를 좋은 것부터 [(Pour, 여유, 관절)]로."""
    c, links, lim = cfg["side"]["pour"], cfg["limits"]["links"], cfg["limits"]
    cfg = {**cfg, "others": [o for o in cfg.get("others", ()) if o.name != cup.name] + [cup]}       # 컵은 언제나 피할 물건이다
    now, r0, whys, good, kept = np.asarray(now, float), joint_path.frame(now, links)[1], [], [], {}
    mouth, axis = mouth
    # 직접교시한 값 (pour_taught.py). 로봇에서 컵을 보는 방향이 앞(x)인 좌표. 없으면 입구는 컵 가운데, 기울이는 동안 손끝은 제자리
    ahead = math.atan2(cup.y, cup.x)
    aim = np.array([cup.x, cup.y]) + _yaw(ahead)[:2, :2] @ np.asarray(c.get("aim", (0.0, 0.0)), float)
    start = _yaw(ahead) @ np.asarray(c.get("start", (0.0, 0.0, 0.0)), float)
    base = math.remainder(c["az"] + ahead - math.atan2(r0[1, 2], r0[0, 2]), 2 * math.pi) if "az" in c else 0.0
    for side in c["sides"]:
        d = turn_for(now, axis, side, c["angle"], links)
        if d is None:
            whys.append("병을 그만큼 기울일 수 없어요")
            continue
        for turn, slide in [(base + t, s) for t in c["turns"] for s in ((True, False) if start.any() else (False,))]:
            got = _over(now, _yaw(turn) @ r0, d, held, mouth, cup, c, links, aim)
            if got is None:
                whys.append("팔이 닿지 않아요")
                continue
            q, t, m, low = got
            tilt = _tilt_from(q, t, start, _yaw(turn) @ r0, d, c, links) if slide else _tilt(q, d, c)
            if tilt is None or np.abs(tilt[-1] - t).max() > (1e-3 if slide else 1e-9):
                whys.append("팔이 닿지 않아요")
                continue
            q = tilt[0]
            carry, why = put_back._carry(now, q, cfg, held)
            why = why or joint_path.check(q, tilt[1:], lim) or guard(q, tilt[1:], cfg, None, held)
            if why:
                whys.append(why)
                continue
            w = Pour(carry if np.abs(carry[0] - now).max() < 1e-9 else [now, *carry], tilt, turn, side, m, d, low, slide)
            path = w.there()
            good.append((w, room(path[0], path[1:], cfg, held), travel(path)))
            kept[id(w)] = (start.any() and not slide, round(abs(turn - base), 6) if "az" in c else 0.0)
    if not good:
        raise no_way(whys, "컵에 붓기")
    good.sort(key=lambda g: (*kept[id(g[0])], -math.floor(g[1] / c["room_step"] + 1e-9), g[2]))
    return good if every else good[0][0]


class Pouring:
    """SideRun으로 잡아 올린 병을 붓고 들어 올린 자리로 돌아온다. 감시(힘, 속도, 멈춤, 묻기)는 SideRun 그대로다.
    run.pick()이 ""를 돌려준 뒤 pour()를 부르고, 그다음 run.leave()로 제자리에 내려놓는다. 멈춘 채로 끝났으면 back()으로 온 길을 거꾸로 간 뒤 leave()."""

    def __init__(self, run: SideRun, p: Pour, hold_s: float, rec=None):
        self.run, self.p, self.hold_s, self.rec = run, p, hold_s, rec
        self.cup = None                                    # 컵 (body.Post). for_episode가 넣는다
        self.path = [np.asarray(q, float) for q in p.there()]

    def _event(self, name: str, **kw) -> None:
        if self.rec:
            self.rec.event(name, **kw)

    def pour(self) -> str:
        return self.run.then(self._pour)

    def back(self) -> str:
        """지금 선 자리에서 붓는 길을 거꾸로 들어 올린 자리(now)까지. 이미 거기 있으면 아무것도 하지 않는다."""
        return self.run.then(self._back)

    def _pour(self) -> None:
        run = self.run
        if run.leg != LEGS[-1] or not run.held:
            raise Halt("병을 들어 올린 뒤에만 부어요")
        if np.abs(np.asarray(run.arm.joints(), float) - self.path[0]).max() > run.c["loop"]["start_tol"]:
            raise Halt("들어 올린 자리가 아니에요")
        run._go(self.p.carry[1:], "컵 옆으로 옮기기")
        self._event("pour_tilt")
        self._tilt(self.p.tilt[1:], "병 기울이기")
        end = time.monotonic() + self.hold_s
        while time.monotonic() < end:
            run._stop_if()
            time.sleep(run.c["loop"]["poll_s"])
        self._event("pour_upright")
        self._tilt(self.p.tilt[-2::-1], "병 세우기")
        run._go(self.p.carry[-2::-1], "들어 올린 자리로")
        self._event("pour_done")

    def _tilt(self, points, text: str) -> None:
        self.run.tilting = True
        try:
            self.run._go(points, text)
        finally:
            self.run.tilting = False

    def _back(self) -> None:
        now = np.asarray(self.run.arm.joints(), float)
        k = int(np.abs(np.array(self.path) - now).max(1).argmin())
        if np.abs(self.path[k] - now).max() > self.run.c["side"]["strayed"]:
            raise Halt("붓는 길에서 벗어나 있어요. 직원이 확인해 주세요")
        back = self.path[:k][::-1]
        if back:
            self._tilt(back, "붓는 길을 거꾸로")


def for_episode(run: SideRun, bottle: Spot, cup_spot: Spot, cup_thing: dict, rec=None) -> Pouring:
    """잡아 올린 run에서 붓기 준비. 길이 없으면 NoWay."""
    c, links = run.c, run.c["limits"]["links"]
    grasp_q = run.p.legs["up"][0]
    cup = cup_of(cup_spot, cup_thing)
    p = plan(run.arm.joints(), run.load, mouth_in_hand(bottle, grasp_q, links), cup, c)
    out = Pouring(run, p, c["side"]["pour"]["hold_s"], rec)
    out.cup = cup
    return out


__all__ = ["Pour", "Pouring", "NoWay", "cup_of", "for_episode", "lean", "mouth_in_hand", "plan", "turn_for"]
