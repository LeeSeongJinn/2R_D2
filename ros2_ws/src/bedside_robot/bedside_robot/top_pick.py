"""위에서 잡기: 낮고 작은 물건(충전기 머리, 에어팟 케이스). 순서와 감시는 옆에서 잡기(side_pick.SideRun)와 같다. ROS 없음, 길이 m, 각도 rad.

홈 → 물건 위에서 멈춰 다시 재고 → 그 자리에 맞춰 옮기며 손가락을 짧은 쪽에 맞추고 → 곧게 내려가 닫고 → 올린다.
Spot의 뜻이 옆 잡기와 조금 다르다: z는 닫을 때의 손끝 높이, yaw는 위에서 본 긴 쪽의 방향이다.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bedside_core.korean import josa
from bedside_core.safety import joint_path

from .act_run import overs
from .side_pick import LEGS, Plan, SideRun, Spot, _why_not, by_detour, choose, merge, post_of
from .vla_side import VlaSideRun


class NotApproved(RuntimeError):
    """사람이 아직 확인하지 않은 한계값을 쓰는 물건."""


def setup(act: dict, side: dict, top: dict, label: str, moves: bool = True) -> dict:
    """물건 이름으로 고른 설정. 위에서 잡는 물건은 관절·높이 범위를 act.yaml(위에서 보는 자세) 것으로 쓴다.
    moves: 실제 팔을 움직이는지. 사람이 승인하지 않은 물건이면 NotApproved (모의와 --check만 moves=False)."""
    from .side_pick import for_thing
    if label in side["things"]:
        c = merge(act, side)
    elif label in top["things"]:
        c = merge(merge(act, {k: v for k, v in side.items() if k not in ("limits", "force", "things")}), top)
    else:
        raise KeyError(f"잡는 방법이 없는 물건입니다: {label} (있는 것: {', '.join([*side['things'], *top['things']])})")
    if moves and not c["things"][label].get("approved", True):
        raise NotApproved(f"{josa(c['things'][label]['name'], '은는')} 한계값을 사람이 아직 승인하지 않아 실제 팔에서 움직이지 않습니다. "
                          f"{'side' if label in side['things'] else 'top'}.yaml의 {label} 값(높이, 관절 범위, 쥐는 힘)을 확인한 뒤 approved를 true로 바꾸세요")
    return for_thing(c, c["things"][label])


def from_top(thing: dict) -> bool:
    return thing.get("from") == "top"


def grasp_z(table: float, top: float, thing: dict) -> float:
    """손끝을 내릴 높이: 꼭대기에서 bite만큼 아래. 테이블에서 over보다 낮게는 가지 않는다."""
    return max(top - thing["bite"], table + thing["over"])


def _flat(t: float) -> np.ndarray:
    return np.array([[np.cos(t), np.sin(t), 0], [np.sin(t), -np.cos(t), 0], [0, 0, -1.0]])


def _above(home, spot: Spot, h: float, angle: float, links, step: float, aside: float = 0.0):
    """물건 위 높이 h에서 수직으로, 손가락이 angle 쪽으로 벌어진 관절. 홈의 손목 방향에서 조금씩 돌려 찾는다. 닿지 않으면 None.
    aside: 카메라의 반대쪽으로 이만큼 비켜선다 (카메라가 손끝 옆에 달려 있어, 긴 물건은 바로 위에서 보면 화면 끝에 걸린다)."""
    r = joint_path.frame(home, links)[1]
    yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    at = np.array([spot.x, spot.y, h]) - _flat(angle)[:, 1] * aside
    n = max(1, int(np.ceil(abs(angle - yaw) / step)))
    q = joint_path.reach(home, at, _flat(yaw), links)
    for i in range(1, n + 1):
        q = q if q is None else joint_path.reach(q, at, _flat(yaw + (angle - yaw) * i / n), links)
    return q


def plan(spot: Spot, thing: dict, cfg: dict, old: Plan | None = None, ok=None, avoid=(), flip: bool = False, turns=None) -> Plan:
    """검사를 모두 통과한 길. old가 있으면 그 far의 끝(지금 선 자리)에서 이어 가는 길. 없으면 NoWay. flip: 손목을 반대로(180도) 돌린 쪽부터 찾는다.
    ok, avoid: side_pick.choose 참고. turns: 짧은 쪽에서 손을 이만큼 돌려 잡는 것들 (없으면 side.turns). 앞의 것이 안 될 때 다음 것을 쓴다."""
    s, links, home = cfg["side"], cfg["limits"]["links"], np.asarray(cfg["start_joints"], float)
    across, grasp, whys = spot.yaw + np.pi / 2, np.array([spot.x, spot.y, spot.z]), []

    def starts():
        low = {**cfg, "aim": {**cfg["aim"], "hover": s["hover"]}}           # 다시 재니 몇 mm 더 멀면 조금 더 낮춘다
        if old:
            now = old.legs["far"][-1]
            for front in overs(now, SimpleNamespace(x=spot.x, y=spot.y, angle=across + old.turn), low):
                yield old.turn, list(old.legs["far"]), [now, *front]
            return
        r = joint_path.frame(home, links)[1]
        yaw = float(np.arctan2(r[1, 0], r[0, 0]))
        near = (across - yaw + np.pi / 2) % np.pi - np.pi / 2               # 손가락은 앞뒤가 같아 180도는 같은 방향
        half = (near, near - np.sign(near or 1.0) * np.pi)
        for skew in s["turns"] if turns is None else turns:
            for turn in half[::-1] if flip else half:
                for h in s["hover"]:
                    q = _above(home, spot, h, yaw + turn + skew, links, cfg["aim"]["turn_step"], s.get("aside", 0.0))
                    if q is None:
                        continue
                    for front in overs(q, SimpleNamespace(x=spot.x, y=spot.y, angle=across + skew), low) if s.get("aside") else ([q],):
                        yield skew, list(joint_path.split(home, [q], 0.05)), [q, *front]

    blocked: list = []

    def found():
        for skew, far, front in starts():
            down = joint_path.line(front[-1], grasp, links)
            up = down and joint_path.line(down[-1], grasp + [0, 0, s["lift"]], links)
            put = down and joint_path.reach(down[-1], grasp + [0, 0, s["drop"]], joint_path.frame(down[-1], links)[1], links)
            if not up or put is None:
                whys.append("팔이 닿지 않아요")
                continue
            p = Plan(skew, np.pi / 2, grasp, {"far": far, "front": front, "near": [front[-1], *down], "up": [down[-1], *up]}, put, spot.table)
            why = _why_not(p, post_of(spot, thing), cfg, LEGS[1:] if old else LEGS)
            if why:
                whys.append(why)
                blocked.append(p)
            else:
                yield p
        if not old:
            yield from by_detour(blocked, post_of(spot, thing), cfg)
    return choose(found(), whys, thing["name"], cfg, ok, avoid, None if old else lambda p: _why_not(p, post_of(spot, thing), cfg, LEGS[:1]))


class TopRun(SideRun):
    FRONT, NEAR = "위로 맞추기", "곧게 내려가기"

    def _plan(self, spot: Spot) -> Plan:
        return plan(spot, self.thing, self.c, self.p, self.ok, self.avoid)

    def _plan_from(self, spot: Spot, cfg: dict) -> Plan:
        return plan(spot, self.thing, cfg, None, self.ok, self.avoid)


class VlaTopRun(TopRun, VlaSideRun):
    """가까이까지는 모델이, 위에서 다시 재고 잡는 것은 TopRun이 한다."""
