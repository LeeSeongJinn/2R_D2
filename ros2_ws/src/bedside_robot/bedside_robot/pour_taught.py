"""직접교시한 세 자세(병 잡기, 붓기 시작, 다 기울임)에서 병과 컵 기준의 값만 뽑아 붓기 설정에 넣는다. ROS 없음, 길이 m, 각도 rad.

끌고 간 길은 쓰지 않는다. 길은 side_pick과 pour가 늘 하던 검사(관절, 높이, 바닥, 부딪힘)를 거쳐 새로 만든다. 그래서 손떨림과 돌아간 길은 남지 않고,
병과 컵의 자리가 바뀌어도 쓸 수 있다. 여기서 바꾸는 것은 자세뿐이고 안전 한계, 속도, 힘은 건드리지 않는다.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from bedside_core.safety import body, joint_path

from .side_pick import Spot, facing, post_of

deg = math.degrees


def _wrap(a: float) -> float:
    return math.remainder(a, 2 * math.pi)


def _hand(q, links) -> tuple:
    """(손끝 자리, 방향 3x3, 위에서 본 손 방향, 아래로 숙인 각도, 손끝 축 둘레로 돌아간 각도)."""
    p, r = joint_path.frame(q, links)
    az, tilt = math.atan2(r[1, 2], r[0, 2]), math.asin(max(-1.0, min(1.0, -float(r[2, 2]))))
    f = facing(az, tilt)
    return p, r, az, tilt, math.atan2(float(r[:, 0] @ f[:, 1]), float(r[:, 0] @ f[:, 0]))


def learn(grasp_q, start_q, tilted_q, bottle: Spot, cup, cfg: dict, thing: dict) -> tuple:
    """(교시값, 고친 것들의 글). cup: pour.cup_of의 물건. 쓸 수 없는 자세면 ValueError."""
    links, s, notes = cfg["limits"]["links"], cfg["side"], []

    def fit(what: str, v: float, lo: float, hi: float, k: float, unit: str) -> float:
        out = min(max(v, lo), hi)
        if abs(out - v) * k >= 0.5:
            notes.append(f"{what} {v * k:.0f}{unit} → {out * k:.0f}{unit} (허용 범위로)")
        return out
    # 1. 잡기
    p, r, az, tilt, roll = _hand(grasp_q, links)
    ahead = np.array([math.cos(az), math.sin(az)])
    to = np.array([bottle.x, bottle.y]) - p[:2]
    off, back = float(to @ [-ahead[1], ahead[0]]), float(to @ ahead) / math.cos(tilt)
    if np.hypot(*to) > 0.06 or not bottle.table < p[2] < bottle.top:
        raise ValueError(f"잡는 자세가 병에서 벗어나 있어요 (옆으로 {np.hypot(*to) * 1000:.0f}mm)")
    if abs(off) > 0.003:
        notes.append(f"병이 두 손가락 가운데에서 {abs(off) * 1000:.0f}mm 치우침 → 가운데로")
    if abs(roll) > math.radians(1):
        notes.append(f"손이 옆으로 {abs(deg(roll)):.0f}도 기움 → 똑바로")
    skew = math.remainder(az - bottle.yaw, math.pi / 2)
    if abs(skew) > math.radians(1):
        notes.append(f"병 옆면과 {abs(deg(skew)):.0f}도 비뚤어짐 → 옆면에 똑바로")
    lo, hi = s["turn"] - s["spread"], s["turn"] + s["past"]
    grip = p[2] - math.sin(tilt) * back - bottle.table
    pick = {"turn": fit("들어가는 방향", _wrap(az - skew - math.atan2(bottle.y, bottle.x)), lo, hi, 180 / math.pi, "도"),
            "tilt": fit("숙인 각도", tilt, 0.0, math.radians(60), 180 / math.pi, "도"),
            "back": fit("잡는 깊이(병 가운데에서)", back, 0.0, 0.020, 1000, "mm"),
            "grip": fit("잡는 높이", grip, *thing["body_z"], 1000, "mm")}
    # 2. 붓기. 병은 닫을 때 두 손가락 가운데로 온다
    mid = np.array([bottle.x, bottle.y]) - off * np.array([-ahead[1], ahead[0]])
    top, bottom = ((np.array([[*mid, bottle.top], [*mid, bottle.table]]) - p) @ r)
    axis = (top - bottom) / np.linalg.norm(top - bottom)

    def lean(rot) -> float:
        return math.acos(max(-1.0, min(1.0, float((rot @ axis)[2]))))
    p0, r0, *_ = _hand(start_q, links)
    p1, r1, az1, _, roll1 = _hand(tilted_q, links)
    if lean(r0) > math.radians(20):
        raise ValueError(f"붓기 시작 자세에서 병이 {deg(lean(r0)):.0f}도 기울어 있어요. 20도 안으로 세워 주세요")
    if lean(r1) < math.radians(30):
        raise ValueError(f"다 기울인 자세인데 병이 {deg(lean(r1)):.0f}도만 기울었어요. 30도 넘게 기울여 주세요")
    c = s["pour"]
    far = math.atan2(cup.y, cup.x)
    turn = np.array([[math.cos(far), math.sin(far), 0.0], [-math.sin(far), math.cos(far), 0.0], [0.0, 0.0, 1.0]])      # 로봇 기준 → 컵을 보는 방향이 x
    mouth = p1 + r1 @ top
    aim = turn[:2, :2] @ (mouth[:2] - [cup.x, cup.y])
    if np.hypot(*aim) > 0.12 or np.linalg.norm(p0 - p1) > 0.35:
        raise ValueError(f"병 입구가 컵 가운데에서 {np.hypot(*aim) * 1000:.0f}mm, 붓기 시작 자리가 {np.linalg.norm(p0 - p1) * 1000:.0f}mm 떨어져 있어요. 순서를 확인해 주세요")
    held = (body.shell(post_of(Spot(mid[0], mid[1], bottle.z, az, bottle.top, bottle.table), thing), bottle.table) - p) @ r
    low = float((held @ r1.T + p1)[:, 2].min()) - cup.top                              # pour._over와 같은 기준: 네모난 병의 가장 낮은 모서리
    pouring = {"angle": fit("기울인 각도", lean(r1), 0.0, c["angle"], 180 / math.pi, "도"),
               "side": 1 if roll1 > 0 else -1,
               "az": _wrap(az1 - far),
               "aim": aim.tolist(),
               "start": (turn @ (p0 - p1)).tolist(),
               "above": fit("컵 테두리 위로 띄운 높이", low, c["above"], 0.10, 1000, "mm")}
    return _plain({"pick": pick, "pour": pouring}), notes


def _plain(d):
    return {k: _plain(v) if isinstance(v, dict) else [round(float(x), 4) for x in v] if isinstance(v, list) else v if isinstance(v, int) else round(float(v), 4) for k, v in d.items()}


def use(cfg: dict, taught: dict, bottle: str, pick: bool = False) -> dict:
    """교시값을 넣은 새 설정. 붓기만 넣는다: 잡기는 녹화 때와 똑같이 한다 (2026-12-27 사용자). pick이면 잡는 자세도 교시한 대로. 들어가는 방향의 범위(관절과 벽 때문에 정한 것)는 그대로 두고 먼저 볼 방향만 바꾼다."""
    c = copy.deepcopy(cfg)
    s, a, p = c["side"], taught["pick"], taught["pour"]
    if pick:
        lo, hi = s["turn"] - s["spread"], s["turn"] + s["past"]
        turn = min(max(a["turn"], lo), hi)
        s.update(turn=turn, spread=turn - lo, past=hi - turn, back=a["back"], tilt=[a["tilt"], *s["tilt"]])
        c["things"][bottle]["grip"] = a["grip"]
    s["pour"].update(pull=0.0, angle=min(p["angle"], s["pour"]["angle"]), sides=[p["side"]], az=p["az"], aim=p["aim"], start=p["start"], above=max(p["above"], s["pour"]["above"]))
    return c


def told(t: dict) -> str:
    """사람이 읽을 교시값."""
    a, b = t["pick"], t["pour"]
    return (f"잡기: 아래로 {deg(a['tilt']):.0f}도 숙이고, 책상에서 {a['grip'] * 1000:.0f}mm 높이, 병 가운데에서 {a['back'] * 1000:.0f}mm 앞\n"
            f"  붓기: {deg(b['angle']):.0f}도 기울이고, 입구는 컵 가운데에서 앞으로 {b['aim'][0] * 1000:+.0f}, 왼쪽으로 {b['aim'][1] * 1000:+.0f}mm, 테두리 위 {b['above'] * 1000:.0f}mm")
