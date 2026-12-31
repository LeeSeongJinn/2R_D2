"""먹여주기에서 팔이 지날 길. 로봇에 명령하지 않는다. ROS 없음, 길이 m, 각도 rad.

접시에 세워 둔 막대 과자(초코바)를 위에서 쥐고 → 똑바로 들어 접시에서 떼고 → 손을 눕히며 올려(재는 자세) → 그 높이로 입 쪽으로 옮기고 → 곧게 다가가 선다.
쥔 과자는 손끝에서 stick만큼 손가락 쪽(손끝 좌표계 z)으로 나온다. 손을 눕히면 입 쪽을 향한다. 하나라도 어긋나면 고쳐 가지 않고 NoWay(이유)를 낸다.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from bedside_core.config import config_path, load_config
from bedside_core.safety import body, feed, joint_path

FILE = Path(__file__).resolve().parent / "config" / "feeding.yaml"
OUT = ("above", "down", "up", "rise", "carry", "near", "turn")      # 가는 순서
FREE = ("above", "down", "look", "back")                    # 과자를 들지 않고 가는 길
STEP = 0.0175                                           # 길을 나눠 보는 관절 간격
TURNS = 5.0                                             # 다가갈 방향을 이 간격으로 찾는다 [도]


class NoWay(RuntimeError):
    """가지 않는 이유 (사람에게 그대로 말한다)."""


def snack_settings(c: dict, at=None, yaw_deg: float | None = None) -> dict:
    """접시와 과자 모양에서 쥘 자리, 들어 올릴 높이, stick(손끝에서 과자 끝까지)을 계산해 붙인다.
    at, yaw_deg: 카메라로 찾은 과자 자리(x, y)와 쥘 방향. 없으면 접시 가운데와 snack.az_deg. 접시(c["plate"])는 찾은 것으로 바꿔 넣은 뒤 부른다."""
    s, p = c["snack"], c["plate"]
    at = p["at"] if at is None else at
    s = {**s, "top": p["top"] + s["length"]}                                # 세운 과자 꼭대기 = 접시 윗면 + 길이
    if yaw_deg is not None:
        s = {**s, "az_deg": float(yaw_deg)}
    deeper = s.get("tip_deeper", 0.0)                                       # 닫을 때 실제 손끝이 계산보다 더 들어가는 길이
    grip = s["top"] - s["grip"] + deeper                                    # 쥘 때 (계산한) 손끝 높이
    stick = s["length"] - s["grip"] + deeper                                         # 손끝에서 아래 끝(입에 닿을 끝)까지
    return {**c, "snack": s, "stick": stick, "grip_at": [float(at[0]), float(at[1]), grip],
            "lift_z": p["top"] + stick + s["clear"]}                       # 아래 끝이 접시보다 clear만큼 위


def settings(root, base: dict | None = None) -> dict:
    """feeding.yaml에 팔의 한계(act.yaml limits)와 그리퍼 모양(side.yaml body)을 붙인 것. base: 금지 구역을 더한 act.yaml 설정."""
    c, act = load_config(FILE), base or load_config(config_path(root, "act.yaml"))
    lim, m = copy.deepcopy(act["limits"]), c["limits"]
    lim["joint_min"], lim["joint_max"] = np.radians(m["joint_min_deg"]).tolist(), np.radians(m["joint_max_deg"]).tolist()
    tilt = math.radians(m["tilt_deg"])
    lim["low"], lim["high"] = {**lim["low"], "tilt": tilt}, {**lim["high"], "tilt": tilt}
    if m.get("low_min_z") is not None:                                     # 먹여주기만 낮게 (feeding.yaml, 2026-12-28 사용자 결정). 다른 일은 act.yaml 그대로
        lim["low"]["min"] = [*lim["low"]["min"][:2], float(m["low_min_z"])]
    if m.get("high_max_x") is not None:                                    # 먹여주기만 앞으로 더 (feeding.yaml, 2026-12-28 사용자 결정)
        lim["high"]["max"] = [float(m["high_max_x"]), *lim["high"]["max"][1:]]
    if m.get("edge_box_top") is not None:                                  # 먹여주기만: 책상 앞 끝 너머 금지 구역(act.yaml) 윗면을 낮춘다 (feeding.yaml, 2026-12-28 사용자 결정)
        lim["forbidden_boxes"] = [{**b, "max": [*b["max"][:2], float(m["edge_box_top"])]} if _edge(b) else b for b in lim["forbidden_boxes"]]
    s, g = c["speed"], act["speed"]
    speed = {**g, "joint": min(g["joint"], s["joint"]), "tip": min(g["tip"], s["tip"]), "tip_max": min(g["tip_max"], s["tip_max"])}
    speed["low"] = {**g["low"], "tip": min(g["low"]["tip"], s["tip"]), "tip_max": min(g["low"]["tip_max"], s["tip_max"])}
    force = {**act["force"], **{k: min(act["force"][k], c["force_n"]) for k in ("down", "travel", "total")}}
    open_above = force.pop("open_above", None)                                      # 과자를 들고 얼굴로 갈 때는 힘 한계를 없애지 않는다. 빈손으로 멀리 지나갈 때만 (run.py _force)
    c, side = snack_settings(c), load_config(config_path(root, "side.yaml"))
    return {**c, "limits": lim, "floor": m["floor"], "speed": speed, "near_tip": s["near"], "force": force, "open_above": open_above, "loop": {**act["loop"], "max_s": c["max_s"]},
            "gripper": act["gripper"], "start_joints": act["start_joints"], "body": side["body"], "space": side["side"]["space"]}


def _edge(box: dict) -> bool:
    """act.yaml의 책상 앞 끝 너머 금지 구역인지 (min [0.92, -0.45, 0.0]). common.yaml의 환자 몸·기기 구역은 건드리지 않는다."""
    return not box.get("name") and np.allclose(box["min"], [0.92, -0.45, 0.0])


def hand(az: float, lay: float = 1.0) -> np.ndarray:
    """az 쪽을 보는 손. lay 0: 손끝이 아래 (위에서 쥐기, 카메라가 az 쪽), 1: 누운 손 (손끝이 az 쪽, 카메라가 위). 그 사이는 손을 눕히는 중.
    그리퍼가 닫히는 방향(x)은 그대로다."""
    c, s = math.cos(az), math.sin(az)
    a = lay * math.pi / 2
    fwd, up = np.array([c, s, 0.0]), np.array([0, 0, 1.0])
    y, z = math.cos(a) * fwd + math.sin(a) * up, -math.cos(a) * up + math.sin(a) * fwd
    return np.column_stack([[-s, c, 0.0], y, z])


def flat(az: float) -> np.ndarray:
    """az 쪽을 보고 누운 손 (카메라가 위)."""
    return hand(az, 1.0)


def tips(points, c: dict) -> list:
    """관절 점마다 과자 끝의 자리."""
    out = []
    for q in points:
        p, r = joint_path.frame(q, c["limits"]["links"])
        out.append(p + r[:, 2] * c["stick"])
    return out


def _to(q, goal, az0: float, az1: float, links, step: float = 0.02, lay0: float = 1.0, lay1: float = 1.0):
    """손끝을 goal까지 곧게 옮기며 손을 az0에서 az1로 돌리고 lay0에서 lay1로 눕히는 관절 점들. 닿지 않으면 None."""
    p, out = joint_path.frame(q, links)[0], []
    n = max(1, math.ceil(max(float(np.linalg.norm(goal - p)) / step, abs(az1 - az0) / math.radians(4), abs(lay1 - lay0) * 90 / 4)))
    for i in range(1, n + 1):
        t = i / n
        q = joint_path.reach(q, p + (goal - p) * t, hand(az0 + (az1 - az0) * t, lay0 + (lay1 - lay0) * t), links)
        if q is None:
            return None
        out.append(q)
    return out


def _seeds(home):
    """쥐는 자세를 찾기 시작할 관절각들 (홈 근처, 위에서 잡는 자세, 컵을 옆에서 잡는 자세 근처)."""
    yield np.asarray(home, float)
    yield np.radians([0.0, 20.0, 100.0, 0.0, 60.0, 0.0])
    yield np.radians([-10.8, 44.4, 118.2, -9.2, -72.0, 93.3])
    yield np.radians([-10.8, 20.0, 110.0, -9.2, -40.0, 93.3])
    yield np.asarray(home, float)


def pick(c: dict) -> dict:
    """홈 → 과자 위 → 내려가 쥐기 → 접시에서 떼도록 똑바로 들기. 길마다 관절 점들. 손끝은 아래, 그리퍼는 과자의 얇은 쪽을 쥔다."""
    links, s = c["limits"]["links"], c["snack"]
    at, az = np.array(c["grip_at"], float), math.radians(s["az_deg"])
    why = "과자 자리에 팔이 닿지 않아요"
    for seed in _seeds(c["start_joints"]):
        grasp = joint_path.reach(seed, at, hand(az, 0.0), links)
        top = None if grasp is None else joint_path.line(grasp, at + [0, 0, s["above"]], links)
        lift = None if grasp is None else joint_path.line(grasp, np.array([at[0], at[1], c["lift_z"]]), links)
        if not top or not lift:
            continue
        legs = {"above": [top[-1]], "down": [*top[-2::-1], grasp], "up": lift}
        why = bad(c["start_joints"], legs, c)
        if not why:
            return legs
    raise NoWay(why)


def rise(q, c: dict, lay0: float = 0.0) -> list:
    """q(과자 위, 손끝 아래)에서 손을 눕히며 재는 자세(look.rise)까지 똑바로 올리는 관절 점들. 닿지 않으면 NoWay."""
    links, r, s = c["limits"]["links"], c["look"]["rise"], c["snack"]
    p = joint_path.frame(q, links)[0]
    out = _to(q, np.array([p[0], p[1], r["z"]]), math.radians(s["az_deg"]), math.radians(r["az_deg"]), links, lay0=lay0, lay1=r.get("lay", 1.0))
    if not out:
        raise NoWay("입을 재는 자리에 팔이 닿지 않아요")
    return out


def bad(now, legs: dict, c: dict, mouth=None) -> str:
    """길 전체가 안전하면 "", 아니면 이유. mouth를 주면 과자 끝이 입에서 떨어져 있는지도 본다."""
    lim, s, b, at, now = c["limits"], c["snack"], c["plate"], c["grip_at"], np.asarray(now, float)
    post = body.Post("과자", at[0], at[1], s["thick"] / 2, math.radians(s["az_deg"]) + math.pi / 2, s["top"], s["width"] / 2)      # 얇은 쪽이 그리퍼가 닫히는 쪽
    bowl = {"name": "접시", "min": [b["at"][0] - b["radius"], b["at"][1] - b["radius"], 0.0], "max": [b["at"][0] + b["radius"], b["at"][1] + b["radius"], b["top"]]}
    for name, points in legs.items():
        path = joint_path.split(now, points, STEP)
        held = name not in FREE                                              # 과자를 들고 있다
        why = joint_path.check(path[0], split(path[0], points, c), lim)
        why = why or body.check(path[0], path[1:], lim["links"], c["body"], c["floor"], None if held else post, s["gap"], walls=[*lim["forbidden_boxes"], bowl])
        why = why or _hits(path[0], path[1:], c)
        if not why and held and name != "up":                                # up: 접시에 선 과자를 똑바로 드는 길. 아래 끝은 처음에 접시에 닿아 있다
            ends = tips(path, c)
            why = "" if min(p[2] for p in ends) >= c["floor"] else "과자 끝이 테이블에 너무 가까워요"
            why = why or next((f"과자가 금지 구역을 지나요{joint_path.named(x)}" for x in lim["forbidden_boxes"] for p in ends
                               if all(a <= v <= b for v, a, b in zip(p, x["min"], x["max"]))), "")
            near = c.get("space", 0.0) + s["width"] / 2                      # 쥔 과자도 책상의 다른 물건에 닿지 않게. 끝점의 틈에 과자 폭의 절반을 더한다
            why = why or next((f"과자가 지나는 길에 {o.name} 있음" for o in c.get("others") or () if float(body.distance(np.array(ends), o).min()) < near), "")
            if not why and mouth is not None:
                why = feed.clear(ends, mouth, c["stop"]["gap"] - c["stop"]["slack"])[1]
        if why:
            return f"{why} ({name})"
        now = path[-1]
    return ""


def homeward(now, c: dict) -> tuple:
    """온 길을 모를 때 (먹이다 멈춘 뒤 프로그램을 다시 켬) 지금 자세에서 홈까지: (물러나는 점들, 홈으로 가는 점들). 없으면 NoWay.
    낮으면 똑바로 올라간다. 높으면 사람 반대쪽으로 곧게 물러난다: 손이 온 방향, 그다음 -x. 입 앞에서 돌린 손목(stop.turn_deg)은 필요하면 먼저 되돌린다.
    가장 짧게 물러나는 것부터. 한계는 먹여주기의 것 그대로다."""
    lim, now, why = c["limits"], np.asarray(now, float), "홈까지 갈 길이 없어요"
    p, r = joint_path.frame(now, lim["links"])
    if p[2] < lim["low"]["max"][2]:
        moves = [np.array([0, 0, z]) for z in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)]
    else:
        came = -r[:, 2] * [1, 1, 0]
        ways = [w / np.linalg.norm(w) for w in (came, np.array([-1.0, 0, 0])) if np.linalg.norm(w) > 0.5 and w[0] < 0]
        moves = [w * d + [0, 0, z] for z in (0.0, -0.01, -0.03) for d in np.arange(0.0, 0.65, 0.05) for w in ways or [np.array([-1.0, 0, 0])]]
    turn = math.radians(c["stop"]["turn_deg"])
    for spin in (0.0, -turn, turn):
        base = now + [0, 0, 0, 0, 0, spin]
        for m in moves:
            first = joint_path.line(base, p + m, lim["links"]) if np.any(m) else []
            if first is None:
                continue
            legs, at, bad = ([base, *first] if spin else first, [np.asarray(c["start_joints"], float)]), now, ""
            for leg in legs:
                if leg and not bad:
                    bad = joint_path.check(at, split(at, leg, c), lim) or body.check(at, leg, lim["links"], c["body"], c["floor"], walls=lim["forbidden_boxes"]) or _hits(at, leg, c)
                    at = leg[-1]
            if not bad:
                return legs
            why = bad
    raise NoWay(why)


def _hits(now, points, c: dict) -> str:
    """책상의 다른 물건(c["others"], body.Post들. 통합 프로그램만 넣는다)에 닿는지. 금지 구역과 틈이 달라 따로 본다."""
    return body.check(now, points, c["limits"]["links"], c["body"], c["floor"], others=c["others"], space=c["space"]) if c.get("others") else ""


def split(now, points, c: dict) -> list:
    return list(joint_path.split(now, points, c["limits"]["first_jump"] * 0.9)[1:])


def directions(facing, c: dict) -> list:
    """과자가 다가갈 방향들 [rad]. 얼굴을 마주 보는 쪽에 가까운 것부터. 너무 어긋난 것은 뺀다."""
    s = c["stop"]
    if math.hypot(facing[0], facing[1]) < 0.5:
        raise NoWay("얼굴이 위나 아래를 보고 있어요. 상체를 세우고 앞을 봐 주세요")
    want = math.degrees(math.atan2(-facing[1], -facing[0]))
    off = lambda a: abs((a - want + 180) % 360 - 180)  # noqa: E731
    out = sorted((a for a in np.arange(s["az_deg"][0], s["az_deg"][1] + 1e-6, TURNS) if off(a) <= s["face_deg"]), key=off)
    if not out:
        raise NoWay("얼굴이 로봇 쪽을 보고 있지 않아요")
    return [math.radians(a) for a in out]


def advice(mouth, c: dict) -> str:
    """잘 되는 자리(seat)로 가려면 앉은 사람이 어느 쪽으로 얼마나 옮기면 되는지. 이미 그 안이면 ""."""
    lo, hi = np.array(c["seat"]["min"]) + 0.02, np.array(c["seat"]["max"]) - 0.02
    d = np.clip(mouth, lo, hi) - np.asarray(mouth, float)
    cm = lambda v: f"{max(5, 5 * round(abs(v) * 20))}cm"  # noqa: E731
    out = [w for v, w in ((d[0], f"{'뒤로' if d[0] > 0 else '앞으로'} {cm(d[0])}"),
                          (d[1], f"{'오른쪽으로' if d[1] > 0 else '왼쪽으로'} {cm(d[1])}")) if abs(v) >= 0.02]      # 앉은 사람은 로봇을 마주 보므로 +y가 오른쪽
    if abs(d[2]) >= 0.02:
        out.append("몸을 세워" if d[2] > 0 else "몸을 낮춰")
    if not out:
        return ""
    return ", ".join(out) + (" 주세요" if abs(d[2]) >= 0.02 else " 옮겨 주세요")


def offer(mouth, facing, start, c: dict) -> dict:
    """start(과자를 들고 손을 눕힌 재는 자세) → 입 앞. carry: 올리고 옮기기, near: 곧게 다가가기.
    손끝은 limits.high의 높이 한계보다 below_top 아래에 둔다. 입이 더 높으면 과자 끝이 입보다 낮게 선다 (앞뒤 거리는 gap 그대로). mouth, facing: bedside_perception.mouth.Mouth의 값."""
    mouth, seat, s = np.asarray(mouth, float), c["find"], c["stop"]
    if mouth.shape != (3,) or not np.isfinite(mouth).all():
        raise NoWay("입 위치를 확인할 수 없어요")
    if (mouth < seat["min"]).any() or (mouth > seat["max"]).any():
        raise NoWay("앉은 자리가 과자를 드릴 수 있는 곳이 아니에요 (입 " + ", ".join(f"{v * 100:.0f}" for v in mouth) + "cm)")
    links, start, whys = c["limits"]["links"], np.asarray(start, float), []
    az0 = math.radians(c["look"]["rise"]["az_deg"])
    top = c["limits"]["high"]["max"][2] - s["below_top"]
    ways = directions(facing, c)
    # 앞으로 가면서 손을 맞추는 대각선 길부터 본다 (2026-12-31 사용자: 제자리에서 정렬하지 않게. 계산: 12~22초 → 8~11초). 얼굴을 마주 보는 쪽에 가까운 셋만
    for az, slant in [*((a, True) for a in ways[:3]), *((a, False) for a in ways)]:
        toward = flat(az)[:, 2]
        stop = np.array(feed.stop_point(mouth, s["gap"], c["stick"], toward))
        stop[2] = min(stop[2], top)                     # 손끝 높이 한계를 넘지 않는다. 과자 끝은 입보다 그만큼 낮고, 앞뒤로는 gap 그대로다
        ready = stop - toward * s["run_up"]
        p0 = joint_path.frame(start, links)[0]
        # 대각선이 안 되면 그 자리에서 먼저 똑바로 올리며 돌리고, 그 높이로 앞으로 간다. 대각선은 방향에 따라 6번 관절이 한계(98도)를 넘는다 (tools/sim/feed_front.py, 2026-12-28)
        up = [] if slant else _to(start, np.array([p0[0], p0[1], ready[2]]), az0, az, links, lay0=c["look"]["rise"].get("lay", 1.0))
        lay = c["look"]["rise"].get("lay", 1.0)
        ahead = _to(start, ready, az0, az, links, lay0=lay) if slant else up and _to(up[-1], ready, az, az, links)
        carry = up + ahead if ahead else None
        near = carry and _to(carry[-1], stop, az, az, links, 0.01)
        if not near:
            whys.append("입 앞까지 팔이 닿지 않아요")
            continue
        turn = _turn(near[-1], s.get("turn_deg", 0.0), c["limits"])
        if turn is None:
            whys.append(f"입 앞에서 손목을 {s['turn_deg']:.0f}도 돌릴 수 없어요 (6번 관절 범위)")
            continue
        out = {"carry": carry, "near": near, **({"turn": turn} if turn else {})}
        why = bad(start, out, c, mouth)
        if not why:
            return out
        whys.append(why)
    raise NoWay(whys[0])


def _turn(q, deg: float, lim: dict, step_deg: float = 5.0):
    """q에서 6번 관절만 deg만큼 돌리는 관절 점들. 손목 축이 손끝 방향이라 과자 끝은 제자리다. 범위에 드는 쪽(+/-) 중 가운데에 가까운 쪽. 안 되면 None, deg 0이면 []."""
    if not deg:
        return []
    lo, hi = lim["joint_min"][5], lim["joint_max"][5]
    ends = [q[5] + math.radians(sgn * deg) for sgn in (1, -1)]
    ends = sorted((e for e in ends if lo <= e <= hi), key=lambda e: abs(e - (lo + hi) / 2))
    if not ends:
        return None
    n = max(1, math.ceil(deg / step_deg))
    return [np.array([*q[:5], q[5] + (ends[0] - q[5]) * i / n]) for i in range(1, n + 1)]


def back(now, points) -> list:
    """points를 지나온 길을 거꾸로. now는 points의 앞자리(떠난 자세)."""
    return [*points[-2::-1], np.asarray(now, float)]
