"""먹여주기에서 팔이 지날 길. 로봇에 명령하지 않는다. ROS 없음, 길이 m, 각도 rad.

홈 → 홀더 위 → 쥐기 → 들기 → 입 쪽으로 돌려 옮기기 → 곧게 다가가 서기. 물러날 때는 온 길을 거꾸로 간다.
손은 늘 누워 있고(그리퍼가 수평) 과자는 손끝에서 stick만큼 앞으로 나온다. 하나라도 어긋나면 고쳐 가지 않고 NoWay(이유)를 낸다.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from bedside_core.config import config_path, load_config
from bedside_core.safety import body, feed, joint_path

FILE = Path(__file__).resolve().parent / "config" / "feeding.yaml"
OUT = ("above", "down", "up", "carry", "near")         # 가는 순서
STEP = 0.0175                                           # 길을 나눠 보는 관절 간격
TURNS = 5.0                                             # 다가갈 방향을 이 간격으로 찾는다 [도]


class NoWay(RuntimeError):
    """가지 않는 이유 (사람에게 그대로 말한다)."""


def settings(root, base: dict | None = None) -> dict:
    """feeding.yaml에 팔의 한계(act.yaml limits)와 그리퍼 모양(side.yaml body)을 붙인 것. base: 금지 구역을 더한 act.yaml 설정."""
    c, act = load_config(FILE), base or load_config(config_path(root, "act.yaml"))
    lim, m = copy.deepcopy(act["limits"]), c["limits"]
    lim["joint_min"], lim["joint_max"] = np.radians(m["joint_min_deg"]).tolist(), np.radians(m["joint_max_deg"]).tolist()
    tilt = math.radians(m["tilt_deg"])
    lim["low"], lim["high"] = {**lim["low"], "tilt": tilt}, {**lim["high"], "tilt": tilt}
    s, g = c["speed"], act["speed"]
    speed = {**g, "joint": min(g["joint"], s["joint"]), "tip": min(g["tip"], s["tip"]), "tip_max": min(g["tip_max"], s["tip_max"])}
    speed["low"] = {**g["low"], "tip": min(g["low"]["tip"], s["tip"]), "tip_max": min(g["low"]["tip_max"], s["tip_max"])}
    force = {**act["force"], **{k: min(act["force"][k], c["force_n"]) for k in ("down", "travel", "total")}}
    return {**c, "limits": lim, "floor": m["floor"], "speed": speed, "near_tip": s["near"], "force": force, "loop": {**act["loop"], "max_s": c["max_s"]},
            "gripper": act["gripper"], "start_joints": act["start_joints"], "body": load_config(config_path(root, "side.yaml"))["body"]}


def flat(az: float) -> np.ndarray:
    """az 쪽을 보고 누운 손 (카메라가 위)."""
    c, s = math.cos(az), math.sin(az)
    return np.array([[-s, 0, c], [c, 0, s], [0, 1.0, 0]])


def tips(points, c: dict) -> list:
    """관절 점마다 과자 끝의 자리."""
    out = []
    for q in points:
        p, r = joint_path.frame(q, c["limits"]["links"])
        out.append(p + r[:, 2] * c["stick"])
    return out


def _to(q, goal, az0: float, az1: float, links, step: float = 0.02):
    """손끝을 goal까지 곧게 옮기며 손을 az0에서 az1로 돌리는 관절 점들. 닿지 않으면 None."""
    p, out = joint_path.frame(q, links)[0], []
    n = max(1, math.ceil(max(float(np.linalg.norm(goal - p)) / step, abs(az1 - az0) / math.radians(4))))
    for i in range(1, n + 1):
        q = joint_path.reach(q, p + (goal - p) * i / n, flat(az0 + (az1 - az0) * i / n), links)
        if q is None:
            return None
        out.append(q)
    return out


def _seeds(home):
    """손을 눕힌 자세를 찾기 시작할 관절각들 (컵을 옆에서 잡는 자세 근처)."""
    yield np.radians([-10.8, 44.4, 118.2, -9.2, -72.0, 93.3])
    yield np.radians([-10.8, 20.0, 110.0, -9.2, -40.0, 93.3])
    yield np.asarray(home, float)


def pick(c: dict) -> dict:
    """홈 → 홀더 위 → 내려가기 → 들기. 길마다 관절 점들."""
    links, h = c["limits"]["links"], c["holder"]
    at, az = np.array(h["at"], float), math.radians(h["az_deg"])
    why = "홀더 자리에 팔이 닿지 않아요"
    for seed in _seeds(c["start_joints"]):
        grasp = joint_path.reach(seed, at, flat(az), links)
        up = None if grasp is None else joint_path.line(grasp, at + [0, 0, h["above"]], links)
        if not up:
            continue
        legs = {"above": [up[-1]], "down": [*up[-2::-1], grasp], "up": up}
        why = bad(c["start_joints"], legs, c)
        if not why:
            return legs
    raise NoWay(why)


def bad(now, legs: dict, c: dict, mouth=None) -> str:
    """길 전체가 안전하면 "", 아니면 이유. mouth를 주면 과자 끝이 입에서 떨어져 있는지도 본다."""
    lim, h, now = c["limits"], c["holder"], np.asarray(now, float)
    post = body.Post("홀더", h["at"][0], h["at"][1], h["radius"], 0.0, h["top"], round=True)
    for name, points in legs.items():
        path = joint_path.split(now, points, STEP)
        held = name not in ("above", "down")                                 # 과자를 들고 있다
        why = joint_path.check(path[0], split(path[0], points, c), lim)
        why = why or body.check(path[0], path[1:], lim["links"], c["body"], c["floor"], None if held else post, h["gap"], walls=lim["forbidden_boxes"])
        if not why and held:
            ends = tips(path, c)
            why = "" if min(p[2] for p in ends) >= c["floor"] else "과자 끝이 테이블에 너무 가까워요"
            why = why or next((f"과자가 금지 구역을 지나요{joint_path.named(x)}" for x in lim["forbidden_boxes"] for p in ends
                               if all(a <= v <= b for v, a, b in zip(p, x["min"], x["max"]))), "")
            if not why and mouth is not None:
                why = feed.clear(ends, mouth, c["stop"]["gap"] - c["stop"]["slack"])[1]
        if why:
            return f"{why} ({name})"
        now = path[-1]
    return ""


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


def offer(mouth, facing, legs: dict, c: dict) -> dict:
    """든 자리(legs["up"]의 끝) → 입 앞. carry: 돌려 옮기기, near: 곧게 다가가기. mouth, facing: bedside_perception.mouth.Mouth의 값."""
    mouth, seat, s = np.asarray(mouth, float), c["seat"], c["stop"]
    if mouth.shape != (3,) or not np.isfinite(mouth).all():
        raise NoWay("입 위치를 확인할 수 없어요")
    if (mouth < seat["min"]).any() or (mouth > seat["max"]).any():
        raise NoWay("앉은 자리가 과자를 드릴 수 있는 곳이 아니에요 (입 " + ", ".join(f"{v * 100:.0f}" for v in mouth) + "cm)")
    links, start, az0, whys = c["limits"]["links"], legs["up"][-1], math.radians(c["holder"]["az_deg"]), []
    for az in directions(facing, c):
        toward = flat(az)[:, 2]
        stop = np.array(feed.stop_point(mouth, s["gap"], c["stick"], toward))
        carry = _to(start, stop - toward * s["run_up"], az0, az, links)
        near = carry and _to(carry[-1], stop, az, az, links, 0.01)
        if not near:
            whys.append("입 앞까지 팔이 닿지 않아요")
            continue
        out = {"carry": carry, "near": near}
        why = bad(start, out, c, mouth)
        if not why:
            return out
        whys.append(why)
    raise NoWay(whys[0])


def back(now, points) -> list:
    """points를 지나온 길을 거꾸로. now는 points의 앞자리(떠난 자세)."""
    return [*points[-2::-1], np.asarray(now, float)]
