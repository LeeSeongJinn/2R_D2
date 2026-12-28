"""먹여주기: 사람이 책상 앞 끝 너머 정면에 있을 때, 홀더를 든 뒤 입 앞 준비 자리까지 가는 길(carry) 후보를 비교한다.

이 스크립트는 로봇을 움직이지 않는다. 계산만 한다 (관절 한계, 손끝 범위, 금지 구역, 그리퍼 모양, 과자 끝과 입 거리).
마지막에 곧게 다가가는 구간(near)은 고르는 데 쓰지 않는다. 되는지만 따로 적는다.
한계(feeding.yaml limits, act.yaml limits)는 바꾸지 않는다.

  env -u PYTHONPATH ~/leash_venv/bin/python tools/sim/feed_front.py --n 200
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("bedside_core", "bedside_robot", "bedside_perception"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))

from bedside_core.safety import feed, joint_path  # noqa: E402
from bedside_robot.feeding import path  # noqa: E402

DESK_EDGE = 0.94          # 책상 앞 끝 x (tools/config/sim.yaml table.x, 자로 안 잼)
PERSON = (0.30, 0.60)     # 사용자 (2026-12-28): 책상 앞 끝에서 x로 30cm, 높이 60cm
SPREAD = (0.05, 0.10, 0.05)   # 자리를 이만큼 흔든다 (x, y, z) [m]
FACE_SPREAD = 15.0        # 얼굴 방향을 이만큼 흔든다 [도]


def hand(az: float, roll: float) -> np.ndarray:
    """az 쪽을 보고 누운 손을 내민 축(과자 방향) 둘레로 roll만큼 돌린 것. 과자 끝 자리는 roll로 바뀌지 않는다."""
    c, s = math.cos(roll), math.sin(roll)
    return path.flat(az) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def walk(q, goals, links) -> list | None:
    """[(손끝, 손 방향)]을 차례로 곧게 지나는 관절 점들. 닿지 않으면 None."""
    out = []
    for goal, r0, r1 in goals:
        p = joint_path.frame(q, links)[0]
        n = max(1, math.ceil(float(np.linalg.norm(goal - p)) / 0.02))
        for i in range(1, n + 1):
            t = i / n
            r = _mix(r0, r1, t)
            q = joint_path.reach(q, p + (goal - p) * t, r, links)
            if q is None:
                return None
            out.append(q)
    return out


def _mix(a, b, t):
    """두 손 방향 사이 (az·roll을 따로 섞는다)."""
    return hand(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def joints_way(q0, q1, n: int = 30) -> list:
    return [q0 + (q1 - q0) * (i / n) for i in range(1, n + 1)]


def ways(start, ready, az, links, c, rolls=(0, -10, -20, -30, 10, 20), only: str = "") -> dict:
    """후보 이름 → (돌림, carry 관절 점들 또는 None)."""
    p0 = joint_path.frame(start, links)[0]
    az0 = math.radians(c["holder"]["az_deg"])
    out = {}
    for roll_deg in rolls:
        roll = math.radians(roll_deg)
        a, b, mid = (az0, 0.0), (az, roll), (az, roll)
        up = np.array([p0[0], p0[1], ready[2]])
        fwd = np.array([ready[0], ready[1], p0[2]])
        out[f"곧게 (돌림 {roll_deg:+d}도)"] = roll, walk(start, [(ready, a, b)], links)
        out[f"올린 뒤 앞으로 (돌림 {roll_deg:+d}도)"] = roll, walk(start, [(up, a, mid), (ready, mid, b)], links)
        out[f"앞으로 간 뒤 올림 (돌림 {roll_deg:+d}도)"] = roll, walk(start, [(fwd, a, mid), (ready, mid, b)], links)
        end = joint_path.reach(start, ready, hand(az, roll), links)
        out[f"관절 곧게 (돌림 {roll_deg:+d}도)"] = roll, None if end is None else joints_way(np.asarray(start, float), end)
    return {k: v for k, v in out.items() if only in k}


def margin(points, c) -> tuple:
    """(관절 한계까지 가장 가까운 여유 [도], 그 관절 번호)."""
    q = np.degrees(np.asarray(points))
    lo, hi = np.degrees(c["limits"]["joint_min"]), np.degrees(c["limits"]["joint_max"])
    room = np.minimum((q - lo).min(0), (hi - q).min(0))
    return float(room.min()), int(room.argmin()) + 1


def travel(start, points) -> float:
    """관절이 도는 양의 합 중 가장 큰 관절 [도] (시간과 비례)."""
    q = np.degrees(np.vstack([start, *points]))
    return float(np.abs(np.diff(q, axis=0)).sum(0).max())


def draw(rng, spread=SPREAD):
    x, z = DESK_EDGE + PERSON[0], PERSON[1]
    mouth = np.array([x, 0.0, z]) + rng.uniform(-1, 1, 3) * np.asarray(spread)
    turn = math.radians(180 + rng.uniform(-FACE_SPREAD, FACE_SPREAD))
    return mouth, np.array([math.cos(turn), math.sin(turn), 0.0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--y", type=float, default=SPREAD[1], help="입 좌우(y)를 이만큼 흔든다 [m]")
    ap.add_argument("--only", default="", help="이 글자가 이름에 든 후보만 (예: 올린 뒤)")
    ap.add_argument("--rolls", default="0,-10,-20,-30,10,20", help="손을 내민 축 둘레로 돌려 볼 각도들 [도]")
    a = ap.parse_args()
    c = path.settings(ROOT)
    links, legs = c["limits"]["links"], path.pick(c)
    start = legs["up"][-1]
    top = c["limits"]["high"]["max"][2]
    rng = np.random.default_rng(a.seed)
    rolls = [int(v) for v in a.rolls.split(",")]
    rows: dict = {}
    for k in range(a.n):
        mouth, face = draw(rng, (SPREAD[0], a.y, SPREAD[2]))
        for cap_name, cap in (("입 높이 그대로", None), (f"손끝 {top:.2f} 아래로", top)):
            for az_deg in range(-30, 31, 5):
                az = math.radians(az_deg)
                toward = path.flat(az)[:, 2]
                want = math.degrees(math.atan2(-face[1], -face[0]))
                if abs((az_deg - want + 180) % 360 - 180) > c["stop"]["face_deg"]:
                    continue
                aim = mouth.copy()
                stop = np.array(feed.stop_point(aim, c["stop"]["gap"], c["stick"], toward))
                if cap is not None and stop[2] > cap - 0.005:
                    stop[2] = cap - 0.005
                ready = stop - toward * c["stop"]["run_up"]
                for name, (roll, pts) in ways(start, ready, az, links, c, rolls, a.only).items():
                    key = (cap_name, name)
                    r = rows.setdefault(key, {"ok": 0, "why": {}, "margin": [], "travel": [], "near": 0, "tried": set()})
                    if k in r["tried"]:
                        continue
                    why = "팔이 닿지 않아요" if not pts else path.bad(start, {"carry": pts}, c, mouth)
                    if why:
                        r["why"][why.split(" (")[0]] = r["why"].get(why.split(" (")[0], 0) + 1
                        continue
                    r["tried"].add(k)
                    r["ok"] += 1
                    m, j = margin(pts, c)
                    r["margin"].append(m)
                    r.setdefault("joint", {})[j] = r.get("joint", {}).get(j, 0) + 1
                    r["travel"].append(travel(start, pts))
                    near = walk(pts[-1], [(stop, (az, roll), (az, roll))], links)
                    if near and not path.bad(pts[-1], {"near": near}, c, mouth):
                        r["near"] += 1
    print(f"무작위 자리 {a.n}개: 입 x {DESK_EDGE + PERSON[0]:.2f}±{SPREAD[0]}, y 0±{a.y}, z {PERSON[1]:.2f}±{SPREAD[2]}, 얼굴 로봇 쪽 ±{FACE_SPREAD:.0f}도")
    print("되는 자리 = 다가갈 방향(−30~30도, 5도 간격) 중 하나라도 carry가 모든 검사를 통과한 자리")
    out = sorted(rows.items(), key=lambda kv: (-kv[1]["ok"], -np.mean(kv[1]["margin"] or [-99]), np.mean(kv[1]["travel"] or [999])))
    for (cap_name, name), r in out:
        why = max(r["why"].items(), key=lambda kv: kv[1])[0] if r["why"] else ""
        m = f"여유 평균 {np.mean(r['margin']):4.1f}도 최소 {min(r['margin']):4.1f}도, 가장 많이 도는 관절 {np.mean(r['travel']):5.1f}도, 여유가 적은 관절 {r.get('joint')}" if r["ok"] else ""
        print(f"{r['ok']:4d}/{a.n}  {cap_name:12s} {name:24s} {m}  near도 됨 {r['near']:4d}  {('주로 막힘: ' + why) if why and r['ok'] < a.n else ''}")


if __name__ == "__main__":
    main()
