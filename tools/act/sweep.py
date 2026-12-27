"""이 스크립트는 로봇을 움직이지 않는다. 물건을 집어 건네고 돌아올 때 팔·손목·카메라가 지나는 넓이를 계산해 낸다.

python tools/act/sweep.py             # 병, 컵, 충전기, 에어팟
python tools/act/sweep.py bottle
벽이나 기기가 이 넓이 안에 있으면 자리를 재어 ros2_ws/src/bedside_bringup/config/common.yaml의 forbidden_boxes에 적는다. 적으면 그쪽으로는 가지 않는다.
  예: 로봇 오른쪽 60cm에 벽 → forbidden_boxes: [{name: 벽, min: [-0.6, -0.8, -0.005], max: [1.0, -0.60, 1.5]}]   (m, 로봇 바닥 가운데 기준. x 앞, y 왼쪽, z 위)
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fake_episodes as fe
import fetch_server as srv
import fetch_thing as ft
from bedside_core.safety import joint_path

ALL = ("bottle", "bottle_lying", "cup", "cup_lying", "charger", "airpods")


def sweep(label: str, rows: int = 3, cols: int = 4, yaws=(0.0, 0.7)) -> tuple:
    """(부품마다 [가장 작은 xyz, 가장 큰 xyz], 길이 있는 자리 수, 본 자리 수). 놓을 수 있는 곳을 고르게 훑는다."""
    cfg = ft.slow_cfg(srv.thing_config(label, moves=False))
    thing, area, out, ways, seen = cfg["things"][label], cfg["side"]["area"], {}, 0, 0
    top = ft.top_pick.from_top(thing)
    kind, hand = (ft.top_pick, ft.Straight()) if top else (ft.side_pick, ft.Sideways())
    links, r0 = cfg["limits"]["links"], cfg["limits"].get("arm_radius", 0.08)
    for r in np.linspace(area["r"][0] + 0.005, area["r"][1] - 0.005, rows):
        for y in np.linspace(-area["y"], area["y"], cols) * 0.95:
            for yaw in yaws:
                seen += 1
                x, high = math.sqrt(r * r - y * y), fe.fs.TABLE + fe.MAKE[label](0, 0, 0).height
                spot = ft.side_pick.Spot(x, y, ft.top_pick.grasp_z(fe.fs.TABLE, high, thing) if top else ft.side_pick.grip_z(fe.fs.TABLE, high, thing), yaw, high)
                try:
                    p = kind.plan(spot, thing, cfg)
                except ft.side_pick.NoWay:
                    continue
                if hand.lifted(p, cfg):
                    continue
                ways += 1
                there = hand.there(p.legs["up"][-1], cfg)
                back = hand.home(there[-1], cfg)
                for q in np.concatenate([np.atleast_2d(v) for v in (*p.legs.values(), there, *back)])[::2]:
                    at, rot = joint_path.frame(q, links)
                    parts = {n: np.concatenate([[[a[0] if i & 1 else b[0], a[1] if i & 2 else b[1], a[2] if i & 4 else b[2]] for i in range(8)] for a, b in boxes]) @ rot.T + at
                             for n, boxes in cfg["body"].items()}
                    bones = joint_path.bones(q, links)[:4]
                    parts["팔"] = np.concatenate([bones - r0, bones + r0])
                    for n, pts in parts.items():
                        lo, hi = out.setdefault(n, [np.full(3, np.inf), np.full(3, -np.inf)])
                        np.minimum(lo, pts.min(0), out=lo), np.maximum(hi, pts.max(0), out=hi)
    return out, ways, seen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("things", nargs="*", default=ALL)
    a = ap.parse_args()
    print("로봇 바닥 가운데에서 잰 거리 (cm). 벽은 이보다 5cm 넘게 떨어져 있어야 안심할 수 있다 (계산값, 고른 자리만 훑음)")
    with ProcessPoolExecutor() as ex:
        found = list(ex.map(sweep, a.things))
    for t, (out, ways, seen) in zip(a.things, found):
        if not ways:
            print(f"  {t}: 길이 있는 자리가 없어요")
            continue
        lo, hi = {k: v[0] for k, v in out.items()}, {k: v[1] for k, v in out.items()}
        far = [(n, f(d.values(), key=lambda v: v[i])[i], f(d, key=lambda k: d[k][i])) for n, d, i, f in (("오른쪽", lo, 1, min), ("왼쪽", hi, 1, max), ("앞", hi, 0, max), ("뒤", lo, 0, min), ("위", hi, 2, max))]
        print(f"  {t} (자리 {seen}곳 중 {ways}곳): " + ", ".join(f"{n} {abs(v) * 100:.0f} ({who})" for n, v, who in far))
    return 0


if __name__ == "__main__":
    sys.exit(main())
