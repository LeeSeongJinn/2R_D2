"""입을 재는 팔 자세. 로봇에 명령하지 않는다.

  python -m bedside_robot.feeding.look      저장소 맨 위에서. seat 한가운데를 보는 자세를 계산해 보여 준다 (feeding.yaml look.joints_deg에 사람이 옮겨 적는다).
                                             지금 쓰는 look.rise(과자 위에서 손을 눕히며 올리기)는 이것으로 찾지 않았다 (2026-12-28, 작업 로그 먹여주기_시선_감시대체)
"""
from __future__ import annotations

import math

import numpy as np

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path

from . import path

K, SIZE = np.array([[612.0, 0, 424], [0, 612.0, 240], [0, 0, 1]]), (848, 480)       # 손목 카메라의 대략값 (자세를 고를 때만. 잴 때는 카메라가 주는 값을 쓴다)
FAR, SIDE = (0.55, 0.75), 0.09                                                       # 카메라에서 얼굴까지, 입 둘레로 보여야 하는 넓이


def pixel(point, T) -> np.ndarray:
    """로봇 기준 점이 화면 어디에 보이는지. 카메라 뒤면 nan."""
    p = (np.asarray(point, float) - T[:3, 3]) @ T[:3, :3]
    return np.array([np.nan, np.nan]) if p[2] <= 0.1 else (K @ (p / p[2]))[:2]


def corners(seat: dict) -> np.ndarray:
    lo, hi = np.array(seat["min"]), np.array(seat["max"])
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def sees(T, point) -> bool:
    """입이 point에 있을 때 얼굴(눈까지)이 화면 안에 다 들어오는지."""
    right, up = T[:3, 0], np.array([0, 0, 1.0])
    px = np.array([pixel(np.asarray(point) + d, T) for d in (right * SIDE, -right * SIDE, up * 0.12, -up * 0.07)])
    return bool(np.isfinite(px).all() and (px >= 10).all() and (px <= np.array(SIZE) - 10).all())


def way(c: dict) -> list:
    """홈 → 재는 자세의 관절 점들. 적어 둔 자세가 없거나 갈 수 없으면 NoWay.
    look.rise: 과자 위(손끝 아래)로 간 뒤 손을 눕히며 az_deg로 돌리고 z까지 똑바로 올린다. 과자를 든 뒤에도 같은 모양으로 올라와 한 번 더 잰다.
    홈에서 관절을 곧게 섞어 정면 자세로 가면 손끝 높이 한계나 4번 관절에 걸린다 (2026-12-28 계산).
    look.joints_deg: 홈에서 그 자세로 곧장 (사람이 오른쪽 옆에 앉던 때)."""
    lk = c["look"]
    if lk.get("rise"):
        legs = path.pick(c)
        points = [*legs["above"], *path.rise(legs["above"][-1], c)]
    elif lk.get("joints_deg") is not None:
        points = [np.radians(np.asarray(lk["joints_deg"], float))]
    else:
        raise path.NoWay("입을 재는 자세가 정해지지 않았어요 (feeding.yaml look)")
    why = path.bad(c["start_joints"], {"look": points}, c)
    if why:
        raise path.NoWay(why)
    return points


def search(c: dict, hand, tcp: float) -> list:
    """seat 한가운데를 보는 자세들 [(보이는 모서리 수, 관절각)]. 많이 보이는 것부터."""
    links, mid, out = c["limits"]["links"], corners(c["seat"]).mean(0), []
    toward = math.degrees(math.atan2(mid[1], mid[0]))                         # 받침에서 seat 가운데 쪽
    for az in np.radians(np.arange(toward - 40, toward + 41, 10)):
        for far, down in ((f, d) for f in np.arange(FAR[0], FAR[1] + 1e-6, 0.05) for d in np.radians((0, 10, 20, 30))):
            a, b = math.cos(down), math.sin(down)
            r = path.flat(az) @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])      # 손을 down만큼 숙인다
            for seed in path._seeds(c["start_joints"]):
                eye = r @ hand[:3, 3] / 1000 - r[:, 2] * tcp                      # 손끝에서 본 카메라
                q = joint_path.reach(seed, mid - r[:, 2] * far - eye, r, links)
                if q is None or path.bad(c["start_joints"], {"above": [q]}, c):
                    continue
                T = joint_path.camera(q, links, hand, tcp)
                out.append((sum(sees(T, p) for p in corners(c["seat"])) + sees(T, mid), q))
                break
    return sorted(out, key=lambda v: -v[0])


def main() -> None:
    from pathlib import Path
    root = Path.cwd()
    c = path.settings(root)
    hand = np.load(config_path(root, "perception.yaml").parent / "flange_to_cam.npy")
    found = search(c, hand, load_config(config_path(root, "real.yaml"))["arm"]["tcp_length"])
    if not found:
        raise SystemExit("갈 수 있는 자세가 없어요")
    for n, q in found[:5]:
        p, r = joint_path.frame(q, c["limits"]["links"])
        far = np.linalg.norm(corners(c["seat"]).mean(0) - p)
        print(f"보임 {n}/9  joints_deg: {np.degrees(q).round(1).tolist()}  손끝 {p.round(2).tolist()} (입 가운데까지 {far * 100:.0f}cm)  방향 {math.degrees(math.atan2(r[1, 2], r[0, 2])):.0f}도, 숙임 {-math.degrees(math.asin(r[2, 2])):.0f}도")


if __name__ == "__main__":
    main()
