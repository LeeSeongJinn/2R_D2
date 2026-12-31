"""멀티탭 구멍 두 개를 손목 카메라로 찾아 꽂을 자리를 잰다. 이 파일은 로봇을 움직이지 않는다. 길이 m, 각도 rad, 로봇 베이스 기준.

학습한 모델은 쓰지 않는다: 늘 같은 멀티탭이고, 구멍은 흰 판의 어두운 원 두 개다.
  1. 구멍 면의 높이(재어 둔 값)로 사진을 바로 위에서 본 그림으로 편다
  2. 둘레가 모두 밝은 어두운 원을 찾는다. 접지 단자나 홈처럼 둥글지 않은 것은 뺀다
  3. 간격과 방향이 맞는 짝이 하나일 때만 그 가운데를 낸다. 아니면 이유를 낸다 (Unsure)
홈에서는 소켓 테두리에 가려 구멍이 하나만 보인다 (2026-12-29 사진). 카메라가 멀티탭 위 22~26cm에서 거의 수직으로 보아야 한다.

  tools/robot/arm_run.sh tools/act/plug_hole.py                   지금 자세에서 재어 본다 (노트북은 arm_run_laptop.sh). 사진은 logs/plug_hole/
  venvs/detect/bin/python tools/act/plug_hole.py --photo logs/plug_hole/*.npz    저장한 사진으로 (로봇, 카메라 없이)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot")]
from plug_see import Unsure, _pixels, camera_pose  # noqa: E402

MM = 0.00025                                                   # 편 그림의 한 칸


@dataclass
class Hole:
    x: float                                                   # 두 구멍의 가운데
    y: float
    turn: float                                                # 적어 둔 방향에서 돌아간 각도
    gap: float
    ends: np.ndarray                                           # 두 구멍 (2, 2)


def flat(img, k, pose, at, high: float, half: float) -> tuple:
    """높이 high의 면을 바로 위에서 본 그림 (가로 베이스 x, 세로 베이스 y)과 사진 안에 있는 칸."""
    n = round(half / MM)
    g = np.arange(-n, n + 1) * MM
    x, y = np.meshgrid(at[0] + g, at[1] + g)
    m = _pixels(np.c_[x.ravel(), y.ravel(), np.full(x.size, high)], k, pose).reshape(*x.shape, 2).astype(np.float32)
    ok = (m[..., 0] >= 0) & (m[..., 0] <= img.shape[1] - 1) & (m[..., 1] >= 0) & (m[..., 1] <= img.shape[0] - 1)
    return cv2.remap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), m, None, cv2.INTER_CUBIC).astype(np.float32), ok


def find(img, k, pose, at, line: float, s: dict) -> Hole:
    """사진 한 장에서 구멍 한 쌍. at: 적어 둔 자리 (x, y), line: 두 구멍이 늘어선 방향, s: top.yaml plug.hole. k: (fx, fy, cx, cy)."""
    n = round((s["r"] + 0.002) / MM)
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    d = np.hypot(xx, yy) * MM
    inn, out, near = d < s["r"] - 0.0004, (d > s["r"] + 0.0005) & (d < s["r"] + 0.0018), d < s["r"] + 0.0018
    ideal = 1 / (1 + np.exp((s["r"] - d) / 0.00035))           # 어두운 원의 본보기
    img, ok = flat(img, k, pose, at, s["high"], s["far"] + s["gap"] / 2 + 0.008)
    score = cv2.filter2D(img, -1, (out / out.sum() - inn / inn.sum()).astype(np.float32), borderType=cv2.BORDER_REPLICATE)
    score[cv2.erode(ok.astype(np.uint8), np.ones((2 * n + 1, 2 * n + 1))) == 0] = 0
    peak = (score > s["dark"]) & (score == cv2.dilate(score, np.ones((17, 17))))
    c, dots = img.shape[0] // 2, []
    for v, u in zip(*np.nonzero(peak)):
        if not (n <= v < img.shape[0] - n and n <= u < img.shape[1] - n):
            continue
        w = img[v - n:v + n + 1, u - n:u + n + 1]
        if np.percentile(w[inn], 90) > np.percentile(w[out], 15) or np.corrcoef(w[near], ideal[near])[0, 1] < s["round"]:
            continue
        q = np.clip(np.median(w[out]) - w, 0, None) * (d < s["r"] + 0.0006)
        q[q < 0.35 * q.max()] = 0
        dots.append((at[0] + (u - c + (q * xx).sum() / q.sum()) * MM, at[1] + (v - c + (q * yy).sum() / q.sum()) * MM))
    pairs = []
    for i, a in enumerate(dots):
        for b in dots[i + 1:]:
            e, mid = np.subtract(b, a), np.add(a, b) / 2
            gap, turn = float(np.hypot(*e)), (math.atan2(e[1], e[0]) - line + math.pi / 2) % math.pi - math.pi / 2
            if abs(gap - s["gap"]) < s["gap_off"] and abs(turn) < s["turn"] and np.hypot(*(mid - at)) < s["far"]:
                pairs.append(Hole(float(mid[0]), float(mid[1]), turn, gap, np.array([a, b])))
    if len(pairs) != 1:
        raise Unsure(f"멀티탭 구멍 두 개를 찾지 못했어요 (둥근 구멍 {len(dots)}개)" if not pairs else f"구멍 같은 짝이 {len(pairs)}개 보여요")
    return pairs[0]


def middle(seen: list, s: dict) -> Hole:
    """여러 장의 가운데 값. 서로 다르면 Unsure."""
    a = np.array([[o.x, o.y] for o in seen])
    if np.ptp(a, axis=0).max() > s["same"]:
        raise Unsure(f"잴 때마다 달라요 ({np.ptp(a, axis=0).max() * 1000:.1f}mm)")
    x, y = np.median(a, 0).tolist()
    return Hole(x, y, float(np.median([o.turn for o in seen])), float(np.median([o.gap for o in seen])), np.median([o.ends for o in seen], 0))


def told(o: Hole, at) -> str:
    return (f"구멍 가운데 ({o.x * 1000:.1f}, {o.y * 1000:.1f})mm, 적어 둔 자리와 ({(o.x - at[0]) * 1000:+.1f}, {(o.y - at[1]) * 1000:+.1f})mm, "
            f"방향 {math.degrees(o.turn):+.1f}도, 간격 {o.gap * 1000:.1f}mm")


def shoot(cfg: dict, frames: int, wait: float) -> tuple:
    """켜져 있는 손목 카메라 토픽에서 새 사진 몇 장과 그때의 카메라 자리. 로봇이 서 있어야 한다."""
    sys.path[:0] = [str(ROOT / p) for p in ("tools/probe", "ros2_ws/src/bedside_vla")]
    from act_look import Joints
    from bedside_core.config import config_path, load_config
    from plug_see import real_eye
    joints, eye = Joints(load_config(config_path(ROOT, "real.yaml"))["arm"]["id"]), real_eye(cfg)
    try:
        q, since, shots, end = joints.read(), time.monotonic() + 0.3, [], time.monotonic() + wait
        while len(shots) < frames:
            if time.monotonic() > end:
                raise Unsure("카메라 사진이 오지 않아요")
            try:
                img, _, t = eye.cam.peek()
            except RuntimeError:
                t = since
            if t <= since:
                time.sleep(0.01)
                continue
            since = t
            shots.append(img)
        if np.abs(np.asarray(joints.read()) - q).max() > 0.001:
            raise Unsure("재는 동안 팔이 움직였어요")
        return shots, eye.k(), camera_pose(q, cfg["limits"]["links"], eye.hand, eye.tcp)
    finally:
        eye.cam.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--photo", nargs="+", type=Path, help="저장한 사진 (.npz)")
    p.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"), help="다른 소켓을 볼 때 그 자리 (m)")
    a = p.parse_args()
    from bedside_core.config import config_path, load_config
    g = load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"]
    s, at, line, bad = g["hole"], a.at or g["socket"][:2], g["socket"][3] + math.pi / 2 + g["pins"], 0
    if a.photo:
        sets = [(f.name, [z["img"]], tuple(z["k"]), (z["r"], z["t"])) for f in a.photo for z in [np.load(f, allow_pickle=False)]]
    else:
        from fetch_server import thing_config
        try:
            shots, k, pose = shoot(thing_config("adapter", moves=False), s["frames"], s["wait_s"])
        except Unsure as e:
            print("재지 못함:", e)
            return 1
        keep = ROOT / "logs/plug_hole"
        keep.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(keep / time.strftime("%Y%m%d_%H%M%S.npz"), img=shots[-1], k=np.asarray(k, float), r=pose[0], t=pose[1])
        sets = [("지금", shots, k, pose)]
    for name, shots, k, pose in sets:
        try:
            print(f"{name}: {told(middle([find(i, k, pose, at, line, s) for i in shots], s), at)}")
        except Unsure as e:
            bad = 1
            print(f"{name}: 재지 못함: {e}")
    return bad


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os
    os._exit(code)
