"""고정대(블록)에 세운 충전기 어댑터를 손목 카메라로 잰다. 이 파일은 로봇을 움직이지 않는다. 길이 m, 각도 rad, 로봇 베이스 기준.

객체 모델은 쓰지 않는다: 고정대에 세운 충전기를 배운 적이 없어 0.59로만 찾았다 (2026-12-29 실물 사진 1장).
  1. 흰색이면서 책상보다 rise 넘게 높은 덩어리를 찾는다. 블록은 진한 색이라, 빈 책상과 멀티탭은 낮아서 빠진다
  2. 윗면 높이는 깊이로 잰다
  3. 그 높이에 아는 크기(41x26mm)의 상자를 세워 그린 윤곽이 흰 덩어리와 가장 많이 겹치는 자리와 방향을 찾는다
     (깊이만으로 재면 홈에서 방향이 46~108도로 흔들렸다. 윤곽으로는 어느 방향에서 시작해도 30~32도)
애매하면 재지 않고 이유를 낸다 (Unsure).

  tools/robot/arm_run_laptop.sh tools/act/plug_see.py       지금 자세에서 재어 보기만 한다. 그림은 logs/plug_see/
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot"):
    sys.path.insert(0, str(ROOT / _p))
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.side_pick import Spot  # noqa: E402


class Unsure(RuntimeError):
    """충전기를 믿을 만하게 재지 못했다. 이유."""


@dataclass
class Seen:
    x: float
    y: float
    yaw: float                # 긴 쪽의 방향 [0, pi)
    top: float                # 윗면 높이
    fit: float                # 윤곽이 겹친 비율 (0~1)
    around: float             # 옆에 있는 것(블록)의 높이
    outline: np.ndarray       # 사진에 그릴 윤곽


def camera_pose(q, links, hand, tcp: float) -> tuple:
    """(카메라 방향 3x3, 자리). hand: 플랜지→컬러 카메라 보정값 (mm)."""
    p, r = joint_path.frame(q, links)
    return r @ hand[:3, :3], p - r[:, 2] * tcp + r @ hand[:3, 3] / 1000


def _ring(a: float, b: float, c: float, n: int = 5) -> np.ndarray:
    """모서리가 둥근 네모(긴 쪽 절반 a, 짧은 쪽 절반 b)의 둘레."""
    t = np.linspace(0, np.pi / 2, n)
    return np.array([(sx * (a - c) + c * np.cos(o + u), sy * (b - c) + c * np.sin(o + u))
                     for sx, sy, o in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 1.5 * np.pi)) for u in t])


def _pixels(p, k, pose) -> np.ndarray:
    c = (p - pose[1]) @ pose[0]
    return np.c_[c[:, 0] / c[:, 2] * k[0] + k[2], c[:, 1] / c[:, 2] * k[1] + k[3]]


def _hull(v, top: float, ring, body: float, k, pose) -> np.ndarray:
    x, y, a = v
    g = ring @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [x, y]
    return cv2.convexHull(_pixels(np.r_[np.c_[g, np.full(len(g), top)], np.c_[g, np.full(len(g), top - body)]], k, pose).astype(np.float32))[:, 0]


def _fit(mask, at, top: float, thing: dict, k, pose, step: float) -> tuple:
    """(겹친 비율, (x, y, 방향)). 여러 방향에서 시작해 조금씩 옮기며 가장 많이 겹치는 자리."""
    s = thing["plug"]["see"]
    ys, xs = np.nonzero(mask)
    m = 25
    x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
    part = mask[y0:ys.max() + m, x0:xs.max() + m].astype(np.uint8)
    ring, body = _ring(thing["half"], thing["half2"], s["round"]), thing["height"] - thing["plug"]["pin"] - s["neck"]

    def score(v) -> float:
        o = np.zeros_like(part)
        cv2.fillConvexPoly(o, np.round((_hull(v, top, ring, body, k, pose) - [x0, y0]) * 16).astype(np.int32), 1, shift=4)
        return float((o & part).sum() / max(1, (o | part).sum()))
    best = (0.0, None)
    for a in np.arange(0, np.pi, np.pi / 6):
        v, d = (*at, float(a)), step
        b = score(v)
        while d > 0.0004:
            c = max((score(w), w) for w in ((v[0] + i * d, v[1] + j * d, v[2] + t * d * 13) for i in (-1, 0, 1) for j in (-1, 0, 1) for t in (-1, 0, 1)))
            if c[0] > b + 1e-6:
                b, v = c
            else:
                d /= 2
        best = max(best, (b, v), key=lambda t: t[0])
    return best


def find(img, depth_m, k, pose, thing: dict, table: float) -> Seen:
    """사진 한 장에서 충전기 하나. 없거나 둘 이상이거나 애매하면 Unsure. k: (fx, fy, cx, cy)."""
    s = thing["plug"]["see"]
    v, u = np.mgrid[0:depth_m.shape[0], 0:depth_m.shape[1]]
    pts = np.stack([(u - k[2]) / k[0] * depth_m, (v - k[3]) / k[1] * depth_m, depth_m], -1) @ pose[0].T + pose[1]
    z, ok = pts[..., 2] - table, depth_m > 0.1
    hsv, (lo, hi) = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), s["white"]
    white = cv2.inRange(hsv, tuple(lo), tuple(hi)) > 0
    pale = white & ~(ok & (z < s["rise"]))                                      # 낮은 흰 것(멀티탭, 종이)은 뺀다
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    out, e, why = [], s["edge_px"], ""
    for i in range(1, n):
        m = lab == i
        high = m & ok & (z > s["rise"])
        if st[i, 4] < s["min_px"] or high.sum() < 0.5 * st[i, 4]:
            continue
        top = float(np.percentile(pts[..., 2][high], 90))
        if not s["top"][0] <= top - table <= s["top"][1]:
            continue
        x, y, w, h = st[i, :4]
        if min(x, y, m.shape[1] - x - w, m.shape[0] - y - h) < e:
            why = "충전기 같은 것이 화면 끝에 걸려 있어요"
            continue
        near_top = high & (pts[..., 2] > top - 0.02)
        fit, at = _fit(m, np.median(pts[near_top][:, :2], 0), top, thing, k, pose, 0.004)
        if fit < s["fit"]:
            why = f"충전기 모양과 {fit:.0%}만 겹쳐요 (기준 {s['fit']:.0%})"
            continue
        far = np.hypot(pts[..., 0] - at[0], pts[..., 1] - at[1])
        low = ok & (far < s["beside"]) & ~white & (z > 0.01) & (cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        strip = ok & white & (z > 0.015) & (z < s["rise"]) & (far < s["beside"])
        if strip.sum() > st[i, 4]:
            why = "충전기가 멀티탭에 꽂혀 있는 것 같아요"
            continue
        ring, body = _ring(thing["half"], thing["half2"], s["round"]), 1e-4
        out.append(Seen(float(at[0]), float(at[1]), float(at[2] % np.pi), top, fit, float(np.percentile(pts[..., 2][low], 98)) if low.sum() > 30 else table, _hull(at, top, ring, body, k, pose)))
    if len(out) != 1:
        raise Unsure(why if not out and why else "고정대에 세운 충전기를 찾지 못했어요" if not out else f"충전기 같은 것이 {len(out)}개 보여요. 하나만 두세요")
    low = out[0].top - thing["bite"] - s["longer"]                              # 닫은 손끝의 높이
    if out[0].around > low - s["under"]:
        raise Unsure(f"충전기 옆의 물건이 너무 높아요 ({out[0].around * 1000:.0f}mm). 손가락이 {low * 1000:.0f}mm까지 내려갑니다")
    return out[0]


def middle(seen: list, thing: dict, rough: bool = False) -> Seen:
    """여러 장의 가운데 값. 서로 다르면 Unsure. rough: 홈에서 대략 잴 때. 방향은 가까이에서 다시 재므로 더 흔들려도 된다."""
    s = thing["plug"]["see"]
    a = np.array([[o.x, o.y, o.top] for o in seen])
    turn = np.unwrap([2 * o.yaw for o in seen]) / 2                              # 180도 돌려도 같다
    if np.ptp(a[:, :2], axis=0).max() > s["same"] or np.ptp(turn) > s["rough_turn" if rough else "same_turn"]:
        raise Unsure(f"잴 때마다 달라요 (자리 {np.ptp(a[:, :2], axis=0).max() * 1000:.1f}mm, 방향 {math.degrees(np.ptp(turn)):.0f}도)")
    x, y, top = np.median(a, 0).tolist()
    best = max(seen, key=lambda o: o.fit)
    return Seen(x, y, float(np.median(turn) % np.pi), top, min(o.fit for o in seen), max(o.around for o in seen), best.outline)


class Eye:
    """카메라 → 충전기의 Spot. 로봇이 서 있을 때만 부른다. cam: cam.TopicCamera와 같은 모양 (peek(), k)."""

    def __init__(self, cam, k, cfg: dict, hand, tcp: float, keep: Path | None = None):
        self.cam, self.k, self.cfg, self.hand, self.tcp, self.keep = cam, k, cfg, hand, tcp, keep
        self.thing, self.last, self.img = cfg["things"]["adapter"], None, None

    def measure(self, q, rough: bool = False) -> Seen:
        """새 사진 frames장으로 잰다. 로봇이 서 있어야 한다. rough: middle 참고."""
        s = self.thing["plug"]["see"]
        pose, since, end = camera_pose(q, self.cfg["limits"]["links"], self.hand, self.tcp), time.monotonic() + self.cfg["loop"]["settle_s"], time.monotonic() + s["wait_s"]
        shots = []
        while len(shots) < s["frames"]:                                         # 깊이는 장마다 몇 mm씩 흔들린다. 여러 장의 가운데 값으로 재고, 사진은 장마다 따로 맞춰 본다
            if time.monotonic() > end:
                raise Unsure("카메라 사진이 오지 않아요")
            try:
                img, mm, t = self.cam.peek()
            except RuntimeError:                                                # 잠깐 끊긴 것은 기다린다
                t = since
            if t <= since:
                time.sleep(0.01)
                continue
            since = t
            shots.append((img, mm))
        self.img = shots[-1][0]
        deep = np.array([mm for _, mm in shots], float)
        deep[deep == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                     # 모든 장에서 못 잰 점
            deep = np.nan_to_num(np.nanmedian(deep, 0)) * 0.001
        out = [find(img, deep, self.k(), pose, self.thing, s["table"]) for img, _ in shots[::max(1, len(shots) // 5)]]
        self.last = middle(out, self.thing, rough)
        self._save(self.last)
        return self.last

    def spot(self, seen: Seen) -> Spot:
        t = self.thing
        return Spot(seen.x, seen.y, seen.top - t["bite"], seen.yaw, seen.top, seen.top - t["height"])

    def again(self, first: Spot):
        """가까이에서 다시 재는 함수 (SideRun의 aim). 홈에서 잰 자리와 너무 다르면 재지 못한 것으로 본다."""
        def aim(q) -> Spot:
            got = self.spot(self.measure(q))
            far = math.hypot(got.x - first.x, got.y - first.y)
            if far > self.thing["plug"]["see"]["moved"]:
                raise Unsure(f"가까이에서 잰 자리가 홈에서 잰 자리와 {far * 1000:.0f}mm 달라요")
            return got
        return aim

    def _save(self, o: Seen) -> None:
        if self.keep:
            self.keep.mkdir(parents=True, exist_ok=True)
            img = self.img.copy()
            cv2.polylines(img, [np.round(o.outline).astype(np.int32)], True, (0, 0, 255), 1)
            cv2.imwrite(str(self.keep / time.strftime("%Y%m%d_%H%M%S.png")), img)


def told(o: Seen) -> str:
    return f"충전기 ({o.x * 1000:.0f}, {o.y * 1000:.0f})mm, 윗면 {o.top * 1000:.0f}mm, 긴 쪽 {math.degrees(o.yaw):.0f}도, 윤곽 {o.fit:.0%} 겹침, 옆의 블록 {o.around * 1000:.0f}mm"


def real_eye(cfg: dict) -> Eye:
    """켜져 있는 손목 카메라 토픽으로."""
    from bedside_core.config import config_path, load_config
    from cam import TopicCamera
    vis = ROOT / "vision/config"
    hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
    c = TopicCamera()
    return Eye(c, lambda: c.k, cfg, hand, load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"], ROOT / "logs/plug_see")


def main() -> int:
    sys.path[:0] = [str(ROOT / p) for p in ("tools/act", "tools/probe", "ros2_ws/src/bedside_vla")]
    from act_look import Joints
    from bedside_core.config import config_path, load_config
    from fetch_server import thing_config
    cfg = thing_config("adapter", moves=False)
    joints = Joints(load_config(config_path(ROOT, "real.yaml"))["arm"]["id"])
    eye = real_eye(cfg)
    try:
        for _ in range(5):
            print(told(eye.measure(joints.read(), rough=True)), flush=True)
        return 0
    except Unsure as e:
        print("재지 못함:", e)
        return 1
    finally:
        eye.cam.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os
    os._exit(code)
