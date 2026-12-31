"""접시에 세운 막대 과자를 손목 D435의 깊이만으로 찾는다 (먹여주기). 학습한 모델을 쓰지 않는다. ROS를 import하지 않는다.

먼저 접시를 둘 수 있는 구역(feeding.yaml plate.area)에서 테이블보다 조금 솟은 넓고 평평한 둥근 면을 찾아 접시로 본다 (find_plate).
그 접시 위에는 과자 하나만 선다고 본다. 접시가 거의 납작해 깊이로 테이블과 구별되지 않으면 구역 안의 과자를 바로 찾는다 (find_flat).
접시 둘레 안에서 접시 면보다 rise_m 넘게 솟은 점들의 덩어리가 과자다. 꼭대기 면의 모양으로 자리와 쥘 방향을 잰다.
과자인지 다른 물건인지는 구별하지 못한다. 대신 높이와 꼭대기 크기가 과자와 다르거나, 덩어리가 없거나 둘 이상이면 찾지 않는다 (NotSeen).
길이는 m, 각도는 도, 좌표는 로봇 베이스 기준, T는 base_T_camera(4x4).
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .locate import cloud


class NotSeen(RuntimeError):
    """과자를 찾지 못한 이유."""


@dataclass(frozen=True)
class Plate:
    x: float
    y: float
    radius: float
    top: float           # 접시 윗면 높이
    table: float         # 테이블 면 높이

    def as_dict(self) -> dict:
        return {"at": [self.x, self.y], "radius": self.radius, "top": self.top}


@dataclass(frozen=True)
class Snack:
    x: float
    y: float
    yaw: float           # 꼭대기의 긴 쪽(snack.width) 방향 [도], [-90, 90). feeding.yaml snack.az_deg와 같은 뜻
    top: float           # 꼭대기 높이
    long: float          # 꼭대기의 긴 쪽, 짧은 쪽 길이
    short: float
    plate: Plate | None = None   # 함께 찾은 접시 (look)


def _components(xy: np.ndarray, lo, cell: float, clean: bool = False):
    """위에서 본 점들을 칸으로 나눠 이어진 덩어리마다 점 번호들. clean: 흩어진 칸(깊이 잡음)을 지운 뒤 나눈다."""
    ij = np.floor((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 3, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    if clean:
        grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, label = cv2.connectedComponents(grid, connectivity=8)
    which = label[ij[:, 0], ij[:, 1]]
    return [np.flatnonzero(which == k) for k in range(1, count)]


def find_plate(depth: np.ndarray, K: np.ndarray, T: np.ndarray, plate: dict, c: dict) -> Plate:
    """깊이 한 장(m) → Plate. plate: feeding.yaml plate (area, radius, height). 못 찾으면 NotSeen(이유).
    구역 둘레(반지름만큼 넓힘)의 점 중 가장 많은 높이를 테이블로 보고, 그보다 height(±plate_tol_m) 솟은 면의 덩어리 중 넓이가 접시만 한 것을 찾는다."""
    lo, hi, r = np.asarray(plate["area"]["min"], float), np.asarray(plate["area"]["max"], float), plate["radius"]
    pts = cloud(depth, K, T)
    pts = pts[(pts[:, 0] > lo[0] - r - 0.03) & (pts[:, 0] < hi[0] + r + 0.03) & (pts[:, 1] > lo[1] - r - 0.03) & (pts[:, 1] < hi[1] + r + 0.03)]
    if len(pts) < c["min_plate_points"]:
        raise NotSeen("접시를 둘 곳이 잘 안 보여요")
    z = pts[:, 2]
    n, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.002, 0.002))
    k = int(np.argmax(n))
    table = float(np.median(z[(z >= edges[k]) & (z <= edges[k + 1])]))
    band = min(c["plate_tol_m"], 0.4 * plate["height"])                # 테이블 점이 잡음으로 섞이지 않게 높이의 40% 안
    face = pts[np.abs(pts[:, 2] - table - plate["height"]) <= band]
    if len(face) < c["min_plate_points"]:
        raise NotSeen("접시가 안 보여요")
    want = math.pi * r * r
    found = []
    for idx in _components(face[:, :2], face[:, :2].min(0), c["cell_m"], clean=True):
        if len(idx) < c["min_plate_points"]:
            continue
        xy = face[idx, :2]
        mid = np.median(xy, axis=0)
        cells = len(np.unique(np.floor(xy / c["cell_m"]).astype(int), axis=0)) * c["cell_m"] ** 2
        if not (1 - c["plate_area_tol"]) * want <= cells <= (1 + c["plate_area_tol"]) * want:
            continue
        rad = float(np.percentile(np.linalg.norm(xy - mid, axis=1), 100 - c["edge_pct"]))
        found.append((xy, mid, rad))
    if not found:
        raise NotSeen(f"접시만 한 평평한 면이 없어요 (지름 {2 * r * 100:.0f}cm, 높이 {plate['height'] * 100:.1f}cm)")
    if len(found) > 1:
        raise NotSeen(f"접시 같은 것이 {len(found)}개예요")
    xy, mid, rad = found[0]
    (cx, cy), _ = cv2.minEnclosingCircle(xy.astype(np.float32))      # 과자에 가린 곳이 있어도 둘레로 가운데를 잡는다
    if abs(rad - r) > c["plate_r_tol_m"]:
        raise NotSeen(f"접시 크기가 설정과 달라요 (반지름 {rad * 100:.1f}cm, 설정 {r * 100:.1f}cm)")
    if not (lo[0] <= cx <= hi[0] and lo[1] <= cy <= hi[1]):
        raise NotSeen(f"접시가 둘 수 있는 곳 밖에 있어요 (x {cx * 100:.0f}, y {cy * 100:.0f}cm)")
    top = float(np.median(face[np.linalg.norm(face[:, :2] - [cx, cy], axis=1) <= r - c["rim_m"], 2]))
    return Plate(float(cx), float(cy), r, top, table)


def _rim(plate: dict, n: int = 16) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[plate["at"][0] + plate["radius"] * np.cos(a), plate["at"][1] + plate["radius"] * np.sin(a), np.full(n, plate["top"])]


def in_view(plate: dict, K: np.ndarray, T: np.ndarray, size, edge_px: int) -> bool:
    """접시 둘레가 모두 화면 안에 드는지."""
    p = (_rim(plate) - T[:3, 3]) @ T[:3, :3]
    if (p[:, 2] <= 0.05).any():
        return False
    uv = (p @ K.T)[:, :2] / p[:, 2:3]
    return bool((uv >= edge_px).all() and (uv[:, 0] <= size[0] - edge_px).all() and (uv[:, 1] <= size[1] - edge_px).all())


def measure(depth: np.ndarray, K: np.ndarray, T: np.ndarray, plate: dict, snack: dict, c: dict) -> Snack:
    """깊이 한 장(m) → Snack. 못 찾으면 NotSeen(이유)."""
    h, w = depth.shape
    if not in_view(plate, K, T, (w, h), c["edge_px"]):
        raise NotSeen("접시가 화면에 다 들어오지 않아요")
    pts = cloud(depth, K, T)
    at = np.asarray(plate["at"], float)
    pts = pts[np.linalg.norm(pts[:, :2] - at, axis=1) <= plate["radius"] - c["rim_m"]]
    low = pts[np.abs(pts[:, 2] - plate["top"]) <= c["plate_tol_m"] * 2]
    if len(low) < c["min_plate_points"]:
        raise NotSeen("접시 면이 잘 안 보여요")
    face = float(np.median(low[:, 2]))
    if abs(face - plate["top"]) > c["plate_tol_m"]:                # 카메라 보정이 틀렸거나 접시가 다르다
        raise NotSeen(f"접시 높이가 설정과 달라요 ({face * 100:.1f}cm, 설정 {plate['top'] * 100:.1f}cm)")
    return _standing(pts, face, snack, c, "접시 위에")


def _standing(pts: np.ndarray, face: float, snack: dict, c: dict, where: str) -> Snack:
    """face(받친 면 높이)보다 rise_m 넘게 솟은 점들 중 덩어리 하나를 과자로 잰다. 없거나 둘 이상이면 NotSeen."""
    high = pts[pts[:, 2] > face + c["rise_m"]]
    if len(high) < c["min_points"]:
        raise NotSeen(f"{where} 선 과자가 안 보여요")
    big = [idx for idx in _components(high[:, :2], high[:, :2].min(0), c["cell_m"]) if len(idx) >= c["min_points"]]
    if len(big) > 1:
        raise NotSeen(f"{where} 선 것이 {len(big)}개예요. 과자 하나만 세워 주세요")
    if not big:
        raise NotSeen(f"{where} 선 과자가 안 보여요")
    part = high[big[0]]

    top = float(np.percentile(part[:, 2], 98))
    if abs(top - snack["top"]) > c["top_tol_m"]:
        raise NotSeen(f"선 것의 높이가 과자와 달라요 ({top * 100:.0f}cm, 과자 {snack['top'] * 100:.0f}cm)")
    band = part[part[:, 2] >= top - c["top_band_m"], :2]
    if len(band) < c["min_top_points"]:
        raise NotSeen("과자 꼭대기가 잘 안 보여요")
    mid = np.median(band, axis=0)
    vals, vecs = np.linalg.eigh(np.cov((band - mid).T))                # 주축. 깊이 잡음에 튀는 점이 있어 끝은 분위수로 잰다
    axes = vecs[:, ::-1].T                                               # 긴 쪽, 짧은 쪽
    q = (band - mid) @ axes.T
    lo3, hi3 = np.percentile(q, c["edge_pct"], axis=0), np.percentile(q, 100 - c["edge_pct"], axis=0)
    lo, sh = (hi3 - lo3) * c["edge_scale"]
    long = axes[0]
    tol = c["size_tol_m"]
    if lo > snack["width"] + tol or sh > snack["thick"] + tol or lo < snack["width"] - c["size_under_m"]:
        raise NotSeen(f"꼭대기 크기가 과자와 달라요 ({lo * 100:.1f}×{sh * 100:.1f}cm, 과자 {snack['width'] * 100:.1f}×{snack['thick'] * 100:.1f}cm)")
    if lo - sh < c["sure_m"]:
        raise NotSeen("과자가 어느 쪽으로 서 있는지 모르겠어요")
    yaw = (math.degrees(math.atan2(long[1], long[0])) + 90) % 180 - 90
    x, y = mid + ((lo3 + hi3) / 2) @ axes
    return Snack(float(x), float(y), float(yaw), top, float(lo), float(sh))


def _apart_deg(a: float, b: float) -> float:
    d = (a - b) % 180
    return min(d, 180 - d)


def settled(got, c: dict) -> Snack:
    """여러 장이 서로 still_m, still_deg 안이면 평균."""
    xy = np.array([[s.x, s.y] for s in got])
    if np.linalg.norm(xy - xy.mean(0), axis=1).max() > c["still_m"]:
        raise NotSeen("과자 자리가 흔들려요")
    ref = got[0].yaw
    if max(_apart_deg(s.yaw, ref) for s in got) > c["still_deg"]:
        raise NotSeen("과자 방향이 흔들려요")
    yaw = ref + float(np.mean([((s.yaw - ref + 90) % 180) - 90 for s in got]))
    plates = [s.plate for s in got if s.plate is not None]
    plate = None if not plates else Plate(*(float(np.mean([getattr(p, k) for p in plates])) for k in ("x", "y", "radius", "top", "table")))
    return Snack(float(xy[:, 0].mean()), float(xy[:, 1].mean()), (yaw + 90) % 180 - 90, float(np.mean([s.top for s in got])),
                 float(np.mean([s.long for s in got])), float(np.mean([s.short for s in got])), plate)


def find(shot, c: dict) -> Snack:
    """frames장을 잇달아 재서 맞으면 돌려준다. 한 장이라도 못 찾으면 처음부터 센다. timeout_s를 넘으면 NotSeen. shot() → Snack 또는 NotSeen."""
    got, end, why = deque(maxlen=c["frames"]), time.monotonic() + c["timeout_s"], "접시 위에 선 과자가 안 보여요"
    while time.monotonic() < end:
        try:
            got.append(shot())
        except NotSeen as e:
            got.clear()
            why = str(e)
            continue
        if len(got) == c["frames"]:
            try:
                return settled(got, c)
            except NotSeen as e:
                why = str(e)
    raise NotSeen(why)


def area_in_view(area: dict, z: float, K: np.ndarray, T: np.ndarray, size, edge_px: int) -> bool:
    """구역의 네 모서리(높이 z)가 모두 화면 안에 드는지."""
    lo, hi = area["min"], area["max"]
    p = (np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]) - T[:3, 3]) @ T[:3, :3]
    if (p[:, 2] <= 0.05).any():
        return False
    uv = (p @ K.T)[:, :2] / p[:, 2:3]
    return bool((uv >= edge_px).all() and (uv[:, 0] <= size[0] - edge_px).all() and (uv[:, 1] <= size[1] - edge_px).all())


def _grown(masks, shape, px: int) -> np.ndarray:
    """윤곽들을 합쳐 px만큼 넓힌 것 (H, W) bool."""
    out = np.zeros(shape, np.uint8)
    for m in masks:
        out |= np.asarray(m, bool).astype(np.uint8)
    return cv2.dilate(out, np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def find_flat(depth: np.ndarray, K: np.ndarray, T: np.ndarray, plate: dict, snack: dict, c: dict, seen=None) -> Snack:
    """높이가 거의 없는 접시: 깊이로는 접시가 테이블과 구별되지 않아, 구역(plate.area) 안에서 테이블 위로 솟은 과자를 바로 찾는다.
    seen: (과자 윤곽들, 다른 물건 윤곽들). 있으면 과자 윤곽 안만 재고, 다른 물건은 구역에 있어도 된다 (2026-12-31 사용자). 모델이 모르는 것(손 등)이 솟아 있으면 전처럼 거부한다.
    접시 자리는 모르므로 돌려주는 Plate는 과자 자리를 가운데로 둔다 (그리퍼가 피할 높이는 테이블 + height라 거의 없다)."""
    lo, hi = np.asarray(plate["area"]["min"], float), np.asarray(plate["area"]["max"], float)
    h, w = depth.shape
    pts = cloud(depth, K, T)
    pad = plate["radius"] + 0.03
    near = pts[(pts[:, 0] > lo[0] - pad) & (pts[:, 0] < hi[0] + pad) & (pts[:, 1] > lo[1] - pad) & (pts[:, 1] < hi[1] + pad)]
    if len(near) < c["min_plate_points"]:
        raise NotSeen("접시를 둘 곳이 잘 안 보여요")
    z = near[:, 2]
    n, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.002, 0.002))
    k = int(np.argmax(n))
    table = float(np.median(z[(z >= edges[k]) & (z <= edges[k + 1])]))
    if not area_in_view(plate["area"], table, K, T, (w, h), c["edge_px"]):
        raise NotSeen("접시를 둘 곳이 화면에 다 들어오지 않아요")
    face = table + plate["height"]
    m = snack["width"] / 2 + 0.01                                       # 구역 끝에 선 과자도 꼭대기가 잘리지 않게
    inside = pts[(pts[:, 0] >= lo[0] - m) & (pts[:, 0] <= hi[0] + m) & (pts[:, 1] >= lo[1] - m) & (pts[:, 1] <= hi[1] + m)]
    if seen is not None:
        return _pointed(depth, K, T, inside_of=lambda p: (p[:, :2] >= lo - m).all(1) & (p[:, :2] <= hi + m).all(1), face=face, table=table, plate=plate, snack=snack, c=c, seen=seen)
    up = inside[:, 2] > face + c["ghost_z_m"]                            # 과자 위 허공에 가끔 생기는 가짜 깊이 점. 손이나 큰 물건처럼 많으면 빼지 않아 아래에서 거부된다
    if up.sum() < c["ghost_points"]:
        inside = inside[~up]
    s = _standing(inside, face, {**snack, "top": face + snack["length"]}, c, "접시를 둘 곳에")
    if not (lo[0] <= s.x <= hi[0] and lo[1] <= s.y <= hi[1]):
        raise NotSeen(f"과자가 둘 수 있는 곳 밖에 있어요 (x {s.x * 100:.0f}, y {s.y * 100:.0f}cm)")
    return Snack(s.x, s.y, s.yaw, s.top, s.long, s.short, Plate(s.x, s.y, plate["radius"], face, table))


def _pointed(depth, K, T, inside_of, face: float, table: float, plate: dict, snack: dict, c: dict, seen) -> Snack:
    """모델이 과자라고 한 화소의 깊이만 잰다."""
    snacks, others = seen
    if not len(snacks):
        raise NotSeen("과자가 안 보여요")
    solid = _grown(others, depth.shape, 0)
    mine = _grown(snacks, depth.shape, c["seen_px"]) & ~solid
    calm = lambda p: p if (p[:, 2] > face + c["ghost_z_m"]).sum() >= c["ghost_points"] else p[p[:, 2] <= face + c["ghost_z_m"]]  # noqa: E731  허공의 가짜 점
    rest = cloud(np.where(mine | _grown(others, depth.shape, c["other_px"]), 0, depth), K, T)
    rest = calm(rest[inside_of(rest)])
    rest = rest[rest[:, 2] > face + c["rise_m"]]
    s = bad = None
    for m in (mine, _grown(snacks, depth.shape, 0) & ~solid):            # 넓힌 윤곽에 옆의 점이 섞여 못 재면 과자 윤곽 그대로 다시
        try:
            s = _standing(calm(cloud(np.where(m, depth, 0), K, T)), face, {**snack, "top": face + snack["length"]}, c, "접시에")
            break
        except NotSeen as e:
            bad = bad or e
    if s is not None:                                                    # 과자에 붙은 점은 과자 가장자리에서 번진 깊이다. 손은 이보다 멀리까지 이어져 남는다
        a = math.radians(s.yaw)
        q = np.abs((rest[:, :2] - [s.x, s.y]) @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]))
        rest = rest[np.linalg.norm(np.maximum(q - [s.long / 2, s.short / 2], 0), axis=1) > c["skirt_m"]]
    lumps = [i for i in _components(rest[:, :2], rest[:, :2].min(0), c["cell_m"]) if len(i) >= c["min_points"]] if len(rest) else []
    if lumps:
        p = rest[max(lumps, key=len)]
        x, y, up = np.median(p[:, 0]) * 100, np.median(p[:, 1]) * 100, (p[:, 2].max() - table) * 100
        raise NotSeen(f"과자 둘레에 모르는 것이 있어요 (앞 {x:.0f}, {'왼쪽' if y >= 0 else '오른쪽'} {abs(y):.0f}cm, 높이 {up:.0f}cm). 손이나 다른 물건을 치워 주세요")
    if s is None:
        raise bad
    lo, hi = plate["area"]["min"], plate["area"]["max"]
    if not (lo[0] <= s.x <= hi[0] and lo[1] <= s.y <= hi[1]):
        raise NotSeen(f"과자가 앞 {s.x * 100:.0f}, {'왼쪽' if s.y >= 0 else '오른쪽'} {abs(s.y) * 100:.0f}cm에 있어 집을 수 없어요. 접시를 앞 {lo[0] * 100:.0f}~{hi[0] * 100:.0f}, "
                      f"오른쪽 {-lo[1] * 100:.0f}~왼쪽 {hi[1] * 100:.0f}cm 안으로 옮겨 주세요")
    return Snack(s.x, s.y, s.yaw, s.top, s.long, s.short, Plate(s.x, s.y, plate["radius"], face, table))


def look(depth: np.ndarray, K: np.ndarray, T: np.ndarray, plate: dict, snack: dict, c: dict, seen=None) -> Snack:
    """깊이 한 장 → 접시를 찾고 그 위의 과자를 찾는다. snack의 꼭대기 높이는 찾은 접시 윗면 + length.
    접시가 flat_below_m보다 낮으면 접시는 찾지 않고 구역 안의 과자를 바로 찾는다 (find_flat)."""
    if plate["height"] < c["flat_below_m"]:
        return find_flat(depth, K, T, plate, snack, c, seen)
    p = find_plate(depth, K, T, plate, c)
    s = measure(depth, K, T, p.as_dict(), {**snack, "top": p.top + snack["length"]}, c)
    return Snack(s.x, s.y, s.yaw, s.top, s.long, s.short, p)
