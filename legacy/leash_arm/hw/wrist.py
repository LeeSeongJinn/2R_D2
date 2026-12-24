"""손목(플랜지)에 달린 카메라로 컵 하나를 찾아 잡는다: 잡기 → 들기 → (놔) 제자리에 내려놓기.
손에 건네주기(hand_over)는 tools/serve_robot.py(시선 웹)만 쓴다: 건네줄 곳으로 천천히 가서, 사람이 위로 들어 올리면 연다.

카메라가 로봇과 함께 움직이므로 '카메라 → 로봇' 변환은 볼 때마다 바뀐다: base_T_cam = base_T_flange · flange_T_cam.
그래서 멈춘 자세에서만 보고, 움직이는 동안은 힘만 감시한다. 이동 중 손은 보지 못한다 → 작업 공간에 사람이 없어야 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

from ..geom import abc_to_yaw, wrap180, yaw_to_abc, zyz_to_R
from ..robot import RobotError
from ..signals import hold_signals
from ..types import Decision, Keypose, Plan, Scene, SceneObject, Step


class PickError(RuntimeError):
    """잡지 않기로 한 이유 (사람에게 그대로 말한다)."""


@dataclass
class Cup:
    name: str
    x: float
    y: float
    top_z: float
    table_z: float
    diameter: float
    conf: float = 1.0
    tip_z: Optional[float] = None        # 티슈: 계산된 손끝 높이
    angle: Optional[float] = None        # 티슈: 손가락이 벌어지는 방향 (로봇 좌표, 도)
    mass: Optional[tuple] = None      # 티슈: 솟은 부분 한가운데 (x, y)
    box: Optional[tuple] = None       # 티슈: 갑 윗면 한가운데 (x, y)

    @property
    def height(self) -> float:
        return self.top_z - self.table_z


# ───────── 계산 (장비 없이 시험 가능) ─────────
def pose_to_T(posx) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = zyz_to_R(posx[3:6]), np.asarray(posx[:3], float)
    return T


def cloud(depth: np.ndarray, K: np.ndarray, T: np.ndarray, box=None, step: int = 1) -> np.ndarray:
    """깊이 그림(mm) → 로봇 좌표 점들 (N, 3). box = [x1, y1, x2, y2]면 그 안만."""
    h, w = depth.shape
    x1, y1, x2, y2 = (0, 0, w, h) if box is None else (int(round(float(v))) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    v, u = np.mgrid[y1:y2:step, x1:x2:step]
    z = depth[y1:y2:step, x1:x2:step].astype(float)
    m = z > 0
    z, u, v = z[m], u[m], v[m]
    p = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
    return p @ T[:3, :3].T + T[:3, 3]


def table_height(pts: np.ndarray, z_range, min_ratio: float = 0.3) -> float:
    """허용 범위 안에서 점이 가장 많은 높이 (2mm 칸) 주변의 중앙값."""
    lo, hi = z_range
    z = pts[:, 2]
    z = z[(z >= lo) & (z <= hi)]
    if z.size < 500:
        raise PickError(f"테이블 면을 찾지 못했어요 (높이 {lo}~{hi}mm에 점 {z.size}개)")
    n, e = np.histogram(z, bins=np.arange(lo, hi + 2, 2.0))
    c = e[int(np.argmax(n))] + 1.0
    near = z[np.abs(z - c) <= 6.0]
    if near.size < min_ratio * len(pts):          # 범위 밖의 진짜 테이블을 두고 엉뚱한 높이를 고르지 않게
        raise PickError(f"테이블 높이가 분명하지 않아요 (z {c:.0f}mm에 점 {near.size / len(pts):.0%}뿐)")
    return float(np.median(near))


def on_table(pts: np.ndarray, w: dict) -> np.ndarray:
    """테이블 구역 안의 점만. 비스듬한 홈에서는 바닥과 옆 책상이 많이 보여 테이블 비율이 29%까지 떨어진다 (2026-12-23 사진)."""
    x1, y1, x2, y2 = w["tissue"]["area"]
    return pts[(pts[:, 0] > x1) & (pts[:, 0] < x2) & (pts[:, 1] > y1) & (pts[:, 1] < y2)]


def fit_circle(xy: np.ndarray) -> tuple:
    """원 맞추기 (중심 x, y, 반지름, 벗어난 정도의 중앙값). 튀는 점은 두 번 걸러 낸다."""
    q = np.asarray(xy, float)
    for _ in range(3):
        c0 = q.mean(0)
        d = q - c0
        sol, *_ = np.linalg.lstsq(np.c_[2 * d, np.ones(len(d))], (d ** 2).sum(1), rcond=None)
        r = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))
        c = c0 + sol[:2]
        e = np.abs(np.linalg.norm(q - c, axis=1) - r)
        keep = e <= max(3 * float(np.median(e)), 1.0)
        if keep.all() or keep.sum() < 20:
            break
        q = q[keep]
    return float(c[0]), float(c[1]), r, float(np.median(e))


def measure_cup(pts: np.ndarray, table_z: float, w: dict, name: str = "cup", conf: float = 1.0) -> Cup:
    """상자 안의 점들 → 컵 윗면 원의 중심, 높이, 지름. 컵 안쪽 바닥이 보여도 윗면 테두리만 쓴다."""
    up = pts[pts[:, 2] > table_z + 15.0]
    if len(up) < 100:
        raise PickError("컵의 거리값이 부족해요. 카메라에서 20cm 넘게 떨어져 있는지 보세요")
    top = float(np.percentile(up[:, 2], 98))
    rim = up[up[:, 2] > top - w["rim_slice_mm"]][:, :2]
    if len(rim) < 40:
        raise PickError("컵 윗면이 잘 안 보여요")
    x, y, r, err = fit_circle(rim)
    cup = Cup(name, x, y, top, table_z, 2 * r, conf)
    ang = np.arctan2(rim[:, 1] - y, rim[:, 0] - x)
    seen = len(np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12))
    if err > w["max_rim_error_mm"] or seen < 8:
        raise PickError(f"컵 윗면이 둥글게 보이지 않아요 (오차 {err:.1f}mm, 둘레 {seen}/12) — 가려졌거나 넘어진 것 같아요")
    for v, key, ko in ((cup.height, "cup_height_range", "높이"), (cup.diameter, "cup_diameter_range", "지름")):
        if not w[key][0] <= v <= w[key][1]:
            raise PickError(f"컵 {ko}가 {v:.0f}mm로 재졌어요. {w[key][0]}~{w[key][1]}mm만 잡아요")
    return cup


def find_red_cup(color, depth, K, T, table_z, w) -> Optional[Cup]:
    """빨간 컵은 색으로 찾는다. 2026-12-23 실물: YOLO-World는 위에서 본 빨간 컵 대신 바닥 구멍을 '종이컵'으로 봤다."""
    import cv2
    h, s, v = cv2.split(cv2.cvtColor(color, cv2.COLOR_BGR2HSV))
    lo, hi, smin, vmin = w["red_hsv"]
    m = (((h <= lo) | (h >= hi)) & (s >= smin) & (v >= vmin)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    big = [i for i in range(1, n) if st[i][4] >= w["red_min_px"]]
    if not big:
        return None
    if len(big) > 1:
        raise PickError(f"빨간 물체가 {len(big)}개예요")
    x, y, bw, bh = (int(q) for q in st[big[0]][:4])
    if min(x, y, m.shape[1] - x - bw, m.shape[0] - y - bh) < 4:
        raise PickError("화면 끝에 걸려 있어요")
    return measure_cup(cloud(np.where(lab == big[0], depth, 0), K, T), table_z, w, "red cup", 1.0)


def crowded(scene: np.ndarray, cup: Cup, w: dict) -> bool:
    """컵 둘레(손가락이 내려갈 자리)에 손끝보다 높은 다른 물건이 있는지."""
    d = np.hypot(scene[:, 0] - cup.x, scene[:, 1] - cup.y)
    tip = max(cup.top_z - w["grasp_dz"], cup.table_z + w["table_clear_mm"])
    return int(((d > cup.diameter / 2 + 12) & (d < w["cup_clear_mm"]) & (scene[:, 2] > tip - 5)).sum()) > 15


def find_tissue(depth, K, T, table_z, w, rough: bool = False) -> Cup:
    """곽티슈에서 나온 티슈의 가장 솟은 모서리 → 집을 곳, 손끝 높이, 손가락 방향 (모서리에 직각). 갑은 잡지 않는다.
    rough: 멀리 비스듬한 홈에서는 얇은 티슈 높이가 같은 자리에서도 21~32mm로 흔들린다 (2026-12-23 실물 7번).
    그때는 갑 위치만 찾고(conf 0.5), 티슈가 충분히 나왔는지는 바로 위로 가서 다시 잴 때 판단한다."""
    from scipy import ndimage
    t = w["tissue"]
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    P = np.stack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth], -1) @ T[:3, :3].T + T[:3, 3]
    z = np.where(depth > 0, P[..., 2], -1e3)
    x1, y1, x2, y2 = t["area"]
    z = np.where((P[..., 0] > x1) & (P[..., 0] < x2) & (P[..., 1] > y1) & (P[..., 1] < y2), z, -1e3)
    lab, n = ndimage.label(ndimage.binary_opening(z > table_z + t["box_height_range"][0], iterations=2))
    boxes, cut = [], False
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 3000:
            continue
        xy = P[m][:, :2]
        if min(np.ptp(xy, axis=0)) >= t["box_min_side_mm"]:
            boxes.append(m)
        elif max(np.ptp(xy, axis=0)) >= t["box_min_side_mm"] * 0.8 and (m[:4].any() or m[-4:].any() or m[:, :4].any() or m[:, -4:].any()):
            cut = True
    if not boxes:
        raise PickError("티슈 갑이 화면 끝에서 잘렸어요. 카메라 창을 보고 갑 전체가 들어오게 옮겨 주세요" if cut else "티슈 갑이 안 보여요")
    if len(boxes) > 1:
        at = ", ".join(f"x {a:.0f} y {b:.0f}" for a, b in (np.median(P[m][:, :2], 0) for m in boxes))
        raise PickError(f"테이블 위에 갑만 한 것이 {len(boxes)}개 있어요 ({at}). 팔이나 다른 물건을 치워 주세요")
    m = boxes[0]
    y, x = np.where(m)
    if min(x.min(), y.min(), m.shape[1] - 1 - x.max(), m.shape[0] - 1 - y.max()) < 4:
        raise PickError("티슈 갑이 화면 끝에 걸려 있어요")
    h, e = np.histogram(z[m], bins=np.arange(z[m].min(), z[m].max() + 2, 2.0))
    c = e[int(np.argmax(h))] + 1.0
    flat = z[m][np.abs(z[m] - c) <= 4]
    top = float(np.median(flat))
    if flat.size < 0.15 * m.sum() or not t["box_height_range"][0] <= top - table_z <= t["box_height_range"][1]:
        raise PickError("티슈 갑 윗면을 찾지 못했어요")
    if rough:
        on = P[m & (np.abs(z - top) <= 6)][:, :2]
        xy = (np.percentile(on, 2, axis=0) + np.percentile(on, 98, axis=0)) / 2
        return Cup("tissue", float(xy[0]), float(xy[1]), top + t["min_rise_mm"], top, 0.0, 0.5, top + t["tip_clear_mm"][0], None)
    lab, n = ndimage.label(ndimage.binary_opening(m & (z > top + 8), iterations=2))
    if not n:
        raise PickError("갑 위로 나온 티슈가 안 보여요")
    q = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    peak = float(np.percentile(z[q], 98))
    qx, qy = np.median(P[q][:, :2], axis=0)               # 눕혀 잡는 끝자리에서는 더 낮은 티슈도 물 수 있다
    need = w["side" if need_tilt({"wrist": w}, Cup("tissue", qx, qy, peak, top, 0.0)) else "tissue"]["min_rise_mm"]
    if peak - top < need:
        raise PickError(f"티슈가 갑 위로 {peak - top:.0f}mm만 나와 있어요. {need}mm 넘게 세워 주세요")
    on = P[m & (np.abs(z - top) <= 6)][:, :2]
    box = (np.percentile(on, 2, axis=0) + np.percentile(on, 98, axis=0)) / 2
    mass = np.median(P[q][:, :2], axis=0)
    edge = P[q & (z > peak - 5)][:, :2]
    if len(edge) < 40:
        raise PickError("티슈의 솟은 부분이 너무 작게 보여요")
    mid = edge.mean(0)
    along = np.linalg.eigh(np.cov((edge - mid).T))[1][:, 1]
    across = np.array([-along[1], along[0]])
    side = np.sign((np.median(P[q][:, :2], 0) - mid) @ across) or 1.0
    xy = mid + across * side * t["inset_mm"]
    return Cup("tissue", float(xy[0]), float(xy[1]), peak, top, 0.0, 1.0, top + float(np.clip(peak - top - t["bite_mm"], *t["tip_clear_mm"])),
               float(np.degrees(np.arctan2(across[1], across[0])) % 180), (float(mass[0]), float(mass[1])), (float(box[0]), float(box[1])))


def draw(img, cup: Cup, K, T) -> None:
    """확인용 그림에 집을 곳(점)과 벌린 두 손가락의 자리(선)를 그린다."""
    import cv2
    I = np.linalg.inv(T)
    a = np.radians(cup.angle or 0.0)
    f = np.array([np.cos(a), np.sin(a), 0.0]) * 50

    def px(p):
        c = I[:3, :3] @ p + I[:3, 3]
        return int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])
    c = np.array([cup.x, cup.y, cup.top_z])
    cv2.line(img, px(c - f), px(c + f), (0, 255, 0), 2)
    for p in (c - f, c + f):
        cv2.circle(img, px(p), 7, (0, 255, 0), -1)
    cv2.circle(img, px(c), 5, (255, 0, 255), -1)


def find_target(text: str, w: dict) -> Optional[tuple]:
    """말에서 잡을 물체 찾기 → (이름, 검출 이름들). 띄어쓰기는 무시, 긴 이름 먼저."""
    t = "".join(text.split())
    if "물티슈" in t:
        return None
    for k in sorted(w["targets"], key=len, reverse=True):
        if "".join(k.split()) in t:
            return k, w["targets"][k]
    return None


def is_negative(text: str) -> bool:
    t = "".join(text.split())
    return any(k in t for k in ("지마", "지말", "말고", "취소", "그만", "안돼", "멈춰", "정지", "아니"))


def is_release(text: str) -> bool:
    t = "".join(text.split())
    return any(k in t for k in ("놔", "놓아", "내려", "놓으"))


def choose(cups: list, want: list, w: dict) -> Cup:
    """같은 자리 검출을 하나로 합치고, 원하는 이름의 컵이 딱 하나일 때만 돌려준다."""
    kept: list[Cup] = []
    for c in sorted(cups, key=lambda c: -c.conf):
        if all(np.hypot(c.x - k.x, c.y - k.y) > w["same_object_mm"] for k in kept):
            kept.append(c)
    near = lambda a, b: np.hypot(a.x - b.x, a.y - b.y) <= w["same_object_mm"]          # noqa: E731
    hit = [k for k in kept if any(c.name in want and near(c, k) for c in cups)]      # 'cup'과 'red cup'으로 겹쳐 잡혀도 찾는다
    if not hit:
        raise PickError("찾는 물체가 안 보여요" + (f" (보이는 것: {', '.join(c.name for c in kept)})" if kept else ""))
    if len(hit) > 1:
        raise PickError(f"{len(hit)}개가 보여요. 하나만 두거나 색을 말해 주세요")
    if len(kept) > 1:
        gap = min(np.hypot(hit[0].x - k.x, hit[0].y - k.y) for k in kept if k is not hit[0])
        if gap < 150:
            raise PickError(f"옆 물체가 {gap:.0f}mm로 가까워서 손가락이 닿을 수 있어요")
    return hit[0]


def tilt_deg(abc) -> float:
    """그리퍼가 똑바로 아래에서 기운 각도 (손목 회전은 빼고)."""
    return float(np.degrees(np.arccos(np.clip(-zyz_to_R(abc)[2, 2], -1.0, 1.0))))


def axis_off_deg(a, b) -> float:
    """두 자세에서 그리퍼가 향하는 방향의 차이 (손목 회전은 빼고)."""
    return float(np.degrees(np.arccos(np.clip(zyz_to_R(a)[:, 2] @ zyz_to_R(b)[:, 2], -1.0, 1.0))))


def top_reach(cfg: dict, r: float, tilt: float = 0.0) -> float:
    """로봇에서 수평으로 r mm 떨어진 곳에서 그리퍼를 바깥으로 tilt도 기울인 채 올라갈 수 있는 손끝 높이. 못 닿으면 -inf."""
    a, t = cfg["wrist"]["arm"], np.radians(tilt)
    h2 = (a["length"] - a["margin"]) ** 2 - (r - a["hand"] * np.sin(t)) ** 2
    return float(np.sqrt(h2) + a["shoulder_z"] - a["hand"] * np.cos(t)) if h2 >= 0 else -np.inf


def far_reach(cfg: dict, z: float, tilt: float = 0.0) -> float:
    """손끝 높이 z에서 그리퍼를 tilt도 기울인 채 닿는 가장 먼 수평 거리."""
    a, t = cfg["wrist"]["arm"], np.radians(tilt)
    h2 = (a["length"] - a["margin"]) ** 2 - (z + a["hand"] * np.cos(t) - a["shoulder_z"]) ** 2
    return float(np.sqrt(max(h2, 0.0)) + a["hand"] * np.sin(t)) - 5


def need_tilt(cfg: dict, cup: Cup) -> float:
    """티슈를 잡으려고 그리퍼를 기울여야 하는 가장 작은 각도. 수직으로 닿으면 0. 컵은 기울이지 않는다."""
    w = cfg["wrist"]
    if cup.name != "tissue":
        return 0.0
    r = float(np.hypot(cup.x, cup.y)) + (w["tilt_ahead_mm"] if cup.conf < 1 else 0.0)
    for t in np.arange(0.0, w["tilt_max_deg"] + 0.1, 5.0):
        if top_reach(cfg, r, t) >= cup.top_z + w["above_clear_mm"]:
            return float(t)
    return float(w["tilt_max_deg"])                        # 그래도 안 닿으면 출발 전 제어기 계산(_reachable)이 거절한다


def side_grasp(cfg: dict, cup: Cup) -> bool:
    """눕혀 잡을 티슈인가: 위에서 정확히 쟀고 수직으로는 안 닿는 맨 끝자리만 (2026-12-23 사용자: 나머지는 지금처럼 수직)."""
    return cup.name == "tissue" and cup.mass is not None and need_tilt(cfg, cup) > 0


def side_plan(cfg: dict, cup: Cup) -> tuple:
    """그리퍼를 수평으로 눕혀 바깥을 보고(카메라는 위쪽) 티슈 위에서 똑바로 내려가 옆으로 물고 똑바로 올린다."""
    w, s = cfg["wrist"], cfg["wrist"]["side"]
    m, b = np.asarray(cup.mass, float), np.asarray(cup.box if cup.box is not None else cup.mass, float)
    out = m / np.linalg.norm(m)
    xy = m + out * min(s["past_mm"], s["max_out_mm"] - float((m - b) @ out))
    abc = [float(np.degrees(np.arctan2(out[1], out[0]))), 90.0, 90.0]
    z = cup.table_z + float(np.clip(cup.top_z - cup.table_z - 5, *s["tip_clear_mm"]))
    o = SceneObject("cup_0", "red_cup", [cup.x, cup.y, cup.table_z], [], cup.height, cup.diameter / 2)
    x, y = float(xy[0]), float(xy[1])
    kp = [Keypose([x, y, float(s["above_z"])], abc, grip="open", vel=w["vel_move"], tag="pick:above"),
          Keypose([x, y, z], abc, grip="close", vel=w["vel_down"], tag="pick:grasp"),
          Keypose([x, y, float(w["tissue"]["lift_z"])], abc, vel=w["vel_move"], tag="pick:lift", holding=o.id)]
    return Plan(steps=[Step("pick", {"object": o.id})], keyposes=kp), Scene(objects=[o])


def leaned(abc, az: float, tilt: float) -> list:
    """똑바로 아래를 보는 자세 → 손목 방향은 그대로 두고 az 방향(바깥)으로 tilt도 기울인 자세."""
    return [wrap180(az), 180.0 - tilt, wrap180(az - (abc[0] - abc[2]))]


def make_plan(cfg: dict, cup: Cup, abc) -> tuple:
    """(계획, 장면). 컵은 둥글어서 지금 손목 방향 그대로, 티슈는 솟은 모서리에 직각으로 손목을 돌려 내려간다."""
    if side_grasp(cfg, cup):
        return side_plan(cfg, cup)
    w, r = cfg["wrist"], cfg["robot"]
    z = max(cup.top_z - w["grasp_dz"], cup.table_z + w["table_clear_mm"])
    now = yaw = wrap180(abc_to_yaw([abc[0], 180.0, abc[2]]))
    if cup.tip_z is not None:
        z = max(cup.tip_z, cfg["safety"]["min_z"])
    tilt, az, angle = need_tilt(cfg, cup), float(np.degrees(np.arctan2(cup.y, cup.x))), cup.angle
    if tilt:                                          # 기울이면 두 손가락 끝 높이가 같도록 옆으로 벌린다 (안 그러면 안쪽 손가락이 갑을 누른다)
        angle = az + 90.0
    if angle is not None:                             # grasp_yaw_offset 90 = 손가락이 툴 x축, 0 = 툴 y축 (hw/finger.py)
        yaw = angle - (90.0 - cfg["plan"]["grasp_yaw_offset"])
        yaw = now + (yaw - now + 90.0) % 180.0 - 90.0        # 180도 대칭이라 덜 도는 쪽
    down = yaw_to_abc(round(wrap180(yaw), 2), r["tool_down_abc"])
    if tilt:
        down = leaned(down, az, tilt)
    o = SceneObject("cup_0", "red_cup", [cup.x, cup.y, cup.table_z], [], cup.height, cup.diameter / 2)
    kp = [Keypose([cup.x, cup.y, r["travel_z"]], down, grip="open", vel=w["vel_move"], tag="pick:above"),
          Keypose([cup.x, cup.y, z], down, grip="close", vel=w["vel_down"], tag="pick:grasp"),
          Keypose([cup.x, cup.y, w["tissue"]["lift_z"] if cup.name == "tissue" else r["travel_z"]], down, vel=w["vel_move"], tag="pick:lift", holding=o.id)]
    if cup.name == "tissue":                             # 먼 자리: 낮게 다가가고, 닿는 데까지 똑바로 올린 뒤 로봇 쪽으로 당기며 마저 올린다
        far, lz = float(np.hypot(cup.x, cup.y)), w["tissue"]["lift_z"]
        up = top_reach(cfg, far, tilt)
        kp[0].xyz[2] = float(min(r["travel_z"], max(up, cup.top_z + w["above_clear_mm"])))
        if up < lz:
            near = far_reach(cfg, lz, tilt)
            kp[2].xyz[2] = float(max(up, kp[0].xyz[2]))
            kp.append(Keypose([cup.x * near / far, cup.y * near / far, lz], down, vel=w["vel_move"], tag="pick:lift", holding=o.id))
    return Plan(steps=[Step("pick", {"object": o.id})], keyposes=kp), Scene(objects=[o])


class TooFar(PickError):
    """팔이 닿지 않는 자리."""


def too_far(cup: Cup) -> str:
    return (f"로봇에서 {np.hypot(cup.x, cup.y) / 10:.0f}cm 떨어져 있어 팔이 닿지 않아요 (x {cup.x:.0f}, y {cup.y:.0f})."
            " 로봇 쪽으로 조금 옮겨 주세요")


def reach(dr, sol: int, xyz, abc) -> Optional[np.ndarray]:
    """그 자세의 관절값. 팔이 닿지 않으면 None. 로봇을 움직이지 않는다."""
    q = np.asarray(dr.ikin(dr.posx(*[float(v) for v in [*xyz, *abc]]), sol, 0), float).ravel()
    if q.shape != (6,) or not np.isfinite(q).all() or np.abs(q).max() > 1000:
        return None
    got = np.asarray(dr.fkin([float(v) for v in q], 0), float)     # 못 닿으면 ikin이 엉뚱한 값을 준다 → 되돌려 확인
    return q if np.linalg.norm(got[:3] - np.asarray(xyz, float)) <= 1.0 else None


def direct_joints(cfg: dict, dr, cup: Cup, hover, abc) -> list:
    """지금 자세에서 물체 바로 위의 똑바른 자세로 한 번에 가는 관절값. 로봇을 움직이지 않는다 (제어기의 ikin·fkin 계산만).
    카메라가 물체를 가운데로 보게 비켜 서고, 가는 길 전체의 손끝이 도착 높이보다 내려가거나 금지 구역에 들어가면 예외."""
    from ..config import resolve
    w = cfg["wrist"]
    now = np.asarray(dr.get_current_posj(), float)
    tool = float(np.linalg.norm(np.asarray(dr.get_current_tool_flange_posx()[:3], float) - np.asarray(dr.get_current_posx()[0][:3], float)))
    X = np.load(resolve(cfg, w["hand_eye_file"]))
    best = None
    # 손가락은 180도 대칭 → 관절을 덜 돌리는 쪽. 어림한 위치(방향 모름)면 아무 방향이나 되니, 먼 자리에서도 닿는 방향을 고른다
    for turn in (0.0, 180.0) if cup.angle is not None or need_tilt(cfg, cup) else np.arange(0.0, 360.0, 45.0):
        a = [abc[0], abc[1], wrap180(abc[2] + turn)]
        T = pose_to_T([*(np.asarray(hover, float) - zyz_to_R(a)[:, 2] * tool), *a]) @ X
        s = (cup.top_z - T[2, 3]) / T[2, 2]                # 카메라 한가운데가 보는 곳 (물체 윗면 높이)
        off = np.array([cup.x, cup.y]) - (T[:2, 3] + s * T[:2, 2])
        q = reach(dr, w["hover_sol"], [hover[0] + off[0], hover[1] + off[1], hover[2]], a)
        if q is None:
            continue
        for k in (3, 5):                                   # 한 바퀴 다른 같은 자세 중 가까운 쪽
            turns = [q[k] + n for n in (-720.0, -360.0, 0.0, 360.0, 720.0) if abs(q[k] + n) <= w["joint_limit"]]
            q[k] = min(turns, key=lambda v: abs(v - now[k]), default=np.nan)
        if not np.isfinite(q).all():
            continue
        cost = float(np.abs(q - now).max())
        if best is None or cost < best[0]:
            best = (cost, q)
    if best is None:
        raise TooFar(too_far(cup))
    q = best[1]
    for r in np.linspace(0, 1, 40):
        p = np.asarray(dr.fkin([float(v) for v in now + r * (q - now)], 0), float)[:3]
        if p[2] < hover[2] - 5:
            raise PickError(f"바로 가는 길이 z {p[2]:.0f}mm까지 내려가서 움직이지 않았어요")
        if any(np.all(p > b[:3]) and np.all(p < b[3:]) for b in np.asarray(cfg["safety"]["forbidden_boxes"], float)):
            raise PickError("바로 가는 길이 금지 구역을 지나서 움직이지 않았어요")
    return [float(v) for v in q]


def swing_joints(cfg: dict, dr, plan: Plan) -> list:
    """지금 자세에서 높은 곳의 눕힌 자세(plan의 첫 자세)로 가는 관절값. 관절 모양 8가지 중 가장 적게 도는 안전한 것.
    로봇을 움직이지 않는다. 눕히는 길과 그 뒤 직선 길(내려가기·올리기)까지 되는 것이 없으면 예외."""
    w, s = cfg["wrist"], cfg["wrist"]["side"]
    now, above = np.asarray(dr.get_current_posj(), float), plan.keyposes[0]
    tool = float(np.linalg.norm(np.asarray(dr.get_current_tool_flange_posx()[:3], float) - np.asarray(dr.get_current_posx()[0][:3], float)))
    bans, found = np.asarray(cfg["safety"]["forbidden_boxes"], float), []
    for sol in range(8):
        q = reach(dr, sol, above.xyz, above.abc)
        if q is None or not 0 < q[2] <= s["elbow_max_deg"] or axis_off_deg(dr.fkin([float(v) for v in q], 0)[3:], above.abc) > 1.0:
            continue
        for k in (3, 5):
            q[k] = min((q[k] + n for n in (-720.0, -360.0, 0.0, 360.0, 720.0) if abs(q[k] + n) <= w["joint_limit"]),
                       key=lambda v: abs(v - now[k]), default=np.nan)
        if np.isfinite(q).all():
            found.append((float(np.abs(q - now).max()), sol, q))
    for _, sol, q in sorted(found, key=lambda f: f[0]):
        ok = True
        for r in np.linspace(0, 1, 40):                    # 눕히는 동안 손끝과 플랜지 모두 높은 곳에 있어야 한다
            p = np.asarray(dr.fkin([float(v) for v in now + r * (q - now)], 0), float)
            fl = p[:3] - zyz_to_R(p[3:])[:, 2] * tool
            if min(p[2], fl[2]) < above.xyz[2] - s["low_mm"] or any(np.all(p[:3] > b[:3]) and np.all(p[:3] < b[3:]) for b in bans):
                ok = False
                break
        pts = [k.xyz for k in plan.keyposes]
        last = q
        for a, b in zip(pts, pts[1:]):                     # 직선으로 가는 동안 관절이 갑자기 뒤집히지 않아야 한다
            for r in np.linspace(0, 1, 8) if ok else ():
                n = reach(dr, sol, np.asarray(a, float) + r * (np.asarray(b, float) - np.asarray(a, float)), above.abc)
                if n is None or not 0 < n[2] <= s["elbow_max_deg"] or np.abs((n - last + 180.0) % 360.0 - 180.0).max() > 25.0:
                    ok = False
                    break
                last = n
        if ok:
            return [float(v) for v in q]
    raise TooFar("그리퍼를 눕혀서 잡을 수 있는 자세가 없어요. 갑을 조금 옮기거나 티슈를 세워 주세요")


# ───────── 움직임 ─────────
class WristPicker:
    def __init__(self, cfg: dict, robot, gripper, gate, say: Callable[[str], None] = print,
                 confirm: Optional[Callable[[str], bool]] = None):
        self.cfg, self.robot, self.g, self.gate, self.say = cfg, robot, gripper, gate, say
        self.confirm = confirm
        self.rec, self.rec_task, self.width = None, "", None             # --record일 때만 Recorder
        self.via: Optional[list] = None                    # 홈이 기울어진 자세일 때 거쳐 가는, 똑바로 아래를 보는 관절 자세
        self.held: Optional[Cup] = None
        self.swing: Optional[list] = None                  # 눕혀 잡기: 높은 곳에서 그리퍼를 눕히는 관절값
        self.grasp: Optional[Keypose] = None

    def _ready(self) -> None:
        """로봇이 충돌 감지 등으로 스스로 멈춘 상태면 어떤 명령도 더 보내지 않는다 (두산: 1 = 대기, 2 = 이동 중)."""
        read = getattr(getattr(self.robot, "dr", None), "get_robot_state", None)
        st = read() if read else 1
        if st not in (1, 2):
            raise RobotError(f"로봇이 스스로 멈췄습니다 (상태 {st}). 더 움직이지 않습니다. 주변을 확인하고 펜던트에서 풀어 주세요")

    def _go(self, xyz, abc, vel, stop_on_force: bool = True, limit: Optional[float] = None,
            pull_from: Optional[float] = None, floor: Optional[float] = None) -> bool:
        """힘을 보며 이동. 무언가에 닿아 멈췄으면 True. 도착하지 못하면 예외.
        pull_from: 공중에서 잰 위아래 힘. 주면 '아래로 당겨지는 힘'만 본다 (눌렸던 힘이 풀리는 것은 걸린 것이 아니다).
        floor: 주면 가는 동안 바닥(테이블·갑 윗면)까지 남은 거리를 화면에 보여 준다."""
        rb, r = self.robot, self.cfg["robot"]
        rb.spin_once(self.cfg["wrist"]["settle_s"])
        limit = r["place_force_n"] if limit is None else limit
        base, self.peak = rb.tool_force()[:3], 0.0
        self._ready()
        t0 = shown = rb.now()
        try:
            rb.movel_async(xyz, abc, vel, self.cfg["wrist"]["acc"])
            while not rb.is_moving() and rb.now() - t0 < r["start_wait_s"]:
                rb.spin_once(r["poll_s"])
            while rb.is_moving():
                rb.spin_once(1.0 / self.cfg["wrist"]["watch_hz"])
                ft = rb.tool_force()
                force = float(np.linalg.norm(ft[:3] - base)) if pull_from is None else max(0.0, pull_from - float(ft[2]))
                if floor is not None and rb.now() - shown >= 0.5:
                    shown = rb.now()
                    z = float(rb.current_xyz()[2])
                    print(f"  ↓ 잡을 높이까지 {max(z - xyz[2], 0) / 10:.1f}cm / 바닥면까지 {(z - floor) / 10:.1f}cm")
                self.peak = max(self.peak, force)
                if stop_on_force and force > limit:
                    with hold_signals():
                        rb.stop_and_wait()
                    return True
                if self.rec:                               # 멈춤 판단을 먼저 하고 적는다
                    self.rec.state(rb, ft)
                if rb.now() - t0 > self.cfg["executor"]["move_timeout_s"]:
                    raise PickError("이동이 너무 오래 걸려 멈췄어요")
        except BaseException:
            rb.stop_and_wait()
            raise
        self._ready()
        off = float(np.linalg.norm(rb.current_xyz() - np.asarray(xyz, float)))
        if off > self.cfg["checks"]["position_tol_mm"]:
            raise PickError(f"목표에서 {off:.1f}mm 떨어진 곳에 멈췄어요. 펜던트 오류를 확인하세요")
        return False

    def at_home(self) -> bool:
        dr = getattr(self.robot, "dr", None)
        if dr is not None and hasattr(dr, "get_current_posj"):
            off = np.abs(np.asarray(dr.get_current_posj(), float) - np.asarray(self.cfg["robot"]["home_j"], float))
            return bool(off.max() <= self.cfg["wrist"]["home_tol_deg"])
        return bool(np.linalg.norm(self.robot.current_xyz() - np.asarray(self.cfg["mock"]["start_xyz"], float)) < 1.0)

    def look_pose(self) -> None:
        """낮으면 먼저 똑바로 올라간 뒤 홈으로 바로 간다.
        기울어진 홈(via가 있을 때)도 돌아갈 때는 via를 거치지 않는다. 확인함: 2026-12-23 계산, 손끝 z 250 이상 자세 5525개에서
        가는 길이 출발 높이보다 내려가지 않고 팔과의 거리도 출발·도착 때보다 줄지 않음. 내려가기 전에는 down_pose()로 세운다."""
        if self.via and self.at_home():
            return
        cur, z = self.robot.current_xyz(), self.cfg["robot"]["travel_z"]
        home_z = z if self.via else min(z, 200.0)
        if cur[2] < home_z - 5:
            self.go_up(home_z)
        self._ready()
        self.robot.move_home(vel=self.cfg["wrist"]["home_vel"])
        self._ready()
        if self.via and not self.at_home():
            raise PickError("홈까지 가지 못했어요. 펜던트를 확인하세요")

    def go_up(self, z: float) -> None:
        """지금 자리에서 z까지 올라간다. 먼 자리라 똑바로는 안 닿으면 로봇 쪽으로 당기며 올라간다."""
        cur, abc = self.robot.current_xyz(), self.robot.current_abc()
        r = float(np.hypot(cur[0], cur[1]))
        k = min(1.0, far_reach(self.cfg, z, tilt_deg(abc)) / r) if self.via and r > 0 else 1.0
        if self._go([cur[0] * k, cur[1] * k, z], abc, self.cfg["wrist"]["vel_down"]):
            raise PickError("올라가다가 무언가에 닿아 멈췄어요")

    def finish(self) -> None:
        """끝낼 때: 티슈를 들고 있으면 그 자리에서 놓고 홈으로 간다. 컵은 들고 움직이지 않는다."""
        if self.held is not None and self.held.name == "tissue":
            self.put_back()
        if self.held is not None:
            raise PickError("물체를 들고 있어서 홈으로 가지 않아요. 그리퍼는 닫힌 채로 끝나요")
        self.look_pose()

    def down_pose(self) -> None:
        """기울어진 홈에서 바로 내려가지 않게, 높은 곳에서 그리퍼를 똑바로 세운다. 똑바르지 않으면 예외."""
        from .checks import tool_down_error_deg
        if not self.via:
            return
        self._ready()
        self.robot.move_home(vel=self.cfg["wrist"]["home_vel"], joints=self.via)
        self._ready()
        off = tool_down_error_deg(self.cfg, self.robot.current_abc())
        if off > self.cfg["checks"]["home_abc_tol_deg"]:
            raise PickError(f"그리퍼가 똑바로 아래를 보지 않아요 ({off:.0f}도). 내려가지 않습니다")

    def approach(self, cup: Cup) -> None:
        """홈에서 잰 자리로 바로 간다: 중간 자세 없이, 가면서 그리퍼를 세워 물체 바로 위(hover_z)에 멈춘다.
        갈 수 없는 자리면 움직이기 전에 예외 (2026-12-23 사용자: 홈에서 인식하면 바로 거기로)."""
        if not self.via:
            return
        plan, scene = make_plan(self.cfg, cup, self.robot.current_abc())
        hover = [*plan.keyposes[0].xyz[:2], self.cfg["wrist"]["hover_z"]]
        res = self.gate.check(plan, scene, start_xyz=np.asarray(hover, float))
        if res.decision != Decision.EXECUTE:
            raise PickError(f"그 자리(x {cup.x:.0f}, y {cup.y:.0f})로는 갈 수 없어서 움직이지 않았어요. 물체를 테이블 가운데로 옮겨 주세요: {res.reasons[0]}")
        self._ready()
        abc = plan.keyposes[0].abc
        dr = getattr(self.robot, "dr", None)
        if dr is None:                                     # 모의 로봇
            if self.rec and self.rec.dir is None:
                self._rec_begin(cup, plan)
            self.robot.movel(hover, abc, self.cfg["wrist"]["vel_move"], self.cfg["wrist"]["acc"])
            return
        for z in np.arange(hover[2], self.cfg["wrist"]["hover_min_z"] - 1, -20.0):      # 되도록 높은 곳에서 본다
            try:
                q = direct_joints(self.cfg, dr, cup, [*hover[:2], float(z)], abc)
                break
            except TooFar:
                q = None
        if need_tilt(self.cfg, cup) > 0:                   # 맨 끝자리는 눕혀 잡는다 → 눕힌 자세로 닿는지 본다
            plan_far, _ = side_plan(self.cfg, replace(cup, mass=(cup.x, cup.y), box=(cup.x, cup.y)))
        else:
            plan_far = plan
        if q is None or not self._reachable(plan_far):
            raise TooFar(too_far(cup))                     # 잡고 나서 들어 올리다 막히지 않게
        if self.rec and self.rec.dir is None:              # 학습에는 홈에서 다가가는 길도 필요하다
            self._rec_begin(cup, plan)
        self.robot.move_home(vel=self.cfg["wrist"]["home_vel"], joints=q)
        self._ready()
        off = axis_off_deg(self.robot.current_abc(), abc)  # 손목을 돌린 각도는 상관없다. 계획한 방향(수직 또는 정한 기울기)인지만 본다
        if off > self.cfg["checks"]["home_abc_tol_deg"]:
            raise PickError(f"그리퍼가 똑바로 서지 않았어요 (계획과 {off:.0f}도 차이). 내려가지 않습니다")

    def closer_look(self, first: Cup, cups: list, why=()) -> Cup:
        """똑바로 위에서 다시 잰 값이 있으면 그것을 쓴다. 많이 다르면 물체가 움직인 것이니 그만둔다."""
        same = [c for c in cups if c.name == first.name]
        if len(same) != 1 and first.name == "tissue":      # 어림한 위치로는 내려가지 않는다 → 홈으로 돌아가 이유를 말한다
            self.look_pose()
            raise PickError("위에서 보니 잡을 수 없어요: " + ("; ".join(why) or "티슈가 안 보여요"))
        if len(same) != 1:
            return first                                   # 화면 밖이거나 헷갈리면 홈에서 잰 값
        d = float(np.hypot(same[0].x - first.x, same[0].y - first.y))
        if d > self.cfg["wrist"]["relook_mm"] + (50 if first.conf < 1 else 0):   # 어림한 것은 갑 가운데라 티슈 모서리와 떨어져 있다
            raise PickError(f"두 번 잰 위치가 {d:.0f}mm 달라요. 물체가 움직였나요?")
        self.say(f"가까이서 다시 재니 {d:.0f}mm 차이예요")
        return same[0]

    def plan(self, cup: Cup) -> Plan:
        plan, scene = make_plan(self.cfg, cup, self.robot.current_abc())
        res = self.gate.check(plan, scene, start_xyz=self.robot.current_xyz())
        if res.decision != Decision.EXECUTE:
            if self.via:
                self.look_pose()
            raise PickError(res.reasons[0])
        self.swing = None
        if side_grasp(self.cfg, cup):
            self.say("그리퍼를 눕혀서 옆으로 잡을게요")
            if hasattr(getattr(self.robot, "dr", None), "ikin"):
                try:
                    self.swing = swing_joints(self.cfg, self.robot.dr, res.plan)
                except TooFar:
                    self.look_pose()
                    raise
            return res.plan
        if self.via and not self._reachable(res.plan):     # 다시 잰 자리가 조금 더 멀 수 있다
            self.look_pose()
            raise TooFar(too_far(cup))
        return res.plan

    def _reachable(self, plan: Plan) -> bool:
        """잡기와 들기까지 모든 자세에 팔이 닿는지 (제어기 계산). 모의 로봇은 항상 참."""
        dr = getattr(self.robot, "dr", None)
        return not hasattr(dr, "ikin") or all(reach(dr, self.cfg["wrist"]["hover_sol"], k.xyz, k.abc) is not None for k in plan.keyposes)

    def _grip(self, cmd: str) -> bool:
        if self.rec:
            self.rec.grip = cmd
            self.rec.event(cmd)
        ok = self.g.open() if cmd == "open" else self.g.close()
        self._ready()                                      # 조이다가 충돌로 멈췄으면 들어 올리지 않는다
        if self.rec:
            self.rec.event(cmd + "_done", width=round(float(self.g.width()), 1))
        return bool(ok)

    def _rec_meta(self, cup: Cup, plan: Plan) -> dict:
        return dict(task=self.cfg["wrist"]["record"]["tasks"].get(cup.name, self.rec_task), said=self.rec_task, object=cup.name,
                    xy=[round(cup.x, 1), round(cup.y, 1)], top_z=round(cup.top_z, 1), tip_z=round(plan.keyposes[1].xyz[2], 1),
                    angle=cup.angle, tilt=round(tilt_deg(plan.keyposes[1].abc), 1))

    def _rec_begin(self, cup: Cup, plan: Plan) -> None:
        self.rec.begin(**self._rec_meta(cup, plan))

    def drop_recording(self) -> None:
        """잡기까지 가지 못한 녹화를 닫는다 (학습에 안 씀)."""
        if self.rec and self.rec.dir is not None:
            self.rec.end("error")

    def pick(self, cup: Cup, plan: Plan) -> bool:
        if self.rec is None:
            return self._pick(cup, plan)
        self.width = self.lift_width = None
        if self.rec.dir is None:
            self._rec_begin(cup, plan)
        else:                                              # 홈에서 떠날 때 시작한 녹화: 가까이서 다시 잰 값으로 고친다
            self.rec.meta.update(self._rec_meta(cup, plan))
        res = "error"
        try:
            ok = self._pick(cup, plan)
            if cup.name == "tissue" and self.confirm is None:                # 얇은 티슈는 폭으로 어림한다. 사람이 "실패"로 고칠 수 있다
                res = "success" if ok and self.sure else "fail"
                self.rec.meta["auto_check"] = {"close_width": self.width, "lift_width": self.lift_width, "pull_n": round(self.peak, 1),
                                               "min_width": self.cfg["wrist"]["tissue"]["held_width_mm"]}
            else:
                res = "success" if ok else "fail"
            return ok
        finally:
            self.rec.meta["width_mm"] = self.width
            self.rec.end(res)

    def _pick(self, cup: Cup, plan: Plan) -> bool:
        above, grasp, lift, *more = plan.keyposes
        self.sure = True
        self._grip("open")
        if self.swing is not None:                         # 높은 곳에서 그리퍼를 눕힌다
            q, self.swing = self.swing, None
            self.robot.move_home(vel=self.cfg["wrist"]["home_vel"], joints=q)
            self._ready()
            if axis_off_deg(self.robot.current_abc(), above.abc) > self.cfg["checks"]["home_abc_tol_deg"]:
                raise PickError("그리퍼가 계획한 만큼 눕지 않았어요. 내려가지 않습니다")
        if self._go(above.xyz, above.abc, above.vel, limit=self.cfg["wrist"]["travel_force_n"]):
            raise PickError(f"물체 위로 가다가 무언가에 닿아 멈췄어요 (힘 변화 {self.peak:.1f}N)")
        air = self.peak
        if self.confirm and not self.confirm("물체 바로 위인가요? 물체가 두 손가락 사이로 들어갈 방향인가요? 내려가서 잡습니다 (y/n)"):
            raise PickError("내려가지 않았어요. 어느 쪽으로 어긋났는지 알려 주세요")
        air_z = float(self.robot.tool_force()[2])
        if self._go(grasp.xyz, grasp.abc, grasp.vel, floor=cup.table_z):
            z = float(self.robot.current_xyz()[2])
            self._go(above.xyz, above.abc, grasp.vel, stop_on_force=False)
            raise PickError(f"잡기 전에 닿아서 멈추고 올라왔어요 (z {z:.0f}mm). 위치가 어긋난 것 같아요")
        self.say(f"힘 변화 최대: 옆으로 {air:.1f}N, 내려가며 {self.peak:.1f}N")
        ok = self._grip("close")
        width = self.width = round(float(self.g.width()), 1)
        if cup.name == "tissue":
            press = float(self.robot.tool_force()[2]) - air_z
            if press > self.cfg["robot"]["place_force_n"]:
                self.say(f"⚠ 닫을 때 갑을 {press:.0f}N으로 눌렀어요. 더 위에서 잡아야 해요 (config wrist.tissue.tip_clear_mm)")
            return self._pull(cup, grasp, lift, width, air_z, more)
        if not ok or (width >= 0 and abs(width - cup.diameter) > self.cfg["wrist"]["held_width_tol_mm"]):
            self._grip("open")
            self._go(above.xyz, above.abc, grasp.vel, stop_on_force=False)
            self.say(f"못 잡았어요 (폭 {width:.0f}mm)")
            return False
        self.held, self.grasp = cup, grasp
        self._go(lift.xyz, lift.abc, lift.vel, stop_on_force=False)
        width = self.g.width()
        if 0 <= width <= self.cfg["gripper"]["holding_min_mm"]:
            self.held = self.grasp = None
            self.say("들다가 놓쳤어요")
            return False
        self.say(f"잡았어요 (폭 {width:.0f}mm)")
        return True

    def _pull(self, cup: Cup, grasp, lift, width: float, air_z: float, more=()) -> bool:
        """티슈를 위로 뽑는다. 얇아서 폭으로는 잡았는지 모른다 → 사람에게 묻거나, 못 물으면 '확인 안 됨'으로 남긴다."""
        self.held, self.grasp = cup, grasp
        lim, stuck, pulled = self.cfg["wrist"]["travel_force_n"], False, 0.0
        for k in (lift, *more):
            stuck = self._go(k.xyz, k.abc, k.vel, limit=lim, pull_from=air_z)
            pulled = self.peak = max(pulled, self.peak)
            if stuck:
                break
        if stuck:
            self._grip("open")
            self.held = self.grasp = None
            raise PickError(f"뽑다가 걸려서 놓았어요 (아래로 당기는 힘 {self.peak:.1f}N). 갑이 딸려 왔는지 보세요")
        up = self.lift_width = round(float(self.g.width()), 1)  # 올리는 동안 빠졌으면 폭이 빈손(0.7)으로 돌아간다
        if self.rec:
            self.rec.event("lift_done", width=up)
        if self.confirm is None:                           # 닫을 때와 올린 뒤 두 번 모두 빈손보다 두꺼워야 성공으로 본다
            self.sure = min(width, up) > self.cfg["wrist"]["tissue"]["held_width_mm"]
            self.say(f"뽑아 올렸어요. 자동 판정: {'티슈를 잡음' if self.sure else '빈손 같아요'}"
                     f" (폭 닫을 때 {width:.1f}, 올린 뒤 {up:.1f}mm, 당기는 힘 {self.peak:.1f}N)")
            return True
        self.say(f"뽑아 올렸어요 (폭 {width:.1f} → {up:.1f}mm, 당기는 힘 {self.peak:.1f}N)")
        if self.confirm("티슈만 뽑혔나요? 갑은 그대로인가요? (y/n)"):
            return True
        self._grip("open")
        self.held = self.grasp = None
        return False

    # ───────── 손에 건네주기 ─────────
    def handover_plan(self) -> Plan:
        """들고 있는 물체를 wrist.handover_xyz로 가져가는 계획. 출발 전에 게이트 2(작업 공간·금지 구역·속도)로 검사한다.
        손목 방향은 잡은 그대로 둔다 (가는 동안 돌지 않게)."""
        if self.held is None:
            raise PickError("들고 있는 물체가 없어요")
        w, c = self.cfg["wrist"], self.held
        hx = [float(v) for v in w["handover_xyz"]]
        abc = list(self.robot.current_abc())
        o = SceneObject("cup_0", "red_cup", [c.x, c.y, c.table_z], [], c.height, c.diameter / 2)
        meta = {"skill": "handover", "object": o.id}
        kp = [Keypose(hx, abc, vel=w["vel_handover"], tag="handover:offer", holding=o.id, meta=dict(meta)),
              Keypose([hx[0], hx[1], hx[2] + w["handover_retreat_mm"]], abc, vel=w["vel_handover"],
                      tag="handover:retreat", meta=dict(meta))]
        res = self.gate.check(Plan(steps=[Step("handover", {"object": o.id})], keyposes=kp), Scene(objects=[o]),
                              start_xyz=self.robot.current_xyz())
        if res.decision != Decision.EXECUTE:
            raise PickError("건네주러 가지 않아요: " + "; ".join(res.reasons))
        return res.plan

    def _fz(self, n: int = 5) -> float:
        rb, out = self.robot, []
        for _ in range(n):
            out.append(rb.tool_force_z())
            rb.spin_once(self.cfg["robot"]["poll_s"])
        return float(np.median(out))

    def wait_lift(self, timeout_s: float, cancel: Optional[Callable[[], bool]] = None) -> Optional[float]:
        """멈춘 채로 기다린다. 사람이 위로 handover_lift_n 이상을 handover_hold_s 동안 주면 그 힘(N), 아니면 None.
        로봇을 움직이지도 그리퍼를 열지도 않는다. 기준 힘은 멈춘 뒤에 잰다. cancel이 참이면 그만 기다린다."""
        w, rb = self.cfg["wrist"], self.robot
        rb.spin_once(w["settle_s"])
        base = self._fz()
        self.say("받아 주세요. 살짝 위로 밀면 놓을게요")
        dt = 1.0 / self.cfg["checks"]["force_hz"]
        t0, since = rb.now(), None
        while rb.now() - t0 < timeout_s and not (cancel and cancel()):
            rb.spin_once(dt)
            up = w["handover_up_sign"] * (rb.tool_force_z() - base)
            if up < w["handover_lift_n"]:
                since = None
                continue
            since = rb.now() if since is None else since
            if rb.now() - since >= w["handover_hold_s"]:
                return up
        return None

    def let_go(self, up: float) -> None:
        """위로 미는 힘을 느낀 뒤 그리퍼만 연다."""
        self._grip("open")
        self.held = self.grasp = None
        self.say(f"건네드렸어요 (위로 {up:.1f}N)")

    def hand_over(self, plan: Plan) -> bool:
        """건네줄 곳으로 천천히 가서 기다린다. 사람이 위로 handover_lift_n 이상을 handover_hold_s 동안 주면 연다.
        받으면 True. handover_timeout_s 안에 안 받으면 집었던 자리에 돌려놓고 False.
        기준 힘은 도착해서 멈춘 뒤에 잰다 (출발 가속 때의 힘 변화를 받는 힘으로 착각하지 않게)."""
        w = self.cfg["wrist"]
        offer, retreat = plan.keyposes
        if self._go(offer.xyz, offer.abc, offer.vel):
            raise PickError("건네주러 가다가 무언가에 닿아 멈췄어요. 물체는 잡은 채로 있어요")
        up = self.wait_lift(w["handover_timeout_s"])
        if up is not None:
            self.let_go(up)
            if self._go(retreat.xyz, retreat.abc, retreat.vel):
                raise PickError("물러나다가 무언가에 닿아 멈췄어요")
            return True
        self.say("받지 않으셔서 집었던 자리에 돌려놓을게요")
        g = self.grasp                                    # 왔던 길(잡은 곳 위, 이동 높이)로 돌아간 뒤 똑바로 내려간다
        if self._go([g.xyz[0], g.xyz[1], self.cfg["robot"]["travel_z"]], g.abc, offer.vel):
            raise PickError("돌아가다가 무언가에 닿아 멈췄어요. 물체는 잡은 채로 있어요")
        self.put_back()
        return False

    def put_back(self) -> None:
        """잡았던 자리에 내려놓는다. 멈춘 것을 확인한 뒤에만 연다."""
        if self.held is None:
            raise PickError("들고 있는 물체가 없어요")
        if self.held.name == "tissue":                     # 갑에 도로 넣지 않는다
            self.g.open()
            self.held = self.grasp = None
            self.say("티슈를 놓았어요")
            return
        self._ready()
        g, r = self.grasp, self.cfg["robot"]
        hit = self._go(g.xyz, g.abc, self.cfg["wrist"]["vel_down"])
        z = float(self.robot.current_xyz()[2])
        if hit and z > g.xyz[2] + self.cfg["plan"]["place_precontact_mm"]:
            raise PickError(f"내려놓다가 공중(z {z:.0f}mm)에서 닿았어요. 컵은 잡은 채로 있어요")
        self.g.open()
        self.held = self.grasp = None
        self._go([g.xyz[0], g.xyz[1], r["travel_z"]], g.abc, self.cfg["wrist"]["vel_move"], stop_on_force=False)
        self.say("제자리에 내려놨어요")


# ───────── 실제 카메라 ─────────
def nearest(frames: dict, stamp: tuple, tol_s: float = 0.05):
    """(초, 나노초) → 가장 가까운 시각의 그림. tol_s보다 멀면 None.
    확인함: 2026-12-23, 카메라 노드의 컬러와 깊이는 시각이 똑같지 않다 (정확히 같은 것만 찾으면 0/107)."""
    def gap(k):
        return abs((k[0] - stamp[0]) + (k[1] - stamp[1]) * 1e-9)
    k = min(frames, key=gap, default=None)
    return frames[k] if k is not None and gap(k) <= tol_s else None


class RosCamera:
    """이미 켜져 있는 realsense2_camera 노드의 영상을 받는다 (카메라는 한 프로그램만 직접 열 수 있다).
    로봇 드라이버와 다른 ROS 도메인이어도 되게 따로 연결한다. read()는 RealSenseCamera와 같은 형식."""

    def __init__(self, domain: int, wait_s: float = 4.0):
        import threading

        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo, Image
        self._cv = threading.Condition()
        self._c, self._pair, self.K, self.stamp = {}, None, None, None
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx, domain_id=domain, signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self._node = rclpy.create_node("leash_wrist_camera", context=self._ctx)
        self._node.create_subscription(Image, "/camera/color/image_raw", self._color, qos)
        self._node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", self._depth, qos)
        self._node.create_subscription(CameraInfo, "/camera/color/camera_info", self._info, qos)
        self._ex = SingleThreadedExecutor(context=self._ctx)
        self._ex.add_node(self._node)
        self._run = True
        self._th = threading.Thread(target=self._spin, daemon=True)
        self._th.start()
        try:
            self.read(wait_s)
        except PickError:
            self.close()
            raise

    def _spin(self):
        while self._run:
            self._ex.spin_once(timeout_sec=0.1)

    def _info(self, m):
        self.K = np.asarray(m.k, float).reshape(3, 3)

    def _color(self, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        self._c[(m.header.stamp.sec, m.header.stamp.nanosec)] = a[:, :, ::-1].copy() if m.encoding == "rgb8" else a.copy()
        while len(self._c) > 10:
            self._c.pop(next(iter(self._c)))

    def _depth(self, m):
        c = nearest(self._c, (m.header.stamp.sec, m.header.stamp.nanosec))
        if c is None or c.shape[:2] != (m.height, m.width):
            return
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, :m.width].astype(np.float32)   # 16UC1 = mm
        with self._cv:
            self._pair = (c, d, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            self._cv.notify_all()

    def read(self, timeout: float = 2.0):
        import time
        end = time.monotonic() + timeout
        with self._cv:
            while self._pair is None or self.K is None:
                left = end - time.monotonic()
                if left <= 0:
                    raise PickError("카메라 노드에서 영상이 오지 않아요")
                self._cv.wait(left)
            pair, self._pair = self._pair, None
        self.stamp = time.monotonic() - (time.time() - pair[2])   # 노드가 붙인 찍힌 시각
        return pair[:2]

    def close(self) -> None:
        self._run = False
        self._th.join(1.0)
        self._node.destroy_node()
        self._ctx.try_shutdown()


def open_camera(cfg: dict):
    """켜진 카메라 노드가 있으면 그 영상을, 없으면 카메라를 직접 연다."""
    try:
        return RosCamera(cfg["wrist"]["ros_domain"])
    except PickError:
        from ..perception import RealSenseCamera
        return RealSenseCamera(cfg)


class WristCamera:
    def __init__(self, cfg: dict, flange_pose: Callable[[], list], sleep: Callable[[float], None]):
        import copy

        from ultralytics import YOLOWorld

        from ..config import resolve
        self.w, self.flange, self.sleep = cfg["wrist"], flange_pose, sleep
        self.X = np.load(resolve(cfg, self.w["hand_eye_file"]))
        c = copy.deepcopy(cfg)
        c["camera"].update(width=self.w["width"], height=self.w["height"])
        self.conf = cfg["perception"]["conf_threshold"]
        self.det = YOLOWorld(resolve(cfg, cfg["perception"]["yolo_world_weights"]))
        self.det.set_classes(self.w["classes"])
        from .view import SharedCamera
        self.cam = SharedCamera(open_camera(c))
        self.last = None                                  # 마지막 컬러 그림 (상자 그림 포함)

    def look(self, want=None) -> tuple:
        """(찾은 물체 목록, 버린 이유 목록, 테이블 높이). want가 ["tissue"]면 티슈, 아니면 컵."""
        self.sleep(self.w["settle_s"])
        p0 = np.asarray(self.flange(), float)
        for _ in range(5):                                # 움직일 때 쌓인 프레임을 버린다
            self.cam.read()
        shots = [self.cam.read() for _ in range(self.w["frames"])]
        p1 = np.asarray(self.flange(), float)
        if np.linalg.norm(p1[:3] - p0[:3]) > self.w["still_mm"]:
            raise PickError("찍는 동안 로봇이 움직였어요")
        color = shots[-1][0].copy()
        d = np.stack([s[1] for s in shots]).astype(np.float32)
        d[d == 0] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                depth = np.nan_to_num(np.nanmedian(d, axis=0))
        T = pose_to_T(p1) @ self.X
        table = table_height(on_table(cloud(depth, self.cam.K, T, step=4), self.w), self.w["table_z_range"], self.w["table_min_ratio"])
        if want == ["tissue"]:
            self.last = color
            try:
                t = find_tissue(depth, self.cam.K, T, table, self.w, rough=T[2, 2] > -np.cos(np.radians(self.w["rough_tilt_deg"])))
            except PickError as e:
                return [], [str(e)], table
            draw(self.last, t, self.cam.K, T)
            return [t], [], table
        res = self.det.predict(color, conf=self.conf, verbose=False)[0]
        cups, bad = [], []
        try:
            c = find_red_cup(color, depth, self.cam.K, T, table, self.w)
            cups += [c] if c else []
        except PickError as e:
            bad.append(f"빨간 컵: {e}")
        for box, cls, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                  res.boxes.conf.cpu().numpy(), strict=True):
            name = self.w["classes"][int(cls)]
            try:
                cups.append(measure_cup(cloud(depth, self.cam.K, T, box), table, self.w, name, float(conf)))
            except PickError as e:
                bad.append(f"{name} {conf:.2f}: {e}")
        self.last = res.plot()
        scene, ok = cloud(depth, self.cam.K, T, step=3), []
        for c in cups:
            if crowded(scene, c, self.w):
                bad.append(f"{c.name}: 옆에 높은 물건이 가까워서 손가락이 닿을 수 있어요")
            else:
                ok.append(c)
                draw(self.last, c, self.cam.K, T)
        cups = ok
        return cups, bad, table

    def close(self) -> None:
        self.cam.close()
