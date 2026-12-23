"""손목(플랜지)에 달린 카메라로 컵 하나를 찾아 잡는다: 잡기 → 들기 → (놔) 제자리에 내려놓기.
손에 건네주기(hand_over)는 tools/serve_robot.py(시선 웹)만 쓴다: 건네줄 곳으로 천천히 가서, 사람이 위로 들어 올리면 연다.

카메라가 로봇과 함께 움직이므로 '카메라 → 로봇' 변환은 볼 때마다 바뀐다: base_T_cam = base_T_flange · flange_T_cam.
그래서 멈춘 자세에서만 보고, 움직이는 동안은 힘만 감시한다. 이동 중 손은 보지 못한다 → 작업 공간에 사람이 없어야 한다.
"""
from __future__ import annotations

from dataclasses import dataclass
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


def find_tissue(depth, K, T, table_z, w) -> Cup:
    """곽티슈에서 나온 티슈의 가장 솟은 모서리 → 집을 곳, 손끝 높이, 손가락 방향 (모서리에 직각). 갑은 잡지 않는다."""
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
        raise PickError(f"티슈 갑처럼 보이는 것이 {len(boxes)}개예요")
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
    lab, n = ndimage.label(ndimage.binary_opening(m & (z > top + 8), iterations=2))
    if not n:
        raise PickError("갑 위로 나온 티슈가 안 보여요")
    q = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    peak = float(np.percentile(z[q], 98))
    if peak - top < t["min_rise_mm"]:
        raise PickError(f"티슈가 갑 위로 {peak - top:.0f}mm만 나와 있어요. {t['min_rise_mm']}mm 넘게 세워 주세요")
    edge = P[q & (z > peak - 5)][:, :2]
    if len(edge) < 40:
        raise PickError("티슈의 솟은 부분이 너무 작게 보여요")
    mid = edge.mean(0)
    along = np.linalg.eigh(np.cov((edge - mid).T))[1][:, 1]
    across = np.array([-along[1], along[0]])
    side = np.sign((np.median(P[q][:, :2], 0) - mid) @ across) or 1.0
    xy = mid + across * side * t["inset_mm"]
    return Cup("tissue", float(xy[0]), float(xy[1]), peak, top, 0.0, 1.0, top + float(np.clip(peak - top - t["bite_mm"], *t["tip_clear_mm"])),
               float(np.degrees(np.arctan2(across[1], across[0])) % 180))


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


def make_plan(cfg: dict, cup: Cup, abc) -> tuple:
    """(계획, 장면). 컵은 둥글어서 지금 손목 방향 그대로, 티슈는 솟은 모서리에 직각으로 손목을 돌려 내려간다."""
    w, r = cfg["wrist"], cfg["robot"]
    z = max(cup.top_z - w["grasp_dz"], cup.table_z + w["table_clear_mm"])
    now = yaw = wrap180(abc_to_yaw([abc[0], 180.0, abc[2]]))
    if cup.tip_z is not None:
        z = max(cup.tip_z, cfg["safety"]["min_z"])
    if cup.angle is not None:                         # grasp_yaw_offset 90 = 손가락이 툴 x축, 0 = 툴 y축 (hw/finger.py)
        yaw = cup.angle - (90.0 - cfg["plan"]["grasp_yaw_offset"])
        yaw = now + (yaw - now + 90.0) % 180.0 - 90.0        # 180도 대칭이라 덜 도는 쪽
    down = yaw_to_abc(round(wrap180(yaw), 2), r["tool_down_abc"])
    o = SceneObject("cup_0", "red_cup", [cup.x, cup.y, cup.table_z], [], cup.height, cup.diameter / 2)
    kp = [Keypose([cup.x, cup.y, r["travel_z"]], down, grip="open", vel=w["vel_move"], tag="pick:above"),
          Keypose([cup.x, cup.y, z], down, grip="close", vel=w["vel_down"], tag="pick:grasp"),
          Keypose([cup.x, cup.y, w["tissue"]["lift_z"] if cup.name == "tissue" else r["travel_z"]], down, vel=w["vel_move"], tag="pick:lift", holding=o.id)]
    return Plan(steps=[Step("pick", {"object": o.id})], keyposes=kp), Scene(objects=[o])


# ───────── 움직임 ─────────
class WristPicker:
    def __init__(self, cfg: dict, robot, gripper, gate, say: Callable[[str], None] = print,
                 confirm: Optional[Callable[[str], bool]] = None):
        self.cfg, self.robot, self.g, self.gate, self.say = cfg, robot, gripper, gate, say
        self.confirm = confirm
        self.rec, self.rec_task, self.width = None, "", None             # --record일 때만 Recorder
        self.via: Optional[list] = None                    # 홈이 기울어진 자세일 때 거쳐 가는, 똑바로 아래를 보는 관절 자세
        self.held: Optional[Cup] = None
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
                rb.spin_once(1.0 / (self.cfg["wrist"]["record"]["state_hz"] if self.rec and self.rec.stream is None else self.cfg["executor"]["monitor_hz"]))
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
            if self._go([cur[0], cur[1], home_z], self.robot.current_abc(), self.cfg["wrist"]["vel_down"]):
                raise PickError("올라가다가 무언가에 닿아 멈췄어요")
        self._ready()
        self.robot.move_home(vel=self.cfg["checks"]["home_vel"])
        self._ready()
        if self.via and not self.at_home():
            raise PickError("홈까지 가지 못했어요. 펜던트를 확인하세요")

    def down_pose(self) -> None:
        """기울어진 홈에서 바로 내려가지 않게, 높은 곳에서 그리퍼를 똑바로 세운다. 똑바르지 않으면 예외."""
        from .checks import tool_down_error_deg
        if not self.via:
            return
        self._ready()
        self.robot.move_home(vel=self.cfg["checks"]["home_vel"], joints=self.via)
        self._ready()
        off = tool_down_error_deg(self.cfg, self.robot.current_abc())
        if off > self.cfg["checks"]["home_abc_tol_deg"]:
            raise PickError(f"그리퍼가 똑바로 아래를 보지 않아요 ({off:.0f}도). 내려가지 않습니다")

    def closer_look(self, first: Cup, cups: list) -> Cup:
        """똑바로 위에서 다시 잰 값이 있으면 그것을 쓴다. 많이 다르면 물체가 움직인 것이니 그만둔다."""
        same = [c for c in cups if c.name == first.name]
        if len(same) != 1:
            return first                                   # 화면 밖이거나 헷갈리면 홈에서 잰 값
        d = float(np.hypot(same[0].x - first.x, same[0].y - first.y))
        if d > self.cfg["wrist"]["relook_mm"]:
            raise PickError(f"두 번 잰 위치가 {d:.0f}mm 달라요. 물체가 움직였나요?")
        self.say(f"가까이서 다시 재니 {d:.0f}mm 차이예요")
        return same[0]

    def plan(self, cup: Cup) -> Plan:
        plan, scene = make_plan(self.cfg, cup, self.robot.current_abc())
        res = self.gate.check(plan, scene, start_xyz=self.robot.current_xyz())
        if res.decision != Decision.EXECUTE:
            raise PickError("; ".join(res.reasons))
        return res.plan

    def _grip(self, cmd: str) -> bool:
        if self.rec:
            self.rec.grip = cmd
            self.rec.event(cmd)
        ok = self.g.open() if cmd == "open" else self.g.close()
        self._ready()                                      # 조이다가 충돌로 멈췄으면 들어 올리지 않는다
        if self.rec:
            self.rec.event(cmd + "_done", width=round(float(self.g.width()), 1))
        return bool(ok)

    def pick(self, cup: Cup, plan: Plan) -> bool:
        if self.rec is None:
            return self._pick(cup, plan)
        self.width = self.lift_width = None
        self.rec.begin(task=self.cfg["wrist"]["record"]["tasks"].get(cup.name, self.rec_task), said=self.rec_task, object=cup.name, xy=[round(cup.x, 1), round(cup.y, 1)], top_z=round(cup.top_z, 1),
                       tip_z=round(plan.keyposes[1].xyz[2], 1), angle=cup.angle)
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
        above, grasp, lift = plan.keyposes
        self.sure = True
        self._grip("open")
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
            return self._pull(cup, grasp, lift, width, air_z)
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

    def _pull(self, cup: Cup, grasp, lift, width: float, air_z: float) -> bool:
        """티슈를 위로 뽑는다. 얇아서 폭으로는 잡았는지 모른다 → 사람에게 묻거나, 못 물으면 '확인 안 됨'으로 남긴다."""
        self.held, self.grasp = cup, grasp
        if self._go(lift.xyz, lift.abc, lift.vel, limit=self.cfg["wrist"]["travel_force_n"], pull_from=air_z):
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
        table = table_height(cloud(depth, self.cam.K, T, step=4), self.w["table_z_range"], self.w["table_min_ratio"])
        if want == ["tissue"]:
            self.last = color
            try:
                t = find_tissue(depth, self.cam.K, T, table, self.w)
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
