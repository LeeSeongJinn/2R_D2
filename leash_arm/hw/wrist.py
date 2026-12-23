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
    tip_z: Optional[float] = None        # 과일: 계산된 손끝 높이
    angle: Optional[float] = None        # 과일: 손가락이 벌어지는 방향 (로봇 좌표, 도)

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


def find_target(text: str, w: dict) -> Optional[tuple]:
    """말에서 잡을 물체 찾기 → (이름, 검출 이름들). 띄어쓰기는 무시, 긴 이름 먼저."""
    t = "".join(text.split())
    for k in sorted(w["fruits"], key=len, reverse=True):
        if k in t:
            return k, [w["fruits"][k]]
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
    if len(kept) > 1 and hit[0].tip_z is None:        # 과일은 grasp_plan이 손가락 자리를 따로 본다
        gap = min(np.hypot(hit[0].x - k.x, hit[0].y - k.y) for k in kept if k is not hit[0])
        if gap < 150:
            raise PickError(f"옆 물체가 {gap:.0f}mm로 가까워서 손가락이 닿을 수 있어요")
    return hit[0]


def make_plan(cfg: dict, cup: Cup, abc) -> tuple:
    """(계획, 장면). 컵은 둥글어서 지금 손목 방향 그대로, 과일은 계산된 방향으로 손목을 돌려 내려간다."""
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
          Keypose([cup.x, cup.y, r["travel_z"]], down, vel=w["vel_move"], tag="pick:lift", holding=o.id)]
    return Plan(steps=[Step("pick", {"object": o.id})], keyposes=kp), Scene(objects=[o])


# ───────── 움직임 ─────────
class WristPicker:
    def __init__(self, cfg: dict, robot, gripper, gate, say: Callable[[str], None] = print,
                 confirm: Optional[Callable[[str], bool]] = None):
        self.cfg, self.robot, self.g, self.gate, self.say = cfg, robot, gripper, gate, say
        self.confirm = confirm
        self.held: Optional[Cup] = None
        self.grasp: Optional[Keypose] = None

    def _go(self, xyz, abc, vel, stop_on_force: bool = True) -> bool:
        """힘을 보며 이동. 무언가에 닿아 멈췄으면 True. 도착하지 못하면 예외."""
        rb, r = self.robot, self.cfg["robot"]
        rb.spin_once(self.cfg["wrist"]["settle_s"])
        base = rb.tool_force()[:3]
        t0 = rb.now()
        try:
            rb.movel_async(xyz, abc, vel, r["acc_default"])
            while not rb.is_moving() and rb.now() - t0 < r["start_wait_s"]:
                rb.spin_once(r["poll_s"])
            while rb.is_moving():
                rb.spin_once(1.0 / self.cfg["executor"]["monitor_hz"])
                if stop_on_force and float(np.linalg.norm(rb.tool_force()[:3] - base)) > r["place_force_n"]:
                    with hold_signals():
                        rb.stop_and_wait()
                    return True
                if rb.now() - t0 > self.cfg["executor"]["move_timeout_s"]:
                    raise PickError("이동이 너무 오래 걸려 멈췄어요")
        except BaseException:
            rb.stop_and_wait()
            raise
        off = float(np.linalg.norm(rb.current_xyz() - np.asarray(xyz, float)))
        if off > self.cfg["checks"]["position_tol_mm"]:
            raise PickError(f"목표에서 {off:.1f}mm 떨어진 곳에 멈췄어요. 펜던트 오류를 확인하세요")
        return False

    def look_pose(self) -> None:
        """낮으면 먼저 똑바로 올라간 뒤 홈으로."""
        cur, z = self.robot.current_xyz(), self.cfg["robot"]["travel_z"]
        home_z = min(z, 200.0)
        if cur[2] < home_z - 5:
            if self._go([cur[0], cur[1], home_z], self.robot.current_abc(), self.cfg["wrist"]["vel_down"]):
                raise PickError("올라가다가 무언가에 닿아 멈췄어요")
        self.robot.move_home(vel=self.cfg["checks"]["home_vel"])

    def plan(self, cup: Cup) -> Plan:
        plan, scene = make_plan(self.cfg, cup, self.robot.current_abc())
        res = self.gate.check(plan, scene, start_xyz=self.robot.current_xyz())
        if res.decision != Decision.EXECUTE:
            raise PickError("; ".join(res.reasons))
        return res.plan

    def pick(self, cup: Cup, plan: Plan) -> bool:
        above, grasp, lift = plan.keyposes
        self.g.open()
        if self._go(above.xyz, above.abc, above.vel):
            raise PickError("물체 위로 가다가 무언가에 닿아 멈췄어요")
        if self.confirm and not self.confirm("물체 바로 위인가요? 물체가 두 손가락 사이로 들어갈 방향인가요? 내려가서 잡습니다 (y/n)"):
            raise PickError("내려가지 않았어요. 어느 쪽으로 어긋났는지 알려 주세요")
        if self._go(grasp.xyz, grasp.abc, grasp.vel):
            self._go(above.xyz, above.abc, grasp.vel, stop_on_force=False)
            raise PickError("잡기 전에 닿아서 멈추고 올라왔어요. 컵 위치가 어긋난 것 같아요")
        ok = self.g.close()
        width = self.g.width()
        if not ok or (width >= 0 and abs(width - cup.diameter) > self.cfg["wrist"]["held_width_tol_mm"]):
            self.g.open()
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

    def hand_over(self, plan: Plan) -> bool:
        """건네줄 곳으로 천천히 가서 기다린다. 사람이 위로 handover_lift_n 이상을 handover_hold_s 동안 주면 연다.
        받으면 True. handover_timeout_s 안에 안 받으면 집었던 자리에 돌려놓고 False.
        기준 힘은 도착해서 멈춘 뒤에 잰다 (출발 가속 때의 힘 변화를 받는 힘으로 착각하지 않게)."""
        w, rb = self.cfg["wrist"], self.robot
        offer, retreat = plan.keyposes
        if self._go(offer.xyz, offer.abc, offer.vel):
            raise PickError("건네주러 가다가 무언가에 닿아 멈췄어요. 물체는 잡은 채로 있어요")
        rb.spin_once(w["settle_s"])
        base = self._fz()
        self.say("받아 주세요. 물체를 잡고 살짝 위로 들어 올리면 놓을게요")
        dt = 1.0 / self.cfg["checks"]["force_hz"]
        t0, since = rb.now(), None
        while rb.now() - t0 < w["handover_timeout_s"]:
            rb.spin_once(dt)
            up = w["handover_up_sign"] * (rb.tool_force_z() - base)
            if up < w["handover_lift_n"]:
                since = None
                continue
            since = rb.now() if since is None else since
            if rb.now() - since >= w["handover_hold_s"]:
                self.g.open()
                self.held = self.grasp = None
                self.say(f"건네드렸어요 (위로 {up:.1f}N)")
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
            raise PickError("들고 있는 컵이 없어요")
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
        self._c, self._pair, self.K = {}, None, None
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
            self._pair = (c, d)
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
        return pair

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
        from ultralytics import YOLO
        self.fruit = YOLO(resolve(cfg, self.w["fruit_weights"]))
        self.cam = open_camera(c)
        self.last = None                                  # 마지막 컬러 그림 (상자 그림 포함)

    def _fruits(self, color, depth, T, table, want) -> tuple:
        from .grasp_plan import NoGrasp, plan
        res = self.fruit.predict(color, conf=self.w["fruit_conf"], verbose=False)[0]
        self.last = res.plot()
        found = [(res.names[int(c)], float(p), [float(v) for v in b]) for c, p, b in zip(
            res.boxes.cls, res.boxes.conf, res.boxes.xyxy, strict=True)]
        out, bad = [], []
        h, wd = depth.shape
        for i, (name, conf, b) in enumerate(found):
            if want is not None and name not in want:
                continue
            if min(b[0], b[1], wd - b[2], h - b[3]) < 4:
                bad.append(f"{name} {conf:.2f}: 화면 끝에 걸려 있어요")
                continue
            try:
                g = plan(depth, self.cam.K.ravel(), T, b, [q[2] for j, q in enumerate(found) if j != i])
            except NoGrasp as e:
                bad.append(f"{name} {conf:.2f}: {e}")
                continue
            if abs(g["surf"] - table) > 10:
                bad.append(f"{name} {conf:.2f}: 물체 옆 바닥({g['surf']:.0f}mm)이 테이블({table:.0f}mm)과 달라요")
                continue
            out.append(Cup(name, float(g["xy"][0]), float(g["xy"][1]), g["top"], table, g["width"], conf,
                           g["tip"], g["angle"]))
        return out, bad, table

    def look(self, want=None) -> tuple:
        """(찾은 물체 목록, 버린 이유 목록, 테이블 높이). want가 과일이면 과일 모델, 아니면 컵."""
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
        if want and set(want) <= set(self.w["fruits"].values()):
            return self._fruits(color, depth, T, table, want)
        res = self.det.predict(color, conf=self.conf, verbose=False)[0]
        cups, bad = [], []
        for box, cls, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                  res.boxes.conf.cpu().numpy(), strict=True):
            name = self.w["classes"][int(cls)]
            try:
                cups.append(measure_cup(cloud(depth, self.cam.K, T, box), table, self.w, name, float(conf)))
            except PickError as e:
                bad.append(f"{name} {conf:.2f}: {e}")
        self.last = res.plot()
        return cups, bad, table

    def close(self) -> None:
        self.cam.close()
