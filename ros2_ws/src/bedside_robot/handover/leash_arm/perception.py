"""AMP1 — 눈: 카메라 → 물체·손 검출 → 로봇 좌표 → 장면(Scene).

실제 모드: RealSense D435 (테이블 위 고정) + YOLO-World(글로 물체 찾기) + MediaPipe Hands
          날카로운 물체는 손잡이에 ArUco 마커를 붙여 날 방향(tip_dir)을 알아낸다.
모의 모드: MockWorld에서 장면을 그대로 읽는다.

인식에 실패하면(프레임 없음, 예외) Scene.ok=False를 돌려준다 → 게이트 3이 정지시킨다 (fail-closed).
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from .config import resolve
from .geom import wrap180
from .types import Scene, SceneObject
from .world import MockWorld


class PerceptionError(RuntimeError):
    pass


# ───────────────────────── 카메라 ─────────────────────────
class RealSenseCamera:
    def __init__(self, cfg: dict):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise PerceptionError("pyrealsense2가 필요합니다: pip install pyrealsense2") from e
        c = cfg["camera"]
        self.pipe = rs.pipeline()
        conf = rs.config()
        conf.enable_stream(rs.stream.color, c["width"], c["height"], rs.format.bgr8, c["fps"])
        conf.enable_stream(rs.stream.depth, c["width"], c["height"], rs.format.z16, c["fps"])
        prof = self.pipe.start(conf)
        self.align = rs.align(rs.stream.color)
        self.depth_scale_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]], dtype=float)
        self.stamp = None                                 # 마지막 그림이 찍힌 시각 (time.monotonic 기준). 모르면 None
        for _ in range(c["warmup_frames"]):
            self.pipe.wait_for_frames()
        self.read()

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """(컬러 BGR, 깊이 mm) — 깊이는 컬러에 정렬됨."""
        fr = self.align.process(self.pipe.wait_for_frames())
        cf, df = fr.get_color_frame(), fr.get_depth_frame()
        if not cf or not df:
            raise PerceptionError("카메라 프레임 없음")
        color = np.asanyarray(cf.get_data())
        depth = np.asanyarray(df.get_data()).astype(np.float32) * self.depth_scale_mm
        # 받은 시각은 찍힌 시각보다 약 36ms 늦다 (확인함: 2026-12-23, D435i 848x480 30fps, 컬러와 깊이의 시각 차 0ms)
        ok = cf.get_frame_timestamp_domain().name in ("global_time", "system_time")
        self.stamp = time.monotonic() - (time.time() - cf.get_timestamp() / 1000.0) if ok else None
        return color, depth

    def deproject(self, u: float, v: float, z_mm: float) -> np.ndarray:
        K = self.K
        return np.array([(u - K[0, 2]) * z_mm / K[0, 0], (v - K[1, 2]) * z_mm / K[1, 1], z_mm])

    def close(self):
        self.pipe.stop()


def median_depth(depth: np.ndarray, u: float, v: float, r: int) -> float:
    """(u, v) 주변 (2r+1)² 픽셀 중 유효한 깊이의 중앙값. 없으면 0."""
    h, w = depth.shape
    u, v = int(round(u)), int(round(v))
    patch = depth[max(0, v - r):min(h, v + r + 1), max(0, u - r):min(w, u + r + 1)]
    vals = patch[patch > 0]
    return float(np.median(vals)) if vals.size else 0.0


def long_axis_px(depth: np.ndarray, box, min_height_mm: float, min_pixels: int):
    """검출 상자 안에서 물체의 긴 축 양끝 픽셀을 구한다 (하드웨어 없이 테스트 가능한 순수 함수).

    1) 상자 테두리 픽셀의 깊이 중앙값 = 테이블 깊이
    2) 테이블보다 min_height_mm 이상 가까운 픽셀 = 물체
    3) 물체 픽셀 좌표의 주성분(PCA) 방향 = 긴 축, 투영 범위의 양끝 = 끝점
    물체 픽셀이 min_pixels보다 적으면 None (호출자가 상자 모양으로 대신 계산).
    """
    h, w = depth.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    roi = depth[y1:y2 + 1, x1:x2 + 1]
    border = np.concatenate([roi[0], roi[-1], roi[:, 0], roi[:, -1]])
    border = border[border > 0]
    if border.size == 0:
        return None
    table = float(np.median(border))
    vs, us = np.nonzero((roi > 0) & (roi < table - min_height_mm))
    if us.size < min_pixels:
        return None
    pts = np.c_[us + x1, vs + y1].astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    proj = (pts - c) @ axis
    return tuple(c + axis * proj.min()), tuple(c + axis * proj.max())


def stable_order(dets: list) -> list:
    """같은 종류 물체에 위치 순(x, y)으로 번호를 붙여, 프레임이 바뀌어도 id가 뒤섞이지 않게 한다.
    dets: [(label, base_xyz, ...)] → 같은 순서 기준으로 정렬된 목록."""
    return sorted(dets, key=lambda d: (d[0], round(float(d[1][0]), -1), round(float(d[1][1]), -1)))


# ───────────────────────── 캘리브레이션 계산 ─────────────────────────
def rigid_transform(cam_pts, base_pts) -> np.ndarray:
    """카메라 좌표 점들 ↔ 로봇 좌표 점들로 4x4 강체 변환을 구한다 (Kabsch, 3점 이상).

    측정 방법(S5 tools/calibrate.py): ArUco 마커 중심을 카메라로 재고, 같은 점을 로봇 TCP로 찍는다.
    """
    A, B = np.asarray(cam_pts, float), np.asarray(base_pts, float)
    if A.shape != B.shape or A.ndim != 2 or A.shape[1] != 3 or len(A) < 3:
        raise ValueError("같은 개수(3개 이상)의 3D 점 쌍이 필요합니다")
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])   # 반사 방지
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T


def calib_errors(T: np.ndarray, cam_pts, base_pts) -> np.ndarray:
    """점별 오차 (mm)."""
    A = np.c_[np.asarray(cam_pts, float), np.ones(len(cam_pts))]
    pred = (T @ A.T).T[:, :3]
    return np.linalg.norm(pred - np.asarray(base_pts, float), axis=1)


def calib_error(T: np.ndarray, cam_pts, base_pts) -> float:
    """평균 오차 (mm)."""
    return float(calib_errors(T, cam_pts, base_pts).mean())


def apply_T(T: np.ndarray, p) -> np.ndarray:
    return (T @ np.r_[np.asarray(p, float), 1.0])[:3]


# ───────────────────────── 실제 인식기 ─────────────────────────
class RealPerception:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.pc = cfg["perception"]
        self.r_px = cfg["camera"]["depth_median_radius_px"]
        path = resolve(cfg, cfg["camera"]["extrinsics_file"])
        try:
            self.T = np.load(path)
        except FileNotFoundError as e:
            raise PerceptionError(f"캘리브레이션 파일이 없습니다: {path} (tools/calibrate.py 먼저 실행)") from e
        self.cam = RealSenseCamera(cfg)
        try:
            from ultralytics import YOLOWorld
            import mediapipe as mp
            import cv2
        except ImportError as e:
            raise PerceptionError("ultralytics, mediapipe, opencv-contrib-python이 필요합니다") from e
        self.cv2 = cv2
        self.det = YOLOWorld(self.pc["yolo_world_weights"])
        self.det.set_classes(self.pc["classes"])
        self.hands = mp.solutions.hands.Hands(max_num_hands=self.pc["max_hands"],
                                              min_detection_confidence=self.pc["hand_conf"])
        dict_id = getattr(cv2.aruco, self.pc["aruco_dict"])
        self.aruco = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dict_id),
                                             cv2.aruco.DetectorParameters())
        self.last_color: Optional[np.ndarray] = None   # 대시보드 오버레이용 (S7)
        self.last_dets: list = []

    def _pix_to_base(self, depth, u, v, z_mm: Optional[float] = None) -> Optional[np.ndarray]:
        z = median_depth(depth, u, v, self.r_px) if z_mm is None else z_mm
        if z <= 0:
            return None
        return apply_T(self.T, self.cam.deproject(u, v, z))

    def _yaw(self, depth, box, z_mm) -> float:
        """물체 긴 축 방향 (로봇 좌표). 깊이로 물체 모양을 뽑아 PCA로 구하고, 실패하면 상자 긴 변으로 대신한다."""
        ends = long_axis_px(depth, box, self.pc["yaw_min_height_mm"], self.pc["yaw_min_pixels"])
        if ends is None:
            x1, y1, x2, y2 = box
            cu, cv = (x1 + x2) / 2, (y1 + y2) / 2
            ends = ((x1, cv), (x2, cv)) if (x2 - x1) >= (y2 - y1) else ((cu, y1), (cu, y2))
        a, b = ends
        pa, pb = self._pix_to_base(depth, *a, z_mm=z_mm), self._pix_to_base(depth, *b, z_mm=z_mm)
        d = pb[:2] - pa[:2]
        return wrap180(math.degrees(math.atan2(d[1], d[0])))

    def sense(self) -> Scene:
        near = float(self.cfg["scene"]["relation_near_mm"])
        try:
            color, depth = self.cam.read()
        except Exception:
            return Scene(stamp=time.time(), near_mm=near, ok=False)
        self.last_color = color
        cv2 = self.cv2

        # 손잡이 마커 (날카로운 물체의 날 방향 계산용)
        markers = []
        corners, ids, _ = self.aruco.detectMarkers(color)
        if ids is not None:
            for c in corners:
                cu, cv = c[0].mean(0)
                p = self._pix_to_base(depth, cu, cv)
                if p is not None:
                    markers.append(p)

        raw: list = []
        self.last_dets = []
        res = self.det.predict(color, conf=self.pc["conf_threshold"], verbose=False)[0]
        for box, cls, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                  res.boxes.conf.cpu().numpy(), strict=True):
            name = self.pc["classes"][int(cls)]
            label = self.pc["class_map"].get(name)
            if label is None:
                continue
            u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            z = median_depth(depth, u, v, self.r_px)
            if z <= 0:
                continue                       # 깊이 없음 → 이 물체는 빼고 진행
            top = self._pix_to_base(depth, u, v, z_mm=z)
            oc = self.cfg["objects"][label]
            base = top.copy()
            base[2] = max(0.0, top[2] - oc["height"])      # 윗면 → 바닥 중심
            tip = None
            if "sharp" in oc["attrs"] and markers:
                m = min(markers, key=lambda q: np.linalg.norm(q[:2] - base[:2]))
                d = base[:2] - m[:2]                       # 손잡이 → 중심 = 날 끝 방향
                n = float(np.linalg.norm(d))
                if n <= self.pc["sharp_marker_max_dist_mm"] and n > 1e-6:
                    tip = (d / n).tolist()
            raw.append((label, base, oc, self._yaw(depth, box, z), tip, float(conf), box.tolist()))

        objs: list[SceneObject] = []
        counts: dict = {}
        for label, base, oc, yaw, tip, conf, box in stable_order(raw):
            i = counts.get(label, 0)
            counts[label] = i + 1
            objs.append(SceneObject(id=f"{label}_{i}", label=label, pos=base.tolist(),
                                    attrs=list(oc["attrs"]), height=float(oc["height"]),
                                    footprint_r=float(oc["footprint_r"]), yaw=yaw, tip_dir=tip, conf=conf))
            self.last_dets.append({"id": objs[-1].id, "box": box})

        hands = []
        hr = self.hands.process(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
        if hr.multi_hand_landmarks:
            H, W = depth.shape
            for lm in hr.multi_hand_landmarks:
                pts = np.array([(l.x * W, l.y * H) for l in lm.landmark])
                u, v = pts.mean(0)
                p = self._pix_to_base(depth, u, v)
                if p is not None:
                    hands.append(p.tolist())
        return Scene(objects=objs, hands=hands, stamp=time.time(), near_mm=near, ok=True)


class MockPerception:
    def __init__(self, world: MockWorld):
        self.world = world

    def sense(self) -> Scene:
        s = self.world.snapshot()
        s.stamp = time.time()
        return s


def _try_hands_fn(cfg: dict):
    """고정 배치 모드에서도 카메라가 살아 있으면 손은 MediaPipe로 본다. 안 되면 None."""
    try:
        import cv2
        import mediapipe as mp
        cam = RealSenseCamera(cfg)
        T = np.load(resolve(cfg, cfg["camera"]["extrinsics_file"]))
        hands = mp.solutions.hands.Hands(max_num_hands=cfg["perception"]["max_hands"],
                                         min_detection_confidence=cfg["perception"]["hand_conf"])
    except Exception:
        return None

    def fn() -> list:
        color, depth = cam.read()
        hr = hands.process(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
        out = []
        if hr.multi_hand_landmarks:
            H, W = depth.shape
            for lm in hr.multi_hand_landmarks:
                u, v = np.array([(l.x * W, l.y * H) for l in lm.landmark]).mean(0)
                z = median_depth(depth, u, v, cfg["camera"]["depth_median_radius_px"])
                if z > 0:
                    out.append(apply_T(T, cam.deproject(u, v, z)).tolist())
        return out
    return fn


def make_perception(cfg: dict, world: Optional[MockWorld] = None):
    if cfg["mode"] == "mock":
        if world is None:
            raise PerceptionError("mock 모드에는 MockWorld가 필요합니다")
        return MockPerception(world)
    if cfg["perception"]["detector"] == "static":
        import warnings
        from .hw.static import StaticPerception, load_layout
        objs = load_layout(cfg, resolve(cfg, cfg["perception"]["static_layout_file"]))
        fn = _try_hands_fn(cfg)
        if fn is None:
            warnings.warn("고정 배치 모드: 카메라 손 감지를 쓸 수 없습니다. 게이트 3은 하드웨어 충돌 감지에만 기댑니다.", stacklevel=2)
        return StaticPerception(cfg, objs, fn)
    return RealPerception(cfg)
