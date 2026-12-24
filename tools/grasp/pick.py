"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--dry-run 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

  venvs/grasp/bin/python tools/grasp/pick.py --dry-run   로봇을 움직이지 않는다: 무엇을 어디서 잡을지만 보여 준다
  venvs/grasp/bin/python tools/grasp/pick.py             단계마다 Enter를 눌러야 움직인다
  venvs/grasp/bin/python tools/grasp/pick.py --auto      시작할 때 한 번만 묻고 끝까지 간다 (위의 것이 된 뒤에)
  ... --target bottle                             YOLO(objects-yolo v1, 아직 approve 전)가 물병으로 본 것만 잡는다
  ... --target bottle --model                     잡는 자세를 GraspGen-X(MLflow graspgenx v1, approve 전)가 정한다
  ... --dry-run --flange x y z a b c   드라이버 없이 계산만 (플랜지 posx를 직접 넣는다)

저장소 폴더(direnv)에서, 드라이버(roboton)를 켠 뒤 실행한다. 손목 카메라는 이 PC의 USB에 꽂거나, 다른 PC에서 /wrist_camera 토픽으로 보낸다.
테이블 위의 둥글고 작은 물건(가로 9.5cm 이하) 하나를 위에서 잡아 올리고, 제자리에 놓고 시작 자세로 돌아온다.
멈추기: 비상정지(가장 확실) 또는 Ctrl+C.
시험 전용이다: 사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다.
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HAND_EYE = ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy"   # 플랜지 → 컬러 카메라 (mm)
SRV = "/dsr01/dsr_controller2/"

# 길이 mm, 속도 mm/s. 처음 시험이라 느리게 둔다
DOWN_VEL, JOINT_VEL = 30.0, 10.0
WORK_X, WORK_Y = (300.0, 700.0), (-300.0, 300.0)   # 잡을 수 있는 범위
MAX_SIZE = 95.0          # 물건 가로. RG2 최대 110
HEIGHT = (50.0, 300.0)   # 테이블에서 물건 높이
GRIP_DOWN = 35.0         # 꼭대기에서 이만큼 내려가 잡는다
MIN_OVER_TABLE = 30.0    # 손끝은 테이블에서 이보다 낮게 가지 않는다
HOVER = 150.0            # 물건 위 대기 높이
CLEAR = 90.0             # 다른 물건과 최소 거리
FORCE_STEPS = 8          # 25 x 8 = 200 → 20N
HELD_MIN = 0.015         # 닫은 폭이 이보다 크면 잡은 것 [m]
LYING_RATIO = 1.5        # 위에서 본 긴 쪽이 좁은 쪽의 이 배수를 넘고 높이보다 길면 누운 물건으로 본다
GRIP_SLAB = 20.0         # 손가락 폭을 재는 띠의 절반 [mm]
MODEL_RAISE = 20.0       # 모델 손끝이 테이블 여유보다 낮으면 위로 올린다. 이보다 많이 올려야 하면 안 잡는다
PATH_CLEAR = 80.0        # 관절 이동 중 손끝이 가장 높은 물건보다 이만큼 위여야 한다
MAX_OUTSIDE = 0.15       # --target: 덩어리의 점이 YOLO 마스크 밖에 이보다 많으면 손이나 다른 것이 붙은 것으로 본다
MODEL_TIP = 0.19         # GraspGen-X RG2의 벌린 손끝까지 [m]. 실물 TCP(213mm)보다 짧게 잡아 더 깊이 들어가지 않게 한다
MODEL_SPREAD = 30.0      # 10번의 손끝 위치 편차(중앙값)가 이보다 크면 잡지 않는다
MODEL_MIN_RUNS = 7       # 10번 중 위에서 잡는 후보가 이보다 적게 나오면 잡지 않는다


def zyz(abc) -> np.ndarray:
    a, b, c = (math.radians(v) for v in abc)
    rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return rz(a) @ ry @ rz(c)


def capture_usb() -> tuple:
    """이 PC에 꽂힌 카메라 → (컬러 bgr, 깊이 mm, (fx, fy, cx, cy))."""
    import pyrealsense2 as rs
    pipe, conf = rs.pipeline(), rs.config()
    conf.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    conf.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    prof = pipe.start(conf)
    try:
        align = rs.align(rs.stream.color)
        frames = []
        for i in range(40):
            f = align.process(pipe.wait_for_frames())
            if i == 39:
                bgr = np.asanyarray(f.get_color_frame().get_data()).copy()
            if i >= 30:
                frames.append(np.asanyarray(f.get_depth_frame().get_data()).copy())
        k = f.get_color_frame().profile.as_video_stream_profile().get_intrinsics()
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
    finally:
        pipe.stop()
    return bgr, np.median(np.stack(frames), axis=0) * scale * 1000, (k.fx, k.fy, k.ppx, k.ppy)


def capture_topic(seconds: float = 10.0) -> tuple:
    """카메라가 다른 PC에 있을 때: /wrist_camera 압축 토픽에서 같은 것을 받는다 (tools/robot/camera_topic.sh)."""
    import cv2
    import rclpy
    from sensor_msgs.msg import CameraInfo, CompressedImage
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("grasp_pick_camera")
    color, depth, info = [], [], []
    for topic, kind, box in (("color/image_raw/compressed", CompressedImage, color),
                             ("aligned_depth_to_color/image_raw/compressedDepth", CompressedImage, depth),
                             ("color/camera_info", CameraInfo, info)):
        node.create_subscription(kind, "/wrist_camera/" + topic, box.append, 10)
    end = time.time() + seconds
    while time.time() < end and not (color and info and len(depth) >= 10):
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    if not (color and info and len(depth) >= 10):
        sys.exit(f"카메라 토픽이 안 들어와요 (/wrist_camera: 컬러 {len(color)}, 깊이 {len(depth)}, 정보 {len(info)}). 카메라 PC의 camera_topic.sh를 확인하세요")
    bgr = cv2.imdecode(np.frombuffer(color[-1].data, np.uint8), cv2.IMREAD_COLOR)
    # compressedDepth: 앞 12바이트는 설정, 뒤는 16비트 PNG (mm)
    frames = [cv2.imdecode(np.frombuffer(m.data[12:], np.uint8), cv2.IMREAD_UNCHANGED) for m in depth[-10:]]
    k = info[-1].k
    return bgr, np.median(np.stack(frames), axis=0).astype(float), (k[0], k[4], k[2], k[5])


def look(flange) -> tuple:
    """카메라 한 장 → 베이스 좌표의 점, 테이블 평면, 물건 덩어리."""
    import open3d as o3d
    import pyrealsense2 as rs
    usb = len(rs.context().query_devices()) > 0
    print("카메라:", "이 PC의 USB" if usb else "/wrist_camera 토픽")
    bgr, depth, (fx, fy, cx, cy) = capture_usb() if usb else capture_topic()
    v, u = np.nonzero((depth > 100) & (depth < 1300))
    z = depth[v, u]
    cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = zyz(flange[3:]), flange[:3]
    T = T @ np.load(HAND_EYE)
    pts = cam @ T[:3, :3].T + T[:3, 3]
    o3d.utility.random.seed(0)
    area = pts[(pts[:, 0] > 200) & (pts[:, 0] < 800) & (np.abs(pts[:, 1]) < 400) & (np.abs(pts[:, 2]) < 60)]
    if len(area) < 1000:
        sys.exit("테이블이 보이지 않아요")
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(area))
    plane, _ = cloud.segment_plane(6.0, 3, 2000)
    n, d = np.array(plane[:3]), plane[3]
    if n[2] < 0:
        n, d = -n, -d
    tilt = math.degrees(math.acos(min(1.0, n[2])))
    table = -d / n[2]
    if tilt > 3.0 or abs(table) > 40:
        sys.exit(f"테이블이 기울어 보이거나 높이가 이상해요 (기울기 {tilt:.1f}도, 높이 {table:.0f}mm). 보정을 확인하세요")
    h = pts @ n + d
    on = (h > 15) & (h < 400) & (pts[:, 0] > 250) & (pts[:, 0] < 750) & (np.abs(pts[:, 1]) < 350)
    ds = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[on])).voxel_down_sample(4.0)
    p = np.asarray(ds.points)
    lab = np.array(ds.cluster_dbscan(eps=15.0, min_points=10))
    objs = [p[lab == i] for i in range(lab.max() + 1) if (lab == i).sum() > 150] if len(lab) else []
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return objs, n, d, {"T": T, "K": K, "bgr": bgr}


def to_abc(R: np.ndarray) -> list:
    """3x3 회전 → 두산 posx의 ZYZ (A, B, C) [도]."""
    b = math.acos(float(np.clip(R[2, 2], -1, 1)))
    if math.sin(b) > 1e-6:
        a, c = math.atan2(R[1, 2], R[0, 2]), math.atan2(R[2, 1], -R[2, 0])
    elif R[2, 2] < 0:
        a, c = math.atan2(-R[1, 0], -R[0, 0]), 0.0
    else:
        a, c = math.atan2(R[1, 0], R[0, 0]), 0.0
    abc = [math.degrees(a), math.degrees(b), math.degrees(c)]
    assert np.allclose(zyz(abc), R, atol=1e-5)
    return abc


def wrist(approach: np.ndarray, finger: np.ndarray, now_abc) -> list:
    """손끝 방향(툴 z)과 손가락 벌림 방향(툴 x, URDF에서 확인) → 손목 자세. 손가락은 180도 대칭이라 덜 도는 쪽."""
    z = approach / np.linalg.norm(approach)
    x = finger - z * (finger @ z)
    x /= np.linalg.norm(x)
    now = zyz(now_abc)
    R = max((np.column_stack([s * x, np.cross(z, s * x), z]) for s in (1, -1)), key=lambda m: np.trace(now.T @ m))
    return to_abc(R)


def match_target(items: list, view: dict, mask: np.ndarray):
    """YOLO 마스크에 가장 많이 겹치는 덩어리 번호. 절반 넘게 겹치는 것이 없으면 None."""
    inv = np.linalg.inv(view["T"])
    best, ratio = None, 0.5
    for i, it in enumerate(items):
        c = it["points"] @ inv[:3, :3].T + inv[:3, 3]
        u = np.rint(c @ view["K"].T / c[:, 2:]).astype(int)
        ok = (c[:, 2] > 0) & (u[:, 0] >= 0) & (u[:, 0] < mask.shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < mask.shape[0])
        inside = float(mask[u[ok, 1], u[ok, 0]].sum()) / len(c)
        if inside > ratio:
            best, ratio = i, inside
    return best


def outside_ratio(points: np.ndarray, view: dict, mask: np.ndarray, margin: int = 12) -> float:
    """덩어리의 점 중 YOLO 마스크(가장자리 margin 화소 여유) 밖에 보이는 비율."""
    import cv2
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    inv = np.linalg.inv(view["T"])
    c = points @ inv[:3, :3].T + inv[:3, 3]
    u = np.rint(c @ view["K"].T / c[:, 2:]).astype(int)
    ok = (c[:, 2] > 0) & (u[:, 0] >= 0) & (u[:, 0] < mask.shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < mask.shape[0])
    return 1.0 - float(grown[u[ok, 1], u[ok, 0]].sum()) / len(points)


def find_target(view: dict, target: str) -> np.ndarray:
    """사진에서 target의 마스크. YOLO는 venvs/detect에서 따로 돌린다. 사진은 끝나면 지운다."""
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        image, out = Path(tmp) / "view.png", Path(tmp) / "mask.npy"
        cv2.imwrite(str(image), view["bgr"])
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run([str(ROOT / "venvs/detect/bin/python"), str(Path(__file__).with_name("yolo_mask.py")),
                        str(image), target, str(out)], check=True, env=env)
        return np.load(out)


def select_grasp(grasps: np.ndarray, scores: np.ndarray) -> tuple:
    """여러 번의 후보 중 가운데 것. (손끝 mm, 다가가는 방향, 손가락 방향, 점수, 편차 mm), 못 고르면 ValueError."""
    if len(grasps) < MODEL_MIN_RUNS:
        raise ValueError(f"위에서 잡는 후보가 {len(grasps)}번만 나왔어요")
    tips = (grasps[:, :3, 3] + MODEL_TIP * grasps[:, :3, 2]) * 1000
    dist = np.linalg.norm(tips[:, None] - tips[None], axis=2)
    i = int(dist.sum(1).argmin())
    spread = float(np.median(dist[i]))
    if spread > MODEL_SPREAD:
        raise ValueError(f"후보가 {spread:.0f}mm씩 흔들려요")
    return tips[i], grasps[i, :3, 2], grasps[i, :3, 0], float(scores[i]), spread


def model_grasp(points_mm: np.ndarray) -> tuple:
    """물건의 점 → GraspGen-X 후보. venvs/graspgenx에서 따로 돌린다."""
    with tempfile.TemporaryDirectory() as tmp:
        pc, out = Path(tmp) / "points.npy", Path(tmp) / "grasps.npz"
        np.save(pc, points_mm / 1000)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run([str(ROOT / "venvs/graspgenx/bin/python"), str(Path(__file__).with_name("model_grasp.py")),
                        str(pc), str(out)], check=True, env=env)
        r = np.load(out)
        return r["grasps"], r["scores"]


def draw(view: dict, tip, approach, finger, width: float, path: Path) -> None:
    """고른 자세를 사진에 그린다."""
    import cv2
    inv = np.linalg.inv(view["T"])

    def px(p):
        c = inv[:3, :3] @ p + inv[:3, 3]
        u = view["K"] @ (c / c[2])
        return int(u[0]), int(u[1])
    img, half, back = view["bgr"].copy(), finger * width * 500, -approach * 60
    l, r = tip + half, tip - half
    for p, q in ((l, l + back), (r, r + back), (l + back, r + back), (tip + back, tip + back * 2)):
        cv2.line(img, px(p), px(q), (0, 0, 255), 3, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def describe(objs, n, d) -> list:
    import cv2
    out = []
    for o in objs:
        h = o @ n + d
        height = float(np.percentile(h, 98))
        xy = o[h > height - 15][:, :2].mean(0)                       # 중심은 꼭대기(뚜껑)에서
        near = o[h > height - GRIP_DOWN - 10]                        # 크기는 손가락이 닿는 높이에서 (아래 가장자리는 깊이 잡음이 많다)
        box = cv2.boxPoints(cv2.minAreaRect(near[:, :2].astype(np.float32)))
        short, long = sorted((box[1] - box[0], box[2] - box[1]), key=np.linalg.norm)
        lying = np.linalg.norm(long) > LYING_RATIO * np.linalg.norm(short) and np.linalg.norm(long) > height
        size = np.linalg.norm(short if lying else long)          # 누운 물건은 좁은 쪽을 가로질러 잡는다
        across = np.array([*(short / np.linalg.norm(short)), 0.0]) if lying else None
        table = float(-(d + n[0] * xy[0] + n[1] * xy[1]) / n[2])
        out.append({"xy": xy, "height": height, "size": float(size), "across": across, "table": table, "points": o})
    return out


def grip_span(points: np.ndarray, tip: np.ndarray, finger: np.ndarray) -> float:
    """손끝 자리에서 손가락이 벌어지는 방향으로 물건이 차지하는 폭 [mm]."""
    f = finger[:2] / np.linalg.norm(finger[:2])
    rel = points[:, :2] - tip[:2]
    slab = rel[np.abs(rel @ np.array([-f[1], f[0]])) <= GRIP_SLAB] @ f
    return float(slab.max() - slab.min()) if len(slab) else math.inf


def choose(items: list, want, model: bool = False) -> tuple:
    """조건에 맞는 물건 번호와, 안 되는 것들의 이유."""
    why = {}
    for i, it in enumerate(items):
        x, y = it["xy"]
        others = [np.linalg.norm(o["points"][:, :2] - it["xy"], axis=1).min() for j, o in enumerate(items) if j != i]
        tallest = max(o["height"] for o in items)
        if not (WORK_X[0] <= x <= WORK_X[1] and WORK_Y[0] <= y <= WORK_Y[1]):
            why[i] = "작업 범위 밖"
        elif not model and not HEIGHT[0] <= it["height"] <= HEIGHT[1]:      # 모델 방식은 모양을 모델이 본다
            why[i] = f"높이 {it['height']:.0f}mm (허용 {HEIGHT[0]:.0f}~{HEIGHT[1]:.0f})"
        elif not model and it["size"] > MAX_SIZE:                           # 폭은 모델이 고른 자리에서 grip_span으로
            why[i] = f"가로 {it['size']:.0f}mm로 너무 큼"
        elif others and min(others) < CLEAR:
            why[i] = f"다른 물건이 {min(others):.0f}mm 옆에 있음"
        elif tallest > it["height"] + HOVER - 80:
            why[i] = "옆에 더 높은 물건이 있어 위로 지나갈 수 없음"
    ok = [i for i in range(len(items)) if i not in why]
    if want is not None:
        ok = [i for i in ok if i == want - 1]
    return (ok[0] if ok else None), why


def nearest(solutions: list, now: list) -> int:
    """(관절, 자세) 후보 중 지금 관절에서 가장 덜 도는 것의 번호."""
    return min(range(len(solutions)), key=lambda i: max(abs(a - b) for a, b in zip(solutions[i][0], now)))


class Robot:
    def __init__(self):
        import rclpy
        from dsr_msgs2 import srv as S
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # Ctrl+C를 우리가 받아 정지를 보낸다
        self.rclpy, self.S = rclpy, S
        self.node = rclpy.create_node("grasp_pick")
        self.width = None
        self.node.create_subscription(JointState, "/onrobot_joint_states", self._on_grip, 10)
        self.clients = {}

    def _on_grip(self, m):
        q = m.position[0]                                             # RG2 손가락 관절각 → 폭 [m]
        self.width = 2 * (math.cos(q + 0.76794) * 0.055 - 0.0144 + 0.108505 * math.cos(1.41371))

    def call(self, name, kind, timeout=5.0, **kw):
        if name not in self.clients:
            self.clients[name] = self.node.create_client(kind, name)
            if not self.clients[name].wait_for_service(timeout_sec=10.0):
                raise RuntimeError(f"서비스가 없어요: {name}")
        req = kind.Request()
        for k, v in kw.items():
            setattr(req, k, v)
        fut = self.clients[name].call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        if not fut.done():
            raise RuntimeError(f"응답이 없어요: {name}")
        return fut.result()

    def state(self) -> int:
        return self.call(SRV + "system/get_robot_state", self.S.GetRobotState).robot_state

    def flange(self) -> list:
        return list(self.call(SRV + "aux_control/get_current_tool_flange_posx", self.S.GetCurrentToolFlangePosx).pos)

    def tcp(self) -> list:
        r = self.call(SRV + "aux_control/get_current_posx", self.S.GetCurrentPosx, ref=0)
        return list(r.task_pos_info[0].data)[:6]

    def joints(self) -> list:
        return list(self.call(SRV + "aux_control/get_current_posj", self.S.GetCurrentPosj).pos)

    def stop(self) -> None:
        self.call(SRV + "motion/move_stop", self.S.MoveStop, stop_mode=1)

    def _wait(self, limit: float) -> None:
        end = time.time() + limit
        time.sleep(0.5)
        while self.call(SRV + "motion/check_motion", self.S.CheckMotion).status != 0:
            if self.state() not in (1, 2):
                raise RuntimeError("로봇이 스스로 멈췄어요. 주변을 확인하고 펜던트에서 풀어 주세요")
            if time.time() > end:
                raise RuntimeError("이동이 너무 오래 걸려요")
            time.sleep(0.1)

    def line(self, xyz, abc, vel: float) -> None:
        dist = float(np.linalg.norm(np.array(xyz) - self.tcp()[:3]))
        r = self.call(SRV + "motion/move_line", self.S.MoveLine, pos=[float(v) for v in [*xyz, *abc]],
                      vel=[vel, 20.0], acc=[vel, 20.0], ref=0, mode=0, sync_type=1)
        if not r.success:
            raise RuntimeError("이동 명령이 거부됐어요 (닿지 않는 자세일 수 있음)")
        self._wait(dist / vel + 20)
        off = float(np.linalg.norm(np.array(xyz) - self.tcp()[:3]))
        if off > 3.0:
            raise RuntimeError(f"목표에서 {off:.0f}mm 떨어진 곳에 멈췄어요")

    def ik(self, pos, sol: int):
        r = self.call(SRV + "motion/ikin", self.S.Ikin, pos=[float(v) for v in pos], sol_space=sol, ref=0)
        return list(r.conv_posj) if r.success else None

    def path_low(self, start, goal, steps: int = 20) -> float:
        """관절 이동 중 손끝(TCP)의 가장 낮은 높이 [mm]. 계산만 한다."""
        low = math.inf
        for t in np.linspace(0, 1, steps + 1):
            j = [float(a + (b - a) * t) for a, b in zip(start, goal)]
            r = self.call(SRV + "motion/fkin", self.S.Fkin, pos=j, ref=0)
            if not r.success:
                raise RuntimeError("경로를 계산하지 못했어요")
            low = min(low, r.conv_posx[2])
        return low

    def home(self, joints) -> None:
        r = self.call(SRV + "motion/move_joint", self.S.MoveJoint, pos=[float(v) for v in joints],
                      vel=JOINT_VEL, acc=JOINT_VEL, mode=0, sync_type=1)
        if not r.success:
            raise RuntimeError("관절 이동 명령이 거부됐어요")
        self._wait(60)
        if max(abs(a - b) for a, b in zip(joints, self.joints())) > 1.0:
            raise RuntimeError("관절 이동이 끝까지 가지 못했어요 (펜던트 알람을 확인하세요)")

    def gripper(self, command: str) -> None:
        from onrobot_rg_msgs.srv import SetCommand
        self.call("/onrobot/sendCommand", SetCommand, command=command)
        time.sleep(0.15)

    def grip_width(self, settle: float = 1.5) -> float:
        end = time.time() + settle
        self.width = None
        while time.time() < end or self.width is None:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if time.time() > end + 3:
                raise RuntimeError("그리퍼 상태를 못 받아요")
        return self.width


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--object", type=int, help="잡을 물건 번호 (--dry-run에 나오는 번호)")
    ap.add_argument("--target", choices=["cup", "bottle", "tissue_box", "charger"],
                    help="YOLO가 이 종류로 본 물건만 잡는다 (--object 대신)")
    ap.add_argument("--model", action="store_true", help="잡는 자세를 GraspGen-X가 정한다 (--target과 함께)")
    ap.add_argument("--flange", type=float, nargs=6)
    a = ap.parse_args()
    if a.model and not a.target:
        sys.exit("--model은 --target과 함께 써요")
    if a.flange and not a.dry_run:
        sys.exit("--flange는 --dry-run에서만 써요")
    if a.flange:
        bot, flange, start_tcp = None, a.flange, [0, 0, 0, *a.flange[3:]]
    else:
        bot = Robot()
        if bot.state() != 1:
            sys.exit("로봇이 대기 상태가 아니에요")
        start_j, start_tcp, flange = bot.joints(), bot.tcp(), bot.flange()
        if np.linalg.norm(np.array(start_tcp[:3]) - flange[:3]) < 150:
            sys.exit("TCP가 손끝으로 설정돼 있지 않아요 (GripperDA_v2)")
        if start_tcp[2] < 350:
            sys.exit(f"손끝이 낮아요 (z {start_tcp[2]:.0f}mm). 홈 자세에서 시작하세요")

    objs, n, d, view = look(flange)
    items = describe(objs, n, d)
    want = a.object
    if a.target:
        mask = find_target(view, a.target)
        found = match_target(items, view, mask) if mask.any() else None
        if found is None:
            sys.exit(f"{a.target}을(를) 못 찾아 움직이지 않아요 ("
                     + ("사진에는 보이지만 깊이 점이 모자람" if mask.any() else "YOLO가 못 찾음") + ")")
        print(f"YOLO: {a.target} = #{found + 1}")
        out = outside_ratio(items[found]["points"], view, mask)
        if out > MAX_OUTSIDE:
            sys.exit(f"{a.target} 덩어리의 {out:.0%}가 {a.target} 밖이에요 (손이나 다른 물건이 붙어 있음). 움직이지 않아요")
        want = found + 1
    pick, why = choose(items, want, a.model)
    for i, it in enumerate(items):
        print(f"#{i + 1}: x {it['xy'][0]:.0f}, y {it['xy'][1]:.0f}, 높이 {it['height']:.0f}mm, 가로 {it['size']:.0f}mm"
              + (f"  → 안 잡음: {why[i]}" if i in why else "  → 잡을 수 있음"))
    if pick is None:
        sys.exit("조건에 맞는 물건이 없어 움직이지 않아요")
    it = items[pick]
    x, y = map(float, it["xy"])
    top = it["table"] + it["height"]
    above = top + HOVER
    tip = np.array([x, y, max(top - GRIP_DOWN, it["table"] + MIN_OVER_TABLE)])
    approach, finger, width = np.array([0.0, 0.0, -1.0]), zyz([start_tcp[3], 180.0, start_tcp[5]])[:, 0], 0.09
    if it["across"] is not None and not a.model:
        finger = it["across"]
        print(f"#{pick + 1}은 누운 물건: 좁은 쪽({it['size']:.0f}mm)을 가로질러 잡아요")
    if a.model:
        try:
            tip, approach, finger, score, spread = select_grasp(*model_grasp(it["points"]))
        except ValueError as e:
            sys.exit(f"{e}. 움직이지 않아요")
        floor = it["table"] + MIN_OVER_TABLE
        if floor - MODEL_RAISE <= tip[2] < floor:          # 덜 깊게 잡는 쪽으로만 옮긴다
            print(f"GraspGen-X 손끝이 낮아 {floor - tip[2]:.0f}mm 올려요")
            tip = tip - approach * ((floor - tip[2]) / -approach[2])
        if tip[2] < floor - 0.5 or not (WORK_X[0] <= tip[0] <= WORK_X[1] and WORK_Y[0] <= tip[1] <= WORK_Y[1]):
            sys.exit(f"모델 후보의 손끝 ({tip[0]:.0f}, {tip[1]:.0f}, {tip[2]:.0f})이 허용 범위 밖이라 움직이지 않아요")
        print(f"GraspGen-X: 점수 {score:.2f}, 편차 {spread:.0f}mm, 기운 각 {math.degrees(math.acos(min(1.0, -approach[2]))):.0f}도, "
              f"꼭대기에서 {top - tip[2]:.0f}mm 아래")
    span = grip_span(it["points"], tip, finger)
    if span > MAX_SIZE:
        sys.exit(f"손가락 방향의 폭이 {span:.0f}mm라 움직이지 않아요")
    abc = wrist(approach, finger, start_tcp[3:])
    hover = tip - approach * ((above - tip[2]) / -approach[2])        # 잡는 방향을 따라 물러난 점
    lift = np.array([tip[0], tip[1], above])
    shot = ROOT / "logs/grasp/pick.png"
    draw(view, tip, approach, finger, width, shot)
    fmt = lambda p: f"({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f})"
    print(f"#{pick + 1}을 잡아요: 대기 {fmt(hover)} → 잡는 곳 {fmt(tip)}, 손목 ({abc[0]:.0f}, {abc[1]:.0f}, {abc[2]:.0f})")
    print(f"그림: {shot}")
    goal = None
    if bot:
        # 관찰 자세에서는 직선 이동이 거부됐다 (2026-12-24). 물건 위까지는 관절 이동으로 간다
        flips = [abc, to_abc(zyz(abc) @ np.diag([-1.0, -1.0, 1.0]))]          # 손가락은 180도 대칭
        found = [(j, c) for c in flips for sol in range(8) if (j := bot.ik([*hover, *c], sol))]
        if not found:
            sys.exit("물건 위 자세에 닿을 수 없어 움직이지 않아요")
        goal, abc = found[nearest(found, start_j)]
        low = bot.path_low(start_j, goal)
        need = max(i["table"] + i["height"] for i in items) + PATH_CLEAR
        print(f"물건 위까지 관절 이동: 가장 크게 도는 관절 {max(abs(a - b) for a, b in zip(goal, start_j)):.0f}도, "
              f"손끝 최저 z {low:.0f}mm (필요 {need:.0f}mm 이상)")
        if low < need:
            sys.exit("이동 중 손끝이 너무 낮아져 움직이지 않아요")
    if a.dry_run:
        print("--dry-run: 움직이지 않고 끝냅니다")
        return

    def ask(msg: str, always: bool = False) -> None:
        if (always or not a.auto) and input(f"{msg}  [Enter=진행, q=그만] ").strip().lower() == "q":
            sys.exit("그만둡니다")

    try:
        ask("비상정지 옆에 사람이 있고 테이블 근처가 비었나요?", always=True)
        bot.gripper("o")
        for _ in range(16):
            bot.gripper("d")
        for _ in range(FORCE_STEPS):
            bot.gripper("i")                             # 힘 20N
        ask("1) 물건 위로 이동")
        bot.home(goal)
        ask("2) 손끝이 물건을 향해 있나요? 다가갑니다")
        bot.line(tip, abc, DOWN_VEL)
        ask("3) 그리퍼를 닫습니다")
        bot.gripper("c")
        w = bot.grip_width()
        print(f"   닫힌 폭 {w * 1000:.0f}mm → {'잡음' if w > HELD_MIN else '빈손'}")
        if w <= HELD_MIN:
            bot.gripper("o")
            bot.grip_width()
            bot.line(hover, abc, DOWN_VEL)
            raise SystemExit("못 잡아서 위로 올라왔어요")
        ask("4) 들어 올립니다")
        bot.line(lift, abc, DOWN_VEL)
        w = bot.grip_width(0.5)
        print(f"   들어 올린 뒤 폭 {w * 1000:.0f}mm → {'들고 있음' if w > HELD_MIN else '놓침'}")
        ask("5) 제자리에 내려놓습니다")
        bot.line(tip, abc, DOWN_VEL)
        bot.gripper("o")
        bot.grip_width()
        bot.line(hover, abc, DOWN_VEL)
        ask("6) 시작 자세로 돌아갑니다")
        bot.home(start_j)
        print("끝")
    except KeyboardInterrupt:
        bot.stop()
        print("\n정지 명령을 보냈어요")
    except RuntimeError as e:
        bot.stop()
        sys.exit(f"멈춤: {e}")


if __name__ == "__main__":
    main()
