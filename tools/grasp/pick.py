"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--dry-run 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

  venvs/grasp/bin/python tools/grasp/pick.py --dry-run        움직이지 않는다: 무엇을 어디서 잡을지만 보여 준다
  venvs/grasp/bin/python tools/grasp/pick.py --tumbler --object 1   처음 보는 텀블러·병: 모양으로 눕힘(위에서)/세움(옆에서 수평). 실물 미검증
  venvs/grasp/bin/python tools/grasp/pick.py --target cup     YOLO(objects-yolo v1, approve 전)가 컵으로 본 것을 잡는다
      --give                        잡은 뒤 건네는 위치(act.yaml give.xyz, 공중)로 가져가 선다. 받는 사람이 받친 뒤 Enter를 누르면 연다
      --go                          묻지 않고 바로 끝까지 간다. 건네며 그리퍼를 열기 전에만 5초 기다린다 (사용자 2026-12-26)
  venvs/grasp/bin/python tools/grasp/pick.py --object 1       --dry-run에 나온 번호의 물건을 잡는다
      --auto                        처음 자세로 돌아갈 때와 시작할 때만 묻고 끝까지 간다 (단계별 실행이 된 뒤에)
      --dry-run --flange x y z a b c   드라이버 없이 계산만 (플랜지 posx를 직접 넣는다)

준비: 저장소 폴더(direnv)에서 팔 드라이버를 켠 뒤 실행한다. 그리퍼는 Compute Box에 직접 접속한다(그리퍼 드라이버 불필요).
     손목 카메라는 이 PC의 USB에 꽂거나, 다른 PC에서 /wrist_camera 토픽으로 보낸다.

순서: (처음 자세가 아니면 돌아감) → 물건 위 → 내려가 잡기 → 들기 → 처음 자세 → 제자리에 내려놓기 → 처음 자세
대상: 테이블 위 물건 하나를 위에서 잡는다 (폭 9.5cm 이하). 누운 물건은 좁은 쪽을 가로질러 잡는다.
멈추기: 비상정지(가장 확실) 또는 Ctrl+C. 사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다.
"""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "ros2_ws/src/bedside_perception"), str(ROOT / "ros2_ws/src/bedside_core"), str(ROOT / "ros2_ws/src/bedside_robot")]
from bedside_perception import objects  # noqa: E402
from bedside_perception.locate import cloud, on_table  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_robot import cup  # noqa: E402
from bedside_robot.cup import zyz  # noqa: E402

HAND_EYE = ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy"   # 플랜지 → 컬러 카메라 (mm)
SRV = "/dsr01/dsr_controller2/"
HOME_J = cup.HOME_J                  # 처음 자세 [도]
START_Z = 350.0            # 시작과 홈 이동의 손끝 최저 높이
PERCEPTION = ROOT / "ros2_ws/src/bedside_perception/config/perception.yaml"
ACT = ROOT / "ros2_ws/src/bedside_robot/config/act.yaml"              # give.xyz, limits
GRIPPER_CONFIG = ROOT / "ros2_ws/src/bedside_robot/config/real.yaml"    # gripper: 주소, 여는 폭, 힘

# 길이 mm, 속도 mm/s. 처음 시험이라 느리게 둔다
DOWN_VEL, JOINT_VEL = 30.0, 10.0
WORK_X, WORK_Y = (300.0, 700.0), (-300.0, 300.0)   # 잡을 수 있는 범위
MAX_SIZE = 95.0          # 물건 가로. RG2 최대 110
HEIGHT = (50.0, 300.0)   # 테이블에서 물건 높이
GRIP_DOWN = 35.0         # 꼭대기에서 이만큼 내려가 잡는다
CUP_LYING_DOWN = 25.0    # 누운 컵은 10mm 높게 잡는다 (사용자 2026-12-26). 12-24에 손끝 z 25로 잡은 뒤 그리퍼 안전 오류가 났다
MIN_OVER_TABLE = 30.0    # 손끝은 테이블에서 이보다 낮게 가지 않는다
HOVER = 150.0            # 물건 위 대기 높이
CLEAR = 90.0             # 다른 물건과 최소 거리
CUP_STANDING_MM = 75.0   # 저장 사진의 세운 컵은 80mm 이상, 눕힌 컵 2장은 64~68mm (2026-12-25). 사진이 적어 임시값
CUP_MOUTH = cup.MOUTH         # 컵 입구 지름 (바깥). 정해진 컵이라 재지 않는다
CUP_HEIGHT = cup.HEIGHT       # 정해진 컵의 높이
CUP_AXIS_RATIO = 1.15    # 누운 컵: 위에서 본 긴 쪽 퍼짐이 짧은 쪽의 이 배수가 안 되면 방향을 모른다 (임시값)
GIVE_ABOVE = 365.0       # --give: 건네는 위치 위 이 높이(높은 구간)까지 관절로 가고, 곧게 내려가고 올라온다. 380은 팔이 거의 펴져 3번 관절이 범위를 벗어난다
RECHECK_MAX = 30.0       # 위에서 다시 잰 자리가 처음 자리와 이보다 멀면 내려가지 않는다 (임시값)
HELD_MIN = 0.015         # 닫은 폭이 이보다 크면 잡은 것 [m]
LYING_RATIO = 1.5        # 위에서 본 긴 쪽이 좁은 쪽의 이 배수를 넘고 높이보다 길면 누운 물건으로 본다
GRIP_SLAB = 20.0         # 손가락 폭을 재는 띠의 절반 [mm]
PATH_CLEAR = 80.0        # 관절 이동 중 손끝이 가장 높은 물건보다 이만큼 위여야 한다
MAX_OUTSIDE = 0.15       # --target: 덩어리의 점이 YOLO 마스크 밖에 이보다 많으면 손이나 다른 것이 붙은 것으로 본다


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


def load_shot(folder: str) -> tuple:
    """저장한 사진 한 장 (vision capture 폴더: color.png, depth.png, meta.json) → (카메라 값, 그때의 플랜지 posx)."""
    import cv2
    d = Path(folder)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    bgr = cv2.imread(str(d / "color.png"))
    depth = cv2.imread(str(d / "depth.png"), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        sys.exit(f"color.png나 depth.png를 못 읽어요: {folder}")
    k = np.array(meta["camera"]["K"], float)
    mm = depth.astype(float) * float(meta["camera"]["depth_scale_m"]) * 1000.0
    return (bgr, mm, (k[0, 0], k[1, 1], k[0, 2], k[1, 2])), meta["pose"]["flange_posx"]


def look(flange, shot=None) -> tuple:
    """카메라 한 장 → 베이스 좌표의 점, 테이블 평면, 물건 덩어리."""
    import open3d as o3d
    if shot is None:
        import pyrealsense2 as rs
        usb = len(rs.context().query_devices()) > 0
        print("카메라:", "이 PC의 USB" if usb else "/wrist_camera 토픽")
        shot = capture_usb() if usb else capture_topic()
    bgr, depth, (fx, fy, cx, cy) = shot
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
    return objs, n, d, {"T": T, "K": K, "bgr": bgr, "depth": depth}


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


def approach_of(target, height: float) -> str:
    """잡는 방향: 서 있는 물통은 옆에서("side"), 나머지는 위에서("top"). height [mm]는 테이블에서 잰 높이.
    기준은 perception.yaml objects.sizes.bottle.standing_above_m. 저장 사진의 물통 16장(눕힘 10, 세움 6)을 모두 맞혔다 (2026-12-25)."""
    cfg = yaml.safe_load(PERCEPTION.read_text(encoding="utf-8"))["objects"]["sizes"]["bottle"]
    return "side" if target == "bottle" and height >= cfg["standing_above_m"] * 1000 else "top"


def lying_bottle(item: dict, view: dict, mask: np.ndarray) -> dict:
    """누운 물통의 가운데, 폭, 가로지르는 방향을 objects.measure(튄 점을 빼고 잰다)의 값으로 바꾼다. item [mm], objects는 [m].
    네모를 그냥 씌우면 튄 점 때문에 폭이 52~119mm로 재졌다 (objects는 58~72mm, 실제 약 60: 2026-12-25 저장 사진 10장)."""
    cfg = yaml.safe_load(PERCEPTION.read_text(encoding="utf-8"))["objects"]
    T = view["T"].copy()
    T[:3, 3] /= 1000.0
    depth = view["depth"] / 1000.0
    try:
        plane = objects.table_plane(on_table(cloud(depth, view["K"], T, step=4), cfg), cfg)
        f = objects.measure("bottle", 1.0, mask, depth, view["K"], T, plane, cfg)
    except objects.NotGraspable as e:
        sys.exit(f"누운 물통을 못 쟀어요: {e}")
    if f.posture != "lying":
        sys.exit("누웠는지 섰는지 두 계산이 달라 움직이지 않아요")
    return {**item, "xy": np.array([f.x, f.y]) * 1000.0, "size": f.width * 1000.0, "measured": True,
            "across": np.array([-math.sin(f.yaw), math.cos(f.yaw), 0.0])}




def solid(item: dict, view: dict, shrink: int) -> tuple:
    """덩어리를 화면에 비춘 윤곽과, 그 안쪽의 깊이만 다시 옮긴 점 [mm]. 윤곽 끝의 깊이는 뒤와 섞여 폭이 2cm까지 넓게 재진다."""
    import cv2
    inv = np.linalg.inv(view["T"])
    c = item["points"] @ inv[:3, :3].T + inv[:3, 3]
    u = np.rint(c @ view["K"].T / c[:, 2:]).astype(int)
    h, w = view["depth"].shape
    ok = (u[:, 0] >= 0) & (u[:, 0] < w) & (u[:, 1] >= 0) & (u[:, 1] < h)
    mask = np.zeros((h, w), np.uint8)
    mask[u[ok, 1], u[ok, 0]] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    inner = cv2.erode(mask, np.ones((shrink, shrink), np.uint8)) > 0
    T = view["T"].copy()
    T[:3, 3] /= 1000.0
    p = cloud(np.where(inner, view["depth"] / 1000.0, 0), view["K"], T) * 1000.0
    return mask > 0, p[p[:, 2] > item["table"] + 10.0]


def cut_off(item: dict, mask: np.ndarray) -> None:
    """look()의 범위나 화면 끝에 걸린 덩어리는 일부만 보여 가운데가 틀린다. 끝낸다."""
    edge = yaml.safe_load(PERCEPTION.read_text(encoding="utf-8"))["objects"]["edge_px"]
    x, y = item["points"][:, 0], item["points"][:, 1]
    v, u = np.nonzero(mask)
    if x.max() > 745 or x.min() < 255 or np.abs(y).max() > 345:
        sys.exit("물건이 보는 범위 끝에 걸려 일부만 보여요. 로봇 쪽 안으로 옮겨 주세요")
    if len(u) and (min(u.min(), v.min()) < edge or u.max() >= mask.shape[1] - edge or v.max() >= mask.shape[0] - edge):
        sys.exit("물건이 화면 끝에 걸려 일부만 보여요. 움직이지 않아요")


def tumbler_posture(item: dict, points: np.ndarray, t: dict) -> tuple:
    """("lying" | "standing", 위에서 본 (가운데, 긴 쪽, 좁은 쪽, yaw) [mm]). 모양만 본다. 애매하면 끝낸다."""
    height = item["height"]
    upper = points[points[:, 2] - item["table"] > 0.5 * height]
    if len(upper) < 100:
        sys.exit("깊이 점이 모자라 모양을 못 쟀어요 (투명하거나 번들거릴 수 있음). 움직이지 않아요")
    c, a, b, yaw = objects.footprint(upper[:, :2] / 1000.0)
    seen = (np.asarray(c) * 1000.0, a * 1000.0, b * 1000.0, yaw)
    if seen[1] >= t["lying_ratio"] * height:
        if seen[2] < t["lying_round"] * height:          # 눕힌 원통은 폭이 높이만 하다
            sys.exit(f"폭 {seen[2]:.0f}mm가 높이 {height:.0f}mm에 비해 좁아요 (다 안 보임). 움직이지 않아요")
        return "lying", seen
    if height >= t["standing_ratio"] * seen[1]:
        return "standing", seen
    sys.exit(f"누웠는지 섰는지 모르겠어요 (높이 {height:.0f}mm, 긴 쪽 {seen[1]:.0f}mm). 움직이지 않아요")


def tumbler_size(item: dict, mask: np.ndarray, points: np.ndarray, view: dict, t: dict, lowest: float, table: float) -> tuple:
    """서 있는 것의 (가운데 [mm], cup.plan에 줄 size). lowest: 잡는 z의 하한, table: 설정의 책상 z. 못 믿겠으면 끝낸다."""
    h = points[:, 2] - item["table"]
    # 높이는 윗면 점의 가운데 값. 상위 2%는 5~9mm 높게 나와 뚜껑으로 잰 가운데가 앞뒤로 14mm까지 밀렸다
    lid = h[h > item["height"] - 15]
    height = float(np.median(lid)) if len(lid) >= 100 else item["height"]
    highest = max(height, item["height"])                 # 충돌 검사는 높은 쪽으로 (열린 컵은 중앙값이 20mm 낮게 나왔다)
    if not t["height"][0] <= height <= t["height"][1]:
        sys.exit(f"높이 {height:.0f}mm는 옆에서 잡는 범위({t['height'][0]:.0f}~{t['height'][1]:.0f}mm) 밖이라 움직이지 않아요")
    cfg = yaml.safe_load(PERCEPTION.read_text(encoding="utf-8"))["objects"]
    T = view["T"].copy()
    T[:3, 3] /= 1000.0
    try:                                   # 가운데는 뚜껑에서: 윤곽의 먼 쪽 호를 잰 높이에 내려 원을 맞춘다
        c, r, err, seen = objects.far_circle(mask, view["K"], T, np.array([0.0, 0.0, item["table"] / 1000.0]), height / 1000.0)
    except objects.NotGraspable as e:
        sys.exit(f"{e}. 움직이지 않아요")
    if err > cfg["max_rim_error_m"] or seen < cfg["min_rim_deg"]:
        sys.exit("윗면이 둥글게 보이지 않아 가운데를 몰라요. 움직이지 않아요")
    c, top_dia = np.asarray(c) * 1000.0, 2000.0 * r
    z = max(lowest, table + height / 2)
    away = c - view["T"][:2, 3]
    side = np.array([-away[1], away[0]]) / np.linalg.norm(away)              # 카메라에서 본 좌우: 이쪽 폭은 다 보인다
    rel = points[:, :2] - c
    s, along = rel @ side, rel @ (away / np.linalg.norm(away))

    def band(mask_):
        lo, hi = np.percentile(s[mask_], [2, 98])
        return hi - lo, (hi + lo) / 2

    bands = [band(m)[0] for m in (((h >= k) & (h < k + 10)) for k in np.arange(10.0, height, 10.0)) if m.sum() >= 20]
    at = np.abs(h - (z - table)) <= 10
    if at.sum() < 20:
        sys.exit("몸통이 잘 안 보여 폭을 못 쟀어요. 움직이지 않아요")
    grip, off = band(at)
    widest = max(top_dia, max(bands, default=0.0) + t["width_margin"])          # 깎임 보정은 몸통 폭에만 (뚜껑 원은 비교값과 4mm 안)
    front = np.percentile(along[at & (np.abs(s - off) < 0.2 * grip)], 2) + grip / 2      # 몸통 앞면에서 잰 앞뒤 가운데
    if abs(front) > t["off_depth"]:
        sys.exit(f"뚜껑과 몸통 앞면으로 잰 가운데가 앞뒤로 {abs(front):.0f}mm 어긋나요. 움직이지 않아요")
    if abs(off) > t["off_center"]:
        sys.exit(f"뚜껑과 몸통의 가운데가 {abs(off):.0f}mm 어긋나요 (손잡이가 있거나 잘못 잼). 움직이지 않아요")
    if widest > t["max_width"]:
        sys.exit(f"폭이 {widest:.0f}mm라 움직이지 않아요 (한계 {t['max_width']:.0f}mm)")
    print(f"세운 물건: 높이 {height:.0f}mm, 뚜껑 지름 {top_dia:.0f}mm, 잡는 곳 폭 {grip:.0f}mm, 가장 넓은 폭(여유 포함) {widest:.0f}mm, 잡는 높이 z {z:.0f}")
    size = {"z": z, "radius": widest / 2 + t["center_margin"], "height": highest + t["height_margin"], "force_n": t["force_n"],
            "above": max(80.0, table + highest - z + t["clear_above"]), "hold": [min(grip, top_dia) - 15.0, widest + 5.0]}
    return c, size


def lying_item(item: dict, mid, long: float, short: float, yaw: float, t: dict) -> dict:
    """눕힌 것: 크기가 범위 안이면 잡을 자리(가운데, 가로지르는 방향)를 넣은 item. 아니면 끝낸다."""
    width = short + t["width_margin"]                                  # 윤곽을 깎아 좁게 재진다
    for what, value, key in (("폭", width, "lying_width"), ("높이", item["height"], "lying_height"), ("길이", long, "lying_length")):
        lo, hi = t[key]
        if not lo <= value <= hi:
            sys.exit(f"눕힌 물건은 {what} {lo:.0f}~{hi:.0f}mm만 잡아요. 잰 값 {value:.0f}mm라 움직이지 않아요")
    return {**item, "xy": mid, "size": short, "measured": True, "across": np.array([-math.sin(yaw), math.cos(yaw), 0.0])}


def look_again_tumbler(bot, plan: dict) -> dict:
    """눕힌 것 위에서 다시 찍어, 계획 자리에 가장 가까운 덩어리를 다시 잰다."""
    _, n, d, view = objs_view = look(bot.flange())
    items = describe(objs_view[0], n, d)
    if not items:
        sys.exit("위에서 물건이 안 보여 내려가지 않아요")
    item = min(items, key=lambda it: np.linalg.norm(it["xy"] - plan["tip"][:2]))
    t = load_config(config_path(ROOT, "cup_side.yaml"))["tumbler"]
    mask, points = solid(item, view, t["shrink_px"])
    cut_off(item, mask)
    way, seen = tumbler_posture(item, points, t)
    if way != "lying":
        sys.exit("위에서 보니 눕힌 것이 아니에요. 내려가지 않아요")
    return refine(plan, lying_item(item, *seen, t), bot.tcp()[3:])


def find_vessels(view: dict) -> list:
    """컵·병으로 본 것들 [(이름, 점수, 마스크)]. venvs/detect에서 따로 돌린다. 사진은 끝나면 지운다."""
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        image, out = Path(tmp) / "view.png", Path(tmp) / "found.npz"
        cv2.imwrite(str(image), view["bgr"])
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run([str(ROOT / "venvs/detect/bin/python"), str(Path(__file__).with_name("coco_mask.py")), str(image), str(out)],
                       check=True, env=env)
        with np.load(out) as f:
            return list(zip(f["names"].tolist(), f["scores"].tolist(), f["masks"]))


def pick_vessel(items: list, view: dict, found: list) -> int:
    """컵·병이 하나뿐이면 그 덩어리 번호(1부터). 없거나 여러 개거나 손이 붙었으면 끝낸다."""
    hits = {}
    for name, score, mask in found:
        j = match_target(items, view, mask)
        if j is not None:
            old = hits.get(j)
            hits[j] = (name, score, mask) if old is None else (old[0], old[1], old[2] | mask)
    if len(hits) != 1:
        sys.exit(f"컵·병으로 보이는 것이 {len(hits)}개라 고르지 못해요. --object 번호로 골라 주세요")
    (j, (name, score, mask)), = hits.items()
    if outside_ratio(items[j]["points"], view, mask) > MAX_OUTSIDE:
        sys.exit(f"#{j + 1}에 손이나 다른 물건이 붙어 있는 것 같아요. 움직이지 않아요")
    print(f"자동 선택: #{j + 1} ({name} {score:.2f})")
    return j + 1


def tumbler(a, items: list, view: dict) -> tuple:
    """--tumbler: 눕힘/세움과 크기는 깊이 모양만으로. 어느 것인지는 --object, 없으면 컵·병 모델이 고른다.
    서 있으면 (번호, (가운데, size)), 누워 있으면 (번호, None)이고 items[번호]를 잰 값으로 바꾼다."""
    for i, it in enumerate(items):
        print(f"#{i + 1}: x {it['xy'][0]:.0f}, y {it['xy'][1]:.0f}, 높이 {it['height']:.0f}mm")
    if a.object is None:
        a.object = pick_vessel(items, view, find_vessels(view))
    if a.object is None or not 1 <= a.object <= len(items):
        sys.exit("--object 번호로 잡을 물건을 골라 주세요")
    i = a.object - 1
    c = load_config(config_path(ROOT, "cup_side.yaml"))
    t = c["tumbler"]
    mask, points = solid(items[i], view, t["shrink_px"])
    cut_off(items[i], mask)
    way, (mid, long, short, yaw) = tumbler_posture(items[i], points, t)
    print(f"판정: {'누워짐' if way == 'lying' else '세워짐'} (높이 {items[i]['height']:.0f}mm, 위에서 본 {long:.0f} x {short:.0f}mm)")
    if way == "lying":
        items[i] = lying_item(items[i], mid, long, short, yaw, t)
        return i, None
    if any(np.linalg.norm(o["points"][:, :2] - items[i]["xy"], axis=1).min() < CLEAR for j, o in enumerate(items) if j != i):
        sys.exit("옆에 다른 물건이 있어 움직이지 않아요")
    return i, tumbler_size(items[i], mask, points, view, t, c["pose"][2], c["table"])


def cup_force() -> float:
    """컵을 쥐는 힘 [N] (cup_side.yaml force_n)."""
    return load_config(config_path(ROOT, "cup_side.yaml"))["force_n"]


def cup_posture(height: float, view: dict, mask: np.ndarray):
    """컵이 섰는지("standing") 누웠는지("lying"). 모르겠으면 None. height [mm].
    선 컵은 윗면이 둥글게 재진다 (objects.measure가 통과). 누운 컵은 통과하지 못하고 낮다."""
    cfg = yaml.safe_load(PERCEPTION.read_text(encoding="utf-8"))["objects"]
    T = view["T"].copy()
    T[:3, 3] /= 1000.0
    depth = view["depth"] / 1000.0
    try:
        plane = objects.table_plane(on_table(cloud(depth, view["K"], T, step=4), cfg), cfg)
        objects.measure("cup", 1.0, mask, depth, view["K"], T, plane, cfg)
        return "standing"
    except objects.NotGraspable:
        return "lying" if height < CUP_STANDING_MM else None


def lying_axis(xy: np.ndarray):
    """누운 컵의 위에서 본 점들 [mm] → (가운데, 가로지르는 방향). 긴 방향이 뚜렷하지 않으면 None."""
    mid = np.median(xy, 0)
    w, v = np.linalg.eigh(np.cov((xy - mid).T))
    if math.sqrt(w[1] / max(w[0], 1e-9)) < CUP_AXIS_RATIO:
        return None
    axes = v[:, ::-1].T                                              # 긴 축, 짧은 축
    along = (xy - mid) @ axes.T
    center = mid + axes.T @ ((np.percentile(along, 2, 0) + np.percentile(along, 98, 0)) / 2)
    return center, np.array([*axes[1], 0.0])


def lying_cup(item: dict, view: dict, mask: np.ndarray) -> dict:
    """누운 컵의 가운데와 누운 방향. 폭은 정해진 컵의 값을 쓴다."""
    import cv2
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    T = view["T"].copy()
    T[:3, 3] /= 1000.0
    p = cloud(np.where(m > 0, view["depth"], 0) / 1000.0, view["K"], T) * 1000.0
    p = p[p[:, 2] > item["table"] + 8.0]                             # 테이블 점은 뺀다
    p = p[np.linalg.norm(p - np.median(p, 0), axis=1) < 90.0]        # 컵 반대각선보다 먼 튄 점
    found = lying_axis(p[:, :2]) if len(p) >= 200 else None
    if found is None:
        sys.exit("누운 컵의 방향을 모르겠어요. 움직이지 않아요")
    return {**item, "xy": found[0], "across": found[1], "size": CUP_MOUTH, "measured": True, "down": CUP_LYING_DOWN}


def standing_cup(items: list, pick: int, view: dict, mask: np.ndarray) -> np.ndarray:
    """서 있는 컵의 가운데 [mm] (둥근 윗면에서 잰다). 옆에서 잡을 수 없으면 이유를 말하고 끝낸다."""
    it = items[pick]
    if any(np.linalg.norm(o["points"][:, :2] - it["xy"], axis=1).min() < CLEAR for j, o in enumerate(items) if j != pick):
        sys.exit("컵 옆에 다른 물건이 있어 움직이지 않아요")
    cfg = yaml.safe_load(PERCEPTION.read_text(encoding="utf-8"))["objects"]
    cfg = {**cfg, "sizes": {**cfg["sizes"], "cup": {**cfg["sizes"]["cup"], "height": [0.068, 0.125]}}}
    T = view["T"].copy()
    T[:3, 3] /= 1000.0
    depth = view["depth"] / 1000.0
    try:
        plane = objects.table_plane(on_table(cloud(depth, view["K"], T, step=4), cfg), cfg)
        f = objects.measure("cup", 1.0, mask, depth, view["K"], T, plane, cfg)
    except objects.NotGraspable as e:
        sys.exit(f"컵 자리를 못 쟀어요: {e}")
    return np.array([f.x, f.y]) * 1000.0


def rim_center(view: dict, mask: np.ndarray, table: float) -> np.ndarray:
    try:
        c = cup.rim_center(view, mask, table)
    except cup.CupError as e:
        sys.exit(str(e))
    print(f"컵 테두리: 가운데 ({c[0]:.0f}, {c[1]:.0f})")
    return c


def side_cup(a, bot, xy: np.ndarray, ask, size: dict | None = None) -> None:
    """잰 자리에 정해진 수평 자세로 잡는다 (cup_side). 길 검사를 통과해야 움직인다."""
    import cup_side
    legs, c, m = cup_side.plan(xy, give=a.give, size=size)
    why = cup_side.why_not(legs, c, m)
    if why:
        sys.exit(f"움직이지 않아요. {why}\n옆에서 잡으려면 컵이 x 600mm 이상, y -77~100 안에 있어야 해요 (지금 x {xy[0]:.0f}, y {xy[1]:.0f})")
    print(f"길 검사 통과: 잡는 곳 ({c['pose'][0]:.0f}, {c['pose'][1]:.0f}, {c['pose'][2]:.0f}) 수평")
    if a.give:
        print(f"건네는 곳 {c['give']['xyz']}, 손 {c['give']['turn']:.0f}도 돌림")
    if a.dry_run:
        print("--dry-run: 움직이지 않고 끝냅니다")
        return
    try:
        cup_side.run(bot, legs, c, m, ask)
    except (KeyboardInterrupt, RuntimeError) as e:
        stop_and_exit(bot, e)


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


def find_target(view: dict, target: str, close: bool = False) -> np.ndarray:
    """사진에서 target의 마스크. YOLO는 venvs/detect에서 따로 돌린다. 사진은 끝나면 지운다."""
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        image, out = Path(tmp) / "view.png", Path(tmp) / "mask.npy"
        cv2.imwrite(str(image), view["bgr"])
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run([str(ROOT / "venvs/detect/bin/python"), str(Path(__file__).with_name("yolo_mask.py")),
                        str(image), target, str(out), *(["--close"] if close else [])], check=True, env=env)
        return np.load(out)


def draw(view: dict, tip, approach, finger, width: float, path: Path, mask=None) -> None:
    """인식한 영역(초록)과 고른 자세(빨강)를 사진에 그린다."""
    import cv2
    inv = np.linalg.inv(view["T"])

    def px(p):
        c = inv[:3, :3] @ p + inv[:3, 3]
        u = view["K"] @ (c / c[2])
        return int(u[0]), int(u[1])
    img, half, back = view["bgr"].copy(), finger * width * 500, -approach * 60
    if mask is not None:
        img[mask] = (img[mask] * 0.6 + np.array([0, 255, 0]) * 0.4).astype(np.uint8)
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


def choose(items: list, want) -> tuple:
    """조건에 맞는 물건 번호와, 안 되는 것들의 이유."""
    why = {}
    for i, it in enumerate(items):
        x, y = it["xy"]
        others = [np.linalg.norm(o["points"][:, :2] - it["xy"], axis=1).min() for j, o in enumerate(items) if j != i]
        tallest = max(o["height"] for o in items)
        if not (WORK_X[0] <= x <= WORK_X[1] and WORK_Y[0] <= y <= WORK_Y[1]):
            why[i] = "작업 범위 밖"
        elif not HEIGHT[0] <= it["height"] <= HEIGHT[1]:
            why[i] = f"높이 {it['height']:.0f}mm (허용 {HEIGHT[0]:.0f}~{HEIGHT[1]:.0f})"
        elif it["size"] > MAX_SIZE:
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


def only_one(path=Path(tempfile.gettempdir()) / "grasp_pick.lock"):
    """드라이버를 조회하는 pick.py는 하나만. 둘이 함께 조회하면 둘 다 응답이 끊긴다 (2026-12-26 실측: 40초 중 35초).
    돌려주는 파일을 닫으면 잠금이 풀린다."""
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        sys.exit("다른 pick.py가 로봇을 쓰고 있어요. 끝난 뒤에 실행하세요 (--dry-run도 안 돼요)")
    return f


class Robot:
    def __init__(self):
        self.lock = only_one()
        import rclpy
        from dsr_msgs2 import srv as S
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # Ctrl+C를 우리가 받아 정지를 보낸다
        self.rclpy, self.S = rclpy, S
        self.node = rclpy.create_node("grasp_pick")
        self.clients = {}
        self.hand = None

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

    def connect_gripper(self) -> None:
        """Compute Box에 직접 접속한다 (ROS 그리퍼 드라이버가 필요 없다). 접속만으로는 움직이지 않는다."""
        import yaml
        sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_robot"))
        from bedside_robot.rg2 import Rg2
        self.hand = Rg2(yaml.safe_load(GRIPPER_CONFIG.read_text(encoding="utf-8"))["gripper"])


def go_home(bot, ask) -> None:
    """처음 자세가 아니면 돌아간다. 낮은 곳에서 물건을 잡은 채면 제자리에서 먼저 연다 (높이 들고 가서 열면 떨어진다)."""
    joints, tcp = bot.joints(), bot.tcp()
    bot.connect_gripper()
    width = bot.hand.width()
    held = HELD_MIN < width < 0.095
    if max(abs(a - b) for a, b in zip(joints, HOME_J)) <= 1.0:
        if held:
            ask(f"0) 그리퍼가 {width * 1000:.0f}mm 물건을 잡고 있어요. 열면 떨어지니 손으로 받치세요. 열까요?", always=True)
            bot.hand.open()
        return
    if tcp[2] < START_Z and held:
        ask(f"0) 그리퍼가 {width * 1000:.0f}mm 물건을 잡고 있어요 (손끝 z {tcp[2]:.0f}mm). 여기서 열어 내려놓을까요?", always=True)
        bot.hand.open()
    ask("0) 비상정지 옆에 사람이 있나요? 처음 자세로 돌아갑니다", always=True)
    if tcp[2] < START_Z:                                             # 먼저 수직으로만 올린다
        bot.line([tcp[0], tcp[1], START_Z], tcp[3:], DOWN_VEL)
    low = bot.path_low(bot.joints(), HOME_J)
    if low < START_Z - 20:
        sys.exit(f"처음 자세로 가는 길에 손끝이 낮아져요 (z {low:.0f}mm). 펜던트로 옮겨 주세요")
    bot.home(HOME_J)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--go", action="store_true", help="묻지 않고 끝까지 간다")
    ap.add_argument("--object", type=int, help="잡을 물건 번호 (--dry-run에 나오는 번호)")
    ap.add_argument("--target", choices=["cup", "bottle", "tissue_box", "charger"],
                    help="YOLO가 이 종류로 본 물건만 잡는다 (--object 대신)")
    ap.add_argument("--tumbler", action="store_true",
                    help="처음 보는 텀블러·병: 깊이로 눕힘/세움을 보고 잰 값으로 잡는다 (--object로 고른다, 실물 미검증)")
    ap.add_argument("--flange", type=float, nargs=6)
    ap.add_argument("--give", action="store_true", help="건네는 위치로 가져간다 (act.yaml give.xyz)")
    ap.add_argument("--shot", help="저장한 사진 폴더로 계산만 (--dry-run에서만. 로봇도 카메라도 없이)")
    a = ap.parse_args()
    if a.flange and not a.dry_run:
        sys.exit("--flange는 --dry-run에서만 써요")
    if a.tumbler and (a.target or a.go or a.auto):
        sys.exit("--tumbler는 --target, --go, --auto와 같이 못 써요 (실물 미검증이라 단계마다 확인)")
    if a.shot and not a.dry_run:
        sys.exit("--shot은 --dry-run에서만 써요")
    return a


def stop_and_exit(bot, e: BaseException) -> None:
    """Ctrl+C나 실패: 로봇을 세우고 끝낸다."""
    bot.stop()
    sys.exit("정지 명령을 보냈어요" if isinstance(e, KeyboardInterrupt) else f"멈춤: {e}")


def start_pose(a, ask) -> tuple:
    """로봇(없으면 None), 지금 관절, TCP, 플랜지. 처음 자세가 아니면 먼저 돌아간다."""
    if a.flange:
        return None, None, [0, 0, 0, *a.flange[3:]], a.flange
    bot = Robot()
    if bot.state() != 1:
        sys.exit("로봇이 대기 상태가 아니에요")
    if not a.dry_run:
        if a.go:
            bot.connect_gripper()
            if HELD_MIN < bot.hand.width() < 0.095:
                sys.exit("그리퍼가 물건을 잡고 있어요. --go 없이 실행해 확인하며 정리하세요")
        try:
            go_home(bot, ask)
        except (KeyboardInterrupt, RuntimeError) as e:
            stop_and_exit(bot, e)
    joints, tcp, flange = bot.joints(), bot.tcp(), bot.flange()
    if np.linalg.norm(np.array(tcp[:3]) - flange[:3]) < 150:
        sys.exit("TCP가 손끝으로 설정돼 있지 않아요 (GripperDA_v2)")
    if tcp[2] < START_Z:
        sys.exit(f"손끝이 낮아요 (z {tcp[2]:.0f}mm). 홈 자세에서 시작하세요")
    return bot, joints, tcp, flange


def find_object(a, items: list, view: dict) -> tuple:
    """잡을 물건 번호와 YOLO 마스크. 못 고르면 이유를 말하고 끝낸다."""
    want, mask = a.object, None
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
        if a.target == "bottle" and approach_of("bottle", items[found]["height"]) == "top":
            items[found] = lying_bottle(items[found], view, mask)
    pick, why = choose(items, want)
    if a.target == "cup" and pick is None:
        return want - 1, mask                      # 섰는지부터 본다. 위에서 잡을지는 main이 다시 거른다
    for i, it in enumerate(items):
        print(f"#{i + 1}: x {it['xy'][0]:.0f}, y {it['xy'][1]:.0f}, 높이 {it['height']:.0f}mm, 가로 {it['size']:.0f}mm"
              + (f"  → 안 잡음: {why[i]}" if i in why else "  → 잡을 수 있음"))
    if pick is None:
        sys.exit("조건에 맞는 물건이 없어 움직이지 않아요")
    return pick, mask


def plan_grasp(it: dict, tcp: list) -> dict:
    """위에서 수직으로 잡는 자세: 손끝(tip), 손목(abc), 물건 위(hover: 다가가기 전 대기이자 들어 올리는 곳)."""
    x, y = map(float, it["xy"])
    top = it["table"] + it["height"]
    tip = np.array([x, y, max(top - it.get("down", GRIP_DOWN), it["table"] + MIN_OVER_TABLE)])
    finger = zyz([tcp[3], 180.0, tcp[5]])[:, 0]
    if it["across"] is not None:
        finger = it["across"]
        print(f"누운 물건: 좁은 쪽({it['size']:.0f}mm)을 가로질러 잡아요")
    if not it.get("measured"):          # 누운 물통은 objects.measure가 폭과 길이를 이미 걸렀다. 여기서 점 끝끼리 다시 재면 튄 점에 걸린다
        span = grip_span(it["points"], tip, finger)
        if span > MAX_SIZE:
            sys.exit(f"손가락 방향의 폭이 {span:.0f}mm라 움직이지 않아요")
    down = np.array([0.0, 0.0, -1.0])
    return {"tip": tip, "finger": finger, "abc": wrist(down, finger, tcp[3:]), "hover": np.array([x, y, top + HOVER]),
            "table": it["table"], "height": it["height"]}


def refine(plan: dict, item: dict, abc) -> dict:
    """물건 위에서 다시 잰 값으로 잡는 자리를 고친다. 너무 다르면 끝낸다 (팔은 물건 위에 선 채다)."""
    new = plan_grasp(item, [0, 0, 0, *abc])
    moved = float(np.linalg.norm(new["tip"][:2] - plan["tip"][:2]))
    if moved > RECHECK_MAX:
        sys.exit(f"다시 재니 {moved:.0f}mm 옮겨져 있어 내려가지 않아요")
    x, y = new["tip"][:2]
    if not (WORK_X[0] <= x <= WORK_X[1] and WORK_Y[0] <= y <= WORK_Y[1]):
        sys.exit("다시 잰 자리가 작업 범위 밖이라 내려가지 않아요")
    print(f"다시 잼: 처음 자리에서 {moved:.0f}mm")
    return {**plan, **new}


def look_again(bot, plan: dict) -> dict:
    """물건 위에서 사진을 새로 찍어 누운 물통을 다시 잰다. 가까이에서는 홈 자세용 가림(keep_px)을 쓰지 않는다."""
    _, _, _, view = look(bot.flange())
    mask = find_target(view, "bottle", close=True)
    if not mask.any():
        sys.exit("위에서 물통이 안 보여 내려가지 않아요")
    item = lying_bottle({"table": plan["table"], "height": plan["height"], "across": None, "points": np.zeros((1, 3))}, view, mask)
    return refine(plan, item, bot.tcp()[3:])


def show(view: dict, plan: dict, mask) -> None:
    shot = ROOT / "logs/grasp/pick.png"
    draw(view, plan["tip"], np.array([0.0, 0.0, -1.0]), plan["finger"], 0.09, shot, mask)
    if os.environ.get("DISPLAY"):          # 창은 별도 뷰어로 연다: 이 프로그램의 Ctrl+C와 정지에 영향이 없다
        subprocess.Popen(["xdg-open", str(shot)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    fmt = lambda p: f"({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f})"
    print(f"대기 {fmt(plan['hover'])} → 잡는 곳 {fmt(plan['tip'])}, 손목 {fmt(plan['abc'])}")
    print(f"그림: {shot}")


def plan_joint_move(bot, plan: dict, start: list, items: list) -> None:
    """물건 위까지의 관절 목표를 plan["goal"]에 넣는다. 닿지 않거나 경로가 낮으면 끝낸다.
    관찰 자세에서는 직선 이동이 거부돼 (2026-12-24) 물건 위까지는 관절 이동으로 간다."""
    abc = plan["abc"]
    flips = [abc, to_abc(zyz(abc) @ np.diag([-1.0, -1.0, 1.0]))]          # 손가락은 180도 대칭
    found = [(j, c) for c in flips for sol in range(8) if (j := bot.ik([*plan["hover"], *c], sol))]
    if not found:
        sys.exit("물건 위 자세에 닿을 수 없어 움직이지 않아요")
    plan["goal"], plan["abc"] = found[nearest(found, start)]
    low = bot.path_low(start, plan["goal"])
    need = max(i["table"] + i["height"] for i in items) + PATH_CLEAR
    turn = max(abs(a - b) for a, b in zip(plan["goal"], start))
    print(f"물건 위까지 관절 이동: 가장 크게 도는 관절 {turn:.0f}도, 손끝 최저 z {low:.0f}mm (필요 {need:.0f}mm 이상)")
    if low < need:
        sys.exit("이동 중 손끝이 너무 낮아져 움직이지 않아요")


def give_xyz() -> list:
    """팀이 정한 건네는 손끝 위치 [mm]."""
    cfg = yaml.safe_load(ACT.read_text(encoding="utf-8"))
    return [round(v * 1000.0, 1) for v in cfg["give"]["xyz"]]


def plan_give(bot, plan: dict, start: list, items: list) -> None:
    """건네는 위치를 plan["give"]에 넣는다. 그 위까지 관절로 간 뒤 똑바로 내려간다 (낮은 곳에서 그리퍼가 기울지 않게).
    두 구간 모두 팔 전체(관절 범위, 손끝 범위, 기울기, 팔꿈치, 금지 구역)를 검사한다."""
    xyz = give_xyz()
    above = [xyz[0], xyz[1], GIVE_ABOVE]
    found = [j for sol in range(8) if (j := bot.ik([*above, *plan["abc"]], sol))]
    if not found:
        sys.exit("건네는 위치에 닿을 수 없어요")
    goal = found[nearest([(j, None) for j in found], start)]
    low = bot.path_low(start, goal)
    need = max(i["table"] + i["height"] for i in items) + PATH_CLEAR
    if low < need:
        sys.exit(f"건네러 가는 길에 손끝이 낮아져요 (z {low:.0f}mm, 필요 {need:.0f}mm)")
    limits = yaml.safe_load(ACT.read_text(encoding="utf-8"))["limits"]
    now = np.radians(start)
    top = np.radians(goal)
    why = joint_path.check(now, joint_path.split(now, [top], 0.0175)[1:], limits)
    if not why:
        down = joint_path.line(top, np.array(xyz) / 1000.0, limits["links"])
        why = joint_path.check(top, down, limits) if down else "건네는 위치까지 똑바로 내려갈 수 없어요"
    if why:
        sys.exit(f"건네러 가는 길이 안전 검사에 걸려요: {why}")
    # 컵 위에서 처음 자세를 거치지 않고 바로 갈 수 있으면 바로 간다 (사용자 2026-12-26). 검사에 걸리면 처음 자세를 거친다
    here = np.radians(plan["goal"])
    direct = joint_path.check(here, joint_path.split(here, [top], 0.0175)[1:], limits)
    if not direct and bot.path_low(plan["goal"], goal) < need:
        direct = "손끝이 낮아져요"
    print("컵 위에서 건네는 곳으로 바로 가요" if not direct else f"바로 가는 길은 안 돼 처음 자세를 거쳐요: {direct}")
    plan["give"] = {"xyz": xyz, "above": above, "goal": goal, "direct": not direct}
    turn = max(abs(a - b) for a, b in zip(goal, start))
    print(f"건네는 곳 ({xyz[0]:.0f}, {xyz[1]:.0f}, {xyz[2]:.0f}), 처음 자세에서 가장 크게 도는 관절 {turn:.0f}도")


def execute(bot, plan: dict, start: list, ask, again=None) -> None:
    tip, abc, hover, goal = (plan[k] for k in ("tip", "abc", "hover", "goal"))
    bot.connect_gripper()
    if plan.get("force"):
        bot.hand.g = {**bot.hand.g, "force_n": plan["force"]}
    ask("비상정지 옆에 사람이 있고 테이블 근처가 비었나요?", always=True)
    bot.hand.open()
    ask("1) 물건 위로 이동")
    bot.home(goal)
    if again:                                        # 위에서 다시 재고, 고친 자리 위로 먼저 옮긴다
        plan = again()
        tip, abc, hover = (plan[k] for k in ("tip", "abc", "hover"))
        bot.line(hover, abc, DOWN_VEL)
    ask("2) 손끝이 물건을 향해 있나요? 다가갑니다")
    bot.line(tip, abc, DOWN_VEL)
    ask("3) 그리퍼를 닫습니다")
    bot.hand.close()
    w = bot.hand.width()
    print(f"   닫힌 폭 {w * 1000:.0f}mm → {'잡음' if w > HELD_MIN else '빈손'}")
    if w <= HELD_MIN:
        bot.hand.open()
        bot.line(hover, abc, DOWN_VEL)
        sys.exit("못 잡아서 위로 올라왔어요")
    ask("4) 들어 올립니다")
    bot.line(hover, abc, DOWN_VEL)
    w = bot.hand.width()
    print(f"   들어 올린 뒤 폭 {w * 1000:.0f}mm → {'들고 있음' if w > HELD_MIN else '놓침'}")
    if w <= HELD_MIN:
        sys.exit("놓쳤어요. 물건 위에서 멈춥니다. 물건을 확인하세요")
    give = plan.get("give")
    if not (give and give.get("direct")):
        ask("5) 잡은 채 처음 자세로 가져갑니다")
        bot.home(start)                              # 올 때 확인한 관절 경로를 거꾸로 간다
    if give:
        ask("6) 가는 길에 사람 손과 몸이 없나요? 건네는 위치로 갑니다", always=True)
        bot.home(give["goal"])
        bot.line(give["xyz"], abc, DOWN_VEL)
        ask("7) 팔이 선 뒤, 받는 사람이 컵을 아래에서 받쳐 잡았나요? 그리퍼를 엽니다", always=True, hand=True)
        bot.hand.open()
        bot.line(give["above"], abc, DOWN_VEL)                # 컵에서 위로 빠진 다음 돌아간다
        ask("8) 처음 자세로 돌아갑니다")
        bot.home(start)
        print("끝")
        return
    ask("6) 원래 있던 곳에 다시 내려놓습니다")
    bot.home(goal)
    bot.line(hover, abc, DOWN_VEL)
    bot.line(tip, abc, DOWN_VEL)
    bot.hand.open()
    bot.line(hover, abc, DOWN_VEL)
    ask("7) 처음 자세로 돌아갑니다")
    bot.home(start)
    print("끝")


def make_ask(a, wait_s: float):
    """단계 확인. --go면 아무것도 묻지 않고 바로 간다. 그리퍼를 열기 전(hand)에만 받을 시간 wait_s초를 준다."""
    def ask(msg: str, always: bool = False, hand: bool = False) -> None:
        if a.go:
            if hand:
                print(f"{wait_s:.0f}초 뒤 그리퍼를 열어요. 컵을 받치세요")
                time.sleep(wait_s)
        elif (always or not a.auto) and input(f"{msg}  [Enter=진행, q=그만] ").strip().lower() == "q":
            sys.exit("그만둡니다")
    return ask


def main() -> None:
    a = parse_args()
    if not a.dry_run:
        sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_robot"))
        from bedside_robot.signals import close_like_ctrl_c
        close_like_ctrl_c()                           # 터미널 창을 닫거나 kill해도 정지를 보낸다

    ask = make_ask(a, float(yaml.safe_load(ACT.read_text(encoding="utf-8"))["go_wait_s"]))
    shot = None
    if a.shot:
        shot, a.flange = load_shot(a.shot)
    bot, start, tcp, flange = start_pose(a, ask)
    objs, n, d, view = look(flange, shot)
    items = describe(objs, n, d)
    if a.tumbler:
        pick, standing = tumbler(a, items, view)
        if standing:
            side_cup(a, bot, standing[0], ask, standing[1])
            return
        _, why = choose(items, pick + 1)
        if pick in why:
            sys.exit(f"조건에 맞지 않아 움직이지 않아요: {why[pick]}")
        mask = None
    else:
        pick, mask = find_object(a, items, view)
    way = approach_of(a.target, items[pick]["height"])
    if a.target == "cup":
        posture = cup_posture(items[pick]["height"], view, mask)
        if posture is None:
            sys.exit("컵이 섰는지 누웠는지 모르겠어요 (가려졌을 수 있음). 움직이지 않아요")
        print(f"컵 판정: {'세워짐' if posture == 'standing' else '누워짐'} (높이 {items[pick]['height']:.0f}mm)")
        way = "side" if posture == "standing" else "top"
        if posture == "lying":
            items[pick] = lying_cup(items[pick], view, mask)
    if way == "side" and a.target == "cup":
        standing_cup(items, pick, view, mask)                 # 옆 물건과 컵 모양 확인
        side_cup(a, bot, rim_center(view, mask, items[pick]["table"]), ask)   # 손가락 여유는 한쪽 1cm 안팎이다
        return
    if way == "side":
        print(f"서 있는 물통(높이 {items[pick]['height']:.0f}mm): 옆에서 잡아야 해요 → tools/act/record_pick.py (먼저 --check)")
        if not a.dry_run:
            sys.exit("위에서는 잡지 않아요")
        return
    if a.target == "bottle":
        print(f"누운 물통(높이 {items[pick]['height']:.0f}mm): 위에서 잡아요")
    if a.target == "cup" and choose(items, pick + 1)[0] is None:
        sys.exit(f"조건에 맞지 않아 움직이지 않아요: {choose(items, pick + 1)[1].get(pick, '')}")
    plan = plan_grasp(items[pick], tcp)
    if a.target == "cup":
        plan["force"] = cup_force()
    show(view, plan, mask)
    if bot:
        plan_joint_move(bot, plan, start, items)
    if a.give and bot:
        plan_give(bot, plan, start, items)
    if a.dry_run:
        print("--dry-run: 움직이지 않고 끝냅니다")
        return
    try:
        again = None
        if items[pick].get("measured") and (a.tumbler or a.target == "bottle"):
            again = lambda: (look_again_tumbler if a.tumbler else look_again)(bot, plan)
        execute(bot, plan, start, ask, again)
    except (KeyboardInterrupt, RuntimeError) as e:
        stop_and_exit(bot, e)


if __name__ == "__main__":
    main()
