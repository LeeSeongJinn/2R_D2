"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--dry-run 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

  venvs/grasp/bin/python tools/grasp/pick.py --dry-run   로봇을 움직이지 않는다: 무엇을 어디서 잡을지만 보여 준다
  venvs/grasp/bin/python tools/grasp/pick.py             단계마다 Enter를 눌러야 움직인다
  venvs/grasp/bin/python tools/grasp/pick.py --auto      시작할 때 한 번만 묻고 끝까지 간다 (위의 것이 된 뒤에)
  ... --dry-run --flange x y z a b c   드라이버 없이 계산만 (플랜지 posx를 직접 넣는다)

저장소 폴더(direnv)에서, 드라이버(roboton)를 켠 뒤 실행한다. 손목 카메라 USB는 이 PC에 꽂는다.
테이블 위의 둥글고 작은 물건(가로 9.5cm 이하) 하나를 위에서 잡아 올리고, 제자리에 놓고 시작 자세로 돌아온다.
멈추기: 비상정지(가장 확실) 또는 Ctrl+C.
시험 전용이다: 사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HAND_EYE = ROOT / "ros2_ws/src/bedside_robot/handover/config/flange_to_cam.npy"   # 플랜지 → 컬러 카메라 (mm)
SRV = "/dsr01/dsr_controller2/"

# 길이 mm, 속도 mm/s. 처음 시험이라 느리게 둔다
TRAVEL_VEL, DOWN_VEL, JOINT_VEL = 50.0, 30.0, 10.0
WORK_X, WORK_Y = (300.0, 700.0), (-300.0, 300.0)   # 잡을 수 있는 범위
MAX_SIZE = 95.0          # 물건 가로. RG2 최대 110
HEIGHT = (50.0, 300.0)   # 테이블에서 물건 높이
GRIP_DOWN = 35.0         # 꼭대기에서 이만큼 내려가 잡는다
MIN_OVER_TABLE = 30.0    # 손끝은 테이블에서 이보다 낮게 가지 않는다
HOVER = 150.0            # 물건 위 대기 높이
CLEAR = 90.0             # 다른 물건과 최소 거리
FORCE_STEPS = 8          # 25 x 8 = 200 → 20N
HELD_MIN = 0.015         # 닫은 폭이 이보다 크면 잡은 것 [m]


def zyz(abc) -> np.ndarray:
    a, b, c = (math.radians(v) for v in abc)
    rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return rz(a) @ ry @ rz(c)


def look(flange) -> tuple:
    """카메라 한 장 → 베이스 좌표의 점, 테이블 평면, 물건 덩어리."""
    import open3d as o3d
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
    depth = np.median(np.stack(frames), axis=0) * scale * 1000
    v, u = np.nonzero((depth > 100) & (depth < 1300))
    z = depth[v, u]
    cam = np.stack([(u - k.ppx) * z / k.fx, (v - k.ppy) * z / k.fy, z], 1)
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
    K = np.array([[k.fx, 0, k.ppx], [0, k.fy, k.ppy], [0, 0, 1]])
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
        size = max(cv2.minAreaRect(near[:, :2].astype(np.float32))[1])
        table = float(-(d + n[0] * xy[0] + n[1] * xy[1]) / n[2])
        out.append({"xy": xy, "height": height, "size": float(size), "table": table, "points": o})
    return out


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

    def home(self, joints) -> None:
        r = self.call(SRV + "motion/move_joint", self.S.MoveJoint, pos=[float(v) for v in joints],
                      vel=JOINT_VEL, acc=JOINT_VEL, mode=0, sync_type=1)
        if not r.success:
            raise RuntimeError("관절 이동 명령이 거부됐어요")
        self._wait(60)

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
    ap.add_argument("--flange", type=float, nargs=6)
    a = ap.parse_args()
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
    pick, why = choose(items, a.object)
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
    abc = wrist(approach, finger, start_tcp[3:])
    hover = tip - approach * ((above - tip[2]) / -approach[2])        # 잡는 방향을 따라 물러난 점
    lift = np.array([tip[0], tip[1], above])
    shot = ROOT / "logs/grasp/pick.png"
    draw(view, tip, approach, finger, width, shot)
    fmt = lambda p: f"({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f})"
    print(f"#{pick + 1}을 잡아요: 대기 {fmt(hover)} → 잡는 곳 {fmt(tip)}, 손목 ({abc[0]:.0f}, {abc[1]:.0f}, {abc[2]:.0f})")
    print(f"그림: {shot}")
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
        bot.line(hover, abc, TRAVEL_VEL)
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
