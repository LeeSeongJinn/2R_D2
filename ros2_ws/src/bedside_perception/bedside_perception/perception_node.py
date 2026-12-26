"""perception 노드: 손목 D435 영상 → detected_objects (로봇 베이스 좌표). 로봇에 명령하지 않고 영상을 저장하지 않는다.

팔이 움직이거나, TF가 없거나, 테이블을 못 찾거나, 영상이 오래되면 아무것도 보내지 않는다.
실행: venvs/detect/bin/python -m bedside_perception.perception_node --ros-args -p root:=$PWD
"""
from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage
from tf2_ros import Buffer, TransformException, TransformListener

from bedside_core.config import config_path, load_config
from bedside_interfaces.msg import DetectedObject, DetectedObjects, ScreenBox, ScreenBoxes

from .desk_node import DeskNode, load_token
from .locate import NotGraspable, cloud, on_table, table_height
from .measure import EDGE_PX, measure, touches_edge
from .tracker import Tracker

REAL_DOMAIN = "60"       # 로봇 도메인 (CLAUDE.md)
LOG_EVERY_S = 5.0        # 같은 이유는 이 간격으로만 남긴다
KEEP_FRAMES = 5          # 컬러·깊이 짝을 맞추려고 잠깐 둔다


def matrix(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                 [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                 [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
    T[:3, 3] = x, y, z
    return T


def parse_fixed_pose(values, domain: str):
    """드라이버 없이 개발할 때 TF 대신 쓰는 base_T_flange. 실물 도메인에서는 시작하지 않는다."""
    if not list(values):
        return None
    if domain == REAL_DOMAIN:
        raise SystemExit("fixed_pose는 실물 도메인(60)에서 쓸 수 없습니다")
    if len(values) != 7:
        raise SystemExit("fixed_pose는 x, y, z, qx, qy, qz, qw 7개입니다")
    return matrix(*values)


def decode_color(m) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"컬러 영상을 풀지 못했습니다: {m.format}")
    return bgr


def decode_depth(m) -> np.ndarray:
    """compressedDepth: 앞 12바이트는 설정, 뒤는 16비트 PNG (mm)."""
    if not m.format.startswith("16UC1") or "rvl" in m.format:
        raise ValueError(f"깊이 영상 형식이 다릅니다: {m.format}")
    mm = cv2.imdecode(np.frombuffer(m.data, np.uint8)[12:], cv2.IMREAD_UNCHANGED)
    if mm is None or mm.dtype != np.uint16:
        raise ValueError(f"깊이 영상을 풀지 못했습니다: {m.format}")
    return mm


class PerceptionNode(Node):
    def __init__(self, cfg: dict, detector, fixed_pose=None):
        super().__init__("perception")
        self.cfg, self.n, self.detector = cfg, cfg["node"], detector
        self.fixed_pose = fixed_pose
        F = np.load(cfg["flange_to_cam"]).copy()
        F[:3, 3] /= 1000.0
        self.flange_to_cam = F
        self.tracker = Tracker(self.n["match_m"], self.n["forget_s"])
        self.colors, self.depths = deque(maxlen=KEEP_FRAMES), deque(maxlen=KEEP_FRAMES)
        self.K, self.done, self.logged = None, 0, {}
        self.pub = self.create_publisher(DetectedObjects, "detected_objects", 10)
        self.pub_boxes = self.create_publisher(ScreenBoxes, "screen_boxes", 10)     # 환자 화면에서 고를 곳
        self.create_subscription(CompressedImage, self.n["color_topic"], lambda m: self.colors.append(m), qos_profile_sensor_data)
        self.create_subscription(CompressedImage, self.n["depth_topic"], lambda m: self.depths.append(m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.n["info_topic"], self._on_info, qos_profile_sensor_data)
        self.buffer = Buffer()
        # node=None: 수신용 노드를 따로 만들어 돌린다. TF를 기다리는 동안에도 받는다
        self.listener = TransformListener(self.buffer, None, spin_thread=True)
        self.create_timer(1.0 / self.n["rate_hz"], self._tick)

    def destroy_node(self):
        self.listener.executor.shutdown()
        self.listener.dedicated_listener_thread.join(2.0)
        return super().destroy_node()

    def _on_info(self, m) -> None:
        self.K = np.array(m.k, float).reshape(3, 3)

    def _warn(self, key: str, text: str) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.logged.get(key, -LOG_EVERY_S) >= LOG_EVERY_S:
            self.logged[key] = now
            self.get_logger().warn(text)

    def _pair(self):
        """아직 안 쓴, 촬영 시각이 같은 컬러·깊이 중 가장 새 것."""
        depths = {Time.from_msg(m.header.stamp).nanoseconds: m for m in list(self.depths)}
        for color in reversed(list(self.colors)):
            t = Time.from_msg(color.header.stamp).nanoseconds
            if t > self.done and t in depths:
                return t, color, depths[t]
        return None

    def _missing(self) -> str:
        """왜 잴 영상이 없는지 (토픽 이름, 도메인, 카메라 설정을 확인할 단서)."""
        for have, what, key in ((self.K is not None, "camera_info", "info_topic"),
                                (self.colors, "컬러 영상", "color_topic"), (self.depths, "깊이 영상", "depth_topic")):
            if not have:
                return f"{what}을 못 받았습니다: {self.n[key]}"
        if Time.from_msg(self.colors[-1].header.stamp).nanoseconds > self.done:
            return "컬러와 깊이의 촬영 시각이 맞지 않습니다"
        return "새 영상이 안 옵니다"

    def _flange(self, t: int):
        """촬영 시각의 base_T_flange. 팔이 움직이는 중이거나 TF가 없으면 None."""
        if self.fixed_pose is not None:
            return self.fixed_pose
        frames = self.cfg["frames"]
        poses = []
        try:
            for ns, wait in ((t, self.n["tf_wait_s"]), (t - int(self.n["still_s"] * 1e9), 0.0)):
                tf = self.buffer.lookup_transform(frames["base"], frames["flange"],
                                                  Time(nanoseconds=ns, clock_type=self.get_clock().clock_type),
                                                  timeout=Duration(seconds=wait)).transform
                p, q = tf.translation, tf.rotation
                poses.append(matrix(p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        except TransformException as e:
            self._warn("tf", f"TF가 없어 보내지 않습니다: {e}")
            return None
        now, before = poses
        cos = (np.trace(before[:3, :3].T @ now[:3, :3]) - 1) / 2
        if (np.linalg.norm(now[:3, 3] - before[:3, 3]) > self.n["still_m"]
                or np.arccos(np.clip(cos, -1, 1)) > self.n["still_rad"]):
            self._warn("moving", "팔이 움직이는 중이라 보내지 않습니다")
            return None
        return now

    def _tick(self) -> None:
        pair = self._pair()
        if pair is None or self.K is None:
            # 방금 처리했다면 다음 영상을 기다리는 중일 뿐이다
            if (self.get_clock().now().nanoseconds - self.done) * 1e-9 > self.n["max_frame_age_s"]:
                self._warn("input", self._missing())
            return
        t, color, depth = pair
        age = (self.get_clock().now().nanoseconds - t) * 1e-9
        if age > self.n["max_frame_age_s"]:
            self._warn("old", f"영상이 {age:.1f}초 지나 보내지 않습니다")
            return
        flange = self._flange(t)
        if flange is None:
            return
        self.done = t
        try:
            objects = self._objects(t * 1e-9, color, depth, flange @ self.flange_to_cam)
        except NotGraspable as e:
            self._warn("table", str(e))
            return
        except Exception as e:                  # 한 장이 잘못돼도 노드는 계속 돈다
            self._warn("frame", f"영상 처리 실패: {e}")
            return
        out = DetectedObjects(objects=objects)
        out.header.stamp, out.header.frame_id = color.header.stamp, self.cfg["frames"]["base"]
        self.pub.publish(out)
        self.pub_boxes.publish(ScreenBoxes(header=out.header, boxes=self.boxes))

    def _objects(self, now: float, color, depth, T: np.ndarray) -> list:
        bgr, mm = decode_color(color), decode_depth(depth)
        d = mm.astype(np.float32) / 1000.0
        cup = self.cfg["cup"]
        table_z = table_height(on_table(cloud(d, self.K, T, step=4), cup), cup)
        # 검출기가 회색으로 가리는 곳도 모델에게는 화면 끝이다. 거기 걸린 물건은 중심이 틀린다
        inner = cv2.erode(self.detector.keep, np.ones((2 * EDGE_PX + 1,) * 2, np.uint8)) > 0
        found, self.boxes = [], []
        for name, score, mask in self.detector.detect(bgr):
            label = self.n["labels"].get(name)
            if label is None:
                continue
            if (mask & ~inner).any():
                self._warn(f"drop:{label}", f"{label}을(를) 뺍니다: 가린 곳(keep_px 밖)에 걸림")
                continue
            m = measure(mask, d, self.K, T, table_z, self.n["min_points"], erode_px=self.n["mask_erode_px"],
                        top_band_m=self.n["top_band_m"], mode_top=name == "tissue_box")
            if m is None:
                why = "화면 끝에 걸림" if touches_edge(mask) else "깊이 점 부족"
                self._warn(f"drop:{label}", f"{label}을(를) 뺍니다: {why}")
                continue
            found.append((label, score, m))
            ys, xs = np.nonzero(mask)
            h, w = mask.shape
            self.boxes.append(ScreenBox(label=label, x=float(xs.min() / w), y=float(ys.min() / h),
                                        w=float((xs.max() - xs.min() + 1) / w), h=float((ys.max() - ys.min() + 1) / h)))
        ids = self.tracker.assign([(label, m.x, m.y) for label, _, m in found], now)
        out = []
        for i, (label, score, m) in zip(ids, found):
            o = DetectedObject(id=i, label=label, yaw=m.yaw, confidence=score)
            o.position.x, o.position.y, o.position.z = m.x, m.y, m.z - m.height / 2   # 상자 한가운데 (m.z는 윗면)
            o.size.x, o.size.y, o.size.z = m.size_x, m.size_y, m.height
            out.append(o)
        return out


def main() -> None:
    rclpy.init()
    boot = rclpy.create_node("perception_params")
    root = Path(boot.declare_parameter("root", ".").value).resolve()
    from rcl_interfaces.msg import ParameterDescriptor
    values = boot.declare_parameter("fixed_pose", [0.0], ParameterDescriptor(dynamic_typing=True)).value
    boot.destroy_node()
    values = [] if list(values) == [0.0] else [float(v) for v in values]
    pose = parse_fixed_pose(values, os.environ.get("ROS_DOMAIN_ID", "0"))
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, "perception.yaml"))
    cfg["flange_to_cam"] = config_path(root, "perception.yaml").parent / "flange_to_cam.npy"
    from .detector import Detector
    sys.path.append(str(root / "tools"))
    import model_fetch
    model_dir = root / cfg["node"]["model_dir"]
    model_fetch.ensure(model_dir, root)                 # 없으면 MLflow에서 그 버전을 받는다
    detector = Detector(model_dir, cfg["node"]["conf"])
    node = PerceptionNode(cfg, detector, pose)
    node.get_logger().info(f"모델 {cfg['node']['model_dir']} sha256 {detector.sha256}")
    exe, desk = SingleThreadedExecutor(), None          # 한 스레드: 두 노드가 모델을 같이 쓴다
    exe.add_node(node)
    if cfg["desk"]["url"]:
        load_token(root / ".env")
        desk = DeskNode(cfg["desk"], cfg["node"]["labels"], detector)
        exe.add_node(desk)
    try:
        exe.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if desk:
            desk.destroy_node()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
