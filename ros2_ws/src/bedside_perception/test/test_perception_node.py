"""perception 노드: 가짜 영상·CameraInfo·TF를 주고 DetectedObjects를 받는다. 장비·모델 없음."""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from geometry_msgs.msg import TransformStamped                           # noqa: E402
from rclpy.duration import Duration                                      # noqa: E402
from rclpy.executors import SingleThreadedExecutor                       # noqa: E402
from sensor_msgs.msg import CameraInfo, CompressedImage                  # noqa: E402
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster     # noqa: E402

from bedside_core.config import config_path, load_config                 # noqa: E402
from bedside_interfaces.msg import DetectedObjects, ScreenBoxes                       # noqa: E402
from bedside_perception.perception_node import PerceptionNode, parse_fixed_pose   # noqa: E402
from test_measure import CENTER, K, SIZE, T, TABLE, box, render          # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
CFG = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "perception.yaml"))
CFG["flange_to_cam"] = config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy"
DEPTH, MASK = render([box()])


def flange_pose():
    """flange_to_cam과 곱하면 시험 카메라 자세 T가 되는 base_T_flange."""
    F = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy").copy()
    F[:3, 3] /= 1000.0
    return T @ np.linalg.inv(F)


def quat(R):
    q = np.zeros(4)
    q[3] = np.sqrt(max(1 + np.trace(R), 0)) / 2
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        q[i] = np.copysign(np.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 0)) / 2, R[k, j] - R[j, k])
    return q


class FakeDetector:
    sha256 = "0" * 64

    def __init__(self):
        self.out = [("bottle", 0.9, MASK)]
        self.keep = np.ones((480, 848), np.uint8)      # 1 = 모델이 보는 곳

    def detect(self, bgr):
        return self.out


class Rig:
    def __init__(self):
        self.detector = FakeDetector()
        self.node = PerceptionNode(CFG, self.detector)
        p = self.probe = rclpy.create_node("probe")
        self.got = []
        p.create_subscription(DetectedObjects, "detected_objects", self.got.append, 50)
        self.boxes = []
        p.create_subscription(ScreenBoxes, "screen_boxes", self.boxes.append, 50)
        self.color = p.create_publisher(CompressedImage, CFG["node"]["color_topic"], 10)
        self.depth = p.create_publisher(CompressedImage, CFG["node"]["depth_topic"], 10)
        self.info = p.create_publisher(CameraInfo, CFG["node"]["info_topic"], 10)
        self.tf, self.static_tf = TransformBroadcaster(p), StaticTransformBroadcaster(p)
        self.age, self.frozen = 0.0, None
        self.send_color = self.send_depth = True
        # 카메라 PC의 image_transport가 보내는 모양: 컬러는 JPEG, 깊이는 12바이트 설정 + 16비트 PNG
        self.color_data = cv2.imencode(".jpg", np.zeros((480, 848, 3), np.uint8))[1].tobytes()
        self.depth_data = bytes(12) + cv2.imencode(".png", (DEPTH * 1000).round().astype(np.uint16))[1].tobytes()
        self.depth_format = "16UC1; compressedDepth png"
        self.exes = []
        for n in (self.node, p):               # 노드가 TF를 기다려도 probe는 계속 발행하도록 따로 돌린다
            exe = SingleThreadedExecutor()
            exe.add_node(n)
            threading.Thread(target=exe.spin, daemon=True).start()
            self.exes.append(exe)
        p.create_timer(0.1, self.images)

    def stamp(self, ago=0.0):
        return (self.probe.get_clock().now() - Duration(seconds=ago)).to_msg()

    def images(self):
        stamp = self.frozen or self.stamp(self.age)
        color, depth, info = CompressedImage(), CompressedImage(), CameraInfo()
        color.header.stamp = depth.header.stamp = info.header.stamp = stamp
        color.format, color.data = "rgb8; jpeg compressed bgr8", self.color_data
        depth.format, depth.data = self.depth_format, self.depth_data
        info.height, info.width, info.k = 480, 848, [float(v) for v in K.ravel()]
        self.info.publish(info)
        if self.send_color:
            self.color.publish(color)
        if self.send_depth:
            self.depth.publish(depth)

    def transform(self, dx=0.0, turn=0.0, ago=0.0):
        pose = flange_pose()
        c, s = np.cos(turn), np.sin(turn)
        R = pose[:3, :3] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        m = TransformStamped()
        m.header.stamp, m.header.frame_id = self.stamp(ago), CFG["frames"]["base"]
        m.child_frame_id = CFG["frames"]["flange"]
        t, r = m.transform.translation, m.transform.rotation
        t.x, t.y, t.z = float(pose[0, 3] + dx), float(pose[1, 3]), float(pose[2, 3])
        r.x, r.y, r.z, r.w = [float(v) for v in quat(R)]
        return m

    def wait(self, cond, sec=5.0):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def close(self):
        for e in self.exes:
            e.shutdown()
        self.node.destroy_node()
        self.probe.destroy_node()


@pytest.fixture
def rig():
    rclpy.init()
    r = Rig()
    yield r
    r.close()
    rclpy.shutdown()


def still(rig):
    rig.static_tf.sendTransform(rig.transform())


def test_one_thing_is_published_in_the_base_frame(rig):
    still(rig)
    assert rig.wait(lambda: rig.got)
    m = rig.got[-1]
    assert m.header.frame_id == "base_link" and [o.label for o in m.objects] == ["water"]
    o = m.objects[0]
    assert np.hypot(o.position.x - CENTER[0], o.position.y - CENTER[1]) < 0.01
    assert abs(o.position.z - (TABLE + SIZE[2] / 2)) < 0.01 and o.id == "1" and o.confidence == pytest.approx(0.9)


def test_screen_boxes_go_with_the_published_things(rig):
    still(rig)
    assert rig.wait(lambda: rig.got and rig.boxes and rig.got[-1].objects)
    b = rig.boxes[-1].boxes
    assert [x.label for x in b] == [o.label for o in rig.got[-1].objects]
    assert all(0 <= x.x < 1 and 0 <= x.y < 1 and 0 < x.w <= 1 - x.x + 1e-6 and 0 < x.h <= 1 - x.y + 1e-6 for x in b)


def test_nothing_detected_is_an_empty_list(rig):
    rig.detector.out = []
    still(rig)
    assert rig.wait(lambda: rig.got) and not rig.got[-1].objects


def test_no_tf_publishes_nothing(rig):
    assert not rig.wait(lambda: rig.got, 2.0)


def test_old_image_publishes_nothing(rig):
    rig.age = 2.0
    still(rig)
    assert not rig.wait(lambda: rig.got, 2.0)


def test_same_image_is_not_published_twice(rig):
    rig.frozen = rig.stamp()                       # 카메라가 끊기고 마지막 영상만 다시 오는 것처럼
    still(rig)
    assert rig.wait(lambda: rig.got)
    time.sleep(1.5)
    assert len(rig.got) == 1


@pytest.mark.parametrize("motion", [lambda t: {"dx": 0.05 * t}, lambda t: {"turn": 0.3 * t}],
                         ids=["moving", "turning_in_place"])
def test_moving_arm_publishes_nothing(rig, motion):
    start = time.monotonic()
    rig.probe.create_timer(0.02, lambda: rig.tf.sendTransform(rig.transform(**motion(time.monotonic() - start))))
    assert not rig.wait(lambda: rig.got, 2.5)


def test_tf_that_arrives_late_is_waited_for(rig):
    def late():
        rig.tf.sendTransform(rig.transform(ago=0.1))       # 영상보다 0.1초 늦게 온다
    rig.probe.create_timer(0.02, late)
    assert rig.wait(lambda: rig.got)


def test_fixed_pose_is_refused_on_the_real_robot_domain():
    pose = [0.4, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]
    assert parse_fixed_pose(pose, "77")[2, 3] == 0.5
    assert parse_fixed_pose([], "60") is None
    with pytest.raises(SystemExit):
        parse_fixed_pose(pose, "60")
    with pytest.raises(SystemExit):
        parse_fixed_pose(pose[:6], "77")


def test_thing_cut_by_the_gray_area_is_dropped(rig):
    rig.detector.keep[:, np.nonzero(MASK)[1].max() - 20:] = 0      # 물건 오른쪽이 가린 곳에 걸림
    rig.detector.out = [("bottle", 0.9, MASK & (rig.detector.keep > 0))]
    still(rig)
    assert rig.wait(lambda: rig.got) and not rig.got[-1].objects


@pytest.mark.parametrize("off,word", [("send_color", "컬러"), ("send_depth", "깊이")])
def test_missing_stream_is_said(rig, off, word):
    said = []
    rig.node._warn = lambda key, text: said.append(text)
    setattr(rig, off, False)
    still(rig)
    assert rig.wait(lambda: any(word in t for t in said))


def test_depth_compressed_another_way_is_said(rig):
    said = []
    rig.node._warn = lambda key, text: said.append(text)
    rig.depth_format = "16UC1; compressedDepth rvl"
    still(rig)
    assert rig.wait(lambda: any("rvl" in t for t in said)) and not rig.got
