"""사람 감시 노드 (human_node.py). 카메라와 MediaPipe 대신 꾸며 낸 사람을 넣는다."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
sys.path.insert(0, str(Path(__file__).parent))
from bedside_core.config import config_path, load_config                   # noqa: E402
from bedside_gaze import human_node as H                                   # noqa: E402
from bedside_interfaces.msg import Heartbeat, HumanState                   # noqa: E402
from test_people import SEEN, W, lens, shoot                               # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
CFG = load_config(config_path(ROOT, "common.yaml"))


class Eyes:
    def __init__(self, ln):
        self.person, self.hands = (W, shoot(ln, W + [0, 0.2, 1.8]), SEEN), []

    def __call__(self, bgr):
        return [self.person] if self.person else [], self.hands


class Rig:
    def __init__(self):
        ln = lens()
        ln.markers = {1: np.array([100., 100.]), 3: np.array([400., 100.]), 5: np.array([200., 300.])}
        self.eyes, self.marks, self.rng, self.t = Eyes(ln), dict(ln.markers), np.random.default_rng(0), 100.0
        self.node, self.probe = H.HumanNode(CFG, ln, self.eyes, lambda im: self.marks), rclpy.create_node("probe")
        self.got, self.beats = [], []
        self.probe.create_subscription(HumanState, "human_state", self.got.append, 50)
        self.probe.create_subscription(Heartbeat, "heartbeat", self.beats.append, 50)
        end = time.monotonic() + 5
        while self.node.pub.get_subscription_count() + self.node.beat.get_subscription_count() < 2 and time.monotonic() < end:
            time.sleep(0.02)
        self.img = self.new()

    def new(self, size=(720, 1280, 3)):
        return self.rng.integers(0, 255, size, np.uint8)

    def show(self, img=None, dt=0.1):
        """그림 한 장을 보여 주고, 그때 나온 메시지들."""
        self.t += dt
        n = len(self.got)
        self.node.take(self.new() if img is None else img, self.t)
        end = time.monotonic() + 0.1
        while time.monotonic() < end:
            rclpy.spin_once(self.probe, timeout_sec=0.01)
        return self.got[n:]


@pytest.fixture
def rig():
    rclpy.init()
    r = Rig()
    yield r
    r.node.destroy_node()
    r.probe.destroy_node()
    rclpy.shutdown()


def test_tells_where_people_are(rig, monkeypatch):
    m, = rig.show()
    assert m.valid and m.heads and m.bodies and m.hands and m.header.frame_id == "base_link" and rig.beats[0].source == "gaze"


def test_stamp_is_when_the_picture_was_taken(rig):
    rig.t = time.monotonic() - 0.2 - 0.1
    m, = rig.show()
    late = time.time() - m.header.stamp.sec - m.header.stamp.nanosec * 1e-9
    assert 0.3 <= late < 0.7                                    # 받은 뒤 0.2초 + 카메라 지연 0.1초


def test_nobody_is_a_failure_after_a_moment(rig):
    rig.show()
    rig.eyes.person = None
    assert rig.show() == [] and rig.show() == []                # 한두 장 놓친 것은 알리지 않는다. 앞의 신호가 오래된 것으로 여유가 늘어난다
    rig.show()
    assert not rig.show()[0].valid
    rig.eyes.hands = [(np.zeros((21, 3)), np.zeros((21, 2)))]
    assert not rig.show()[0].valid                              # 손만으로는 환자를 보고 있는 것이 아니다


def test_a_person_that_cannot_be_measured_is_a_failure(rig):
    rig.show()
    w, px, seen = rig.eyes.person
    rig.eyes.person = (w, px + rig.rng.normal(0, 200, px.shape), seen)
    out = [m for _ in range(5) for m in rig.show()]
    assert out and not any(m.valid for m in out)


def test_frozen_camera(rig):
    img = rig.new()
    assert rig.show(img)[0].valid
    n = len(rig.beats)
    out = [m.valid for _ in range(6) for m in rig.show(img)]
    assert out[-1] is False and len(rig.beats) - n < 6          # 생존 신호도 끊는다
    assert rig.show()[0].valid


def test_moved_camera(rig):
    rig.show()
    rig.marks = {i: p + 12 for i, p in rig.marks.items()}
    assert not rig.show(dt=CFG["human"]["recheck_s"] + 0.1)[0].valid and "움직였어요" in rig.node.why
    rig.marks = {}                                              # 가려졌다고 다시 믿지 않는다
    assert not rig.show(dt=CFG["human"]["recheck_s"] + 0.1)[0].valid


def test_covered_markers_do_not_stop(rig):
    rig.marks = {1: np.zeros(2)}                                # 하나만 보임
    assert rig.show(dt=10)[0].valid


def test_other_picture_size(rig):
    assert not rig.show(rig.new((480, 640, 3)))[0].valid


def test_camera_reopens_and_gives_only_new_pictures():
    pytest.importorskip("cv2")

    class Cap:
        opened = 0

        def __init__(self, src):
            Cap.opened += 1
            self.n = 0

        def set(self, *a):
            pass

        def read(self):
            time.sleep(0.01)
            self.n += 1
            return (True, self.n) if self.n < 5 else (False, None)

        def release(self):
            pass
    c = H.Camera(0, (1280, 720), Cap)
    try:
        assert c.read(1.0)
        time.sleep(0.2)
        c.read(0.1)
        assert c.read(0.1) is None                              # 같은 그림을 두 번 주지 않는다
        assert c.read(2.0) and Cap.opened == 2
    finally:
        c.close()
