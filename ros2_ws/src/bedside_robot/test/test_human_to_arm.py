"""고정 카메라의 사람 감시(bedside_gaze/human_node.py) → robot 노드 → 로봇 서버(모의)까지. 영상과 팔은 가짜다."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "bedside_gaze/test")]
from bedside_core.config import config_path, load_config                   # noqa: E402
from bedside_gaze import human_node as H                                   # noqa: E402
from bedside_interfaces.msg import RobotStatus                             # noqa: E402
from test_fetch_arm import ROOT, make, result                              # noqa: E402, F401
from test_people import SEEN, W, lens, shoot                               # noqa: E402


class Room:
    """침대에 있는 환자를 고정 카메라로 계속 본다. at: 카메라 기준 환자의 자리."""

    def __init__(self, ln):
        self.lens, self.at, self.reach, self.on, self.frozen = ln, np.array([1.2, -0.3, 3.4]), None, True, False
        self.node = H.HumanNode(load_config(config_path(ROOT, "common.yaml")), ln, self, lambda im: {})
        self.rng, self.run = np.random.default_rng(0), True
        self.img = self.new()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def new(self):
        return self.rng.integers(0, 255, (720, 1280, 3), np.uint8)

    def __call__(self, bgr):
        w = W.copy()
        px = shoot(self.lens, w + self.at)
        return ([(w, px, SEEN)] if self.on else []), []

    def _loop(self):
        while self.run:
            self.img = self.img if self.frozen else self.new()
            self.node.take(self.img, time.monotonic())
            time.sleep(0.05)

    def move(self, robot):
        """환자의 몸 가운데를 로봇 기준 이 자리로."""
        self.at = (np.asarray(robot) - self.lens.t[:3, 3]) @ self.lens.t[:3, :3]

    def close(self):
        self.run = False
        self.th.join(2)
        self.node.destroy_node()


@pytest.fixture
def ward(make):                                                            # noqa: F811
    rig = make(lift_s=60.0)
    ln = lens()
    ln.size = (1280, 720)
    room = Room(ln)
    room.move((1.6, 1.0, 0.6))                                             # 팔에서 멀리
    rig.sources, rig.human_valid = ["voice"], None                         # 시험용 신호를 끄고 진짜 감시 노드만
    objects = threading.Event()

    def see():                                                             # 물건 자리는 계속 보낸다
        from bedside_interfaces.msg import DetectedObject, DetectedObjects
        while not objects.is_set():
            m = DetectedObjects()
            m.header.frame_id = "base_link"
            o = DetectedObject(id="1", label="water", confidence=0.9)
            o.position.x, o.position.y, o.position.z = 0.5, -0.2, 0.1
            m.objects = [o]
            rig.pub["detected_objects"].publish(m)
            time.sleep(0.05)
    threading.Thread(target=see, daemon=True).start()
    time.sleep(1.5)
    assert rig.wait(lambda: rig.node.crowd.valid and any(k == "head" for k, _ in rig.node.crowd.people), 5)
    if rig.node.latch.stopped:                                             # 신호를 갈아 끼우는 사이의 정지
        assert rig.wait(lambda: rig.release().success, 5), rig.release().reason
    yield rig, room
    objects.set()
    room.close()


def test_patient_seen_by_the_camera_does_not_block_a_clear_path(ward):
    rig, room = ward
    assert rig.deliver().accepted
    assert rig.wait(lambda: rig.node.arm.still, 30), (rig.node.latch.reason, rig.svc.status.get())


def test_patient_leaning_over_the_table_stops_the_arm_until_they_leave(ward):
    rig, room = ward
    handle = rig.deliver()
    assert handle.accepted and rig.wait(lambda: "집기" in rig.phases, 10)
    room.move((0.5, 0.1, 0.3))
    assert not result(rig, handle, 10).success
    assert rig.wait(lambda: rig.state().stop_cause == RobotStatus.CAUSE_SAFETY) and "사람" in rig.node.latch.reason
    r = rig.release()
    assert not r.success and "사람" in r.reason
    room.move((1.6, 1.0, 0.6))
    assert rig.wait(lambda: rig.release().success, 5)


@pytest.mark.parametrize("how", ["covered", "frozen"])
def test_camera_that_sees_nothing_stops_the_arm(ward, how):
    rig, room = ward
    handle = rig.deliver()
    assert handle.accepted and rig.wait(lambda: "집기" in rig.phases, 10)
    room.on, room.frozen = how != "covered", how == "frozen"
    t = time.monotonic()
    assert rig.wait(lambda: rig.node.latch.stopped, 5) and time.monotonic() - t < 1.5
    assert not result(rig, handle, 10).success and not rig.release().success
    assert rig.state().stop_cause == RobotStatus.CAUSE_LOST
