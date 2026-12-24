import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from bedside_core.safety.patient import Item                              # noqa: E402
from bedside_gaze.gaze_node import GazeNode                               # noqa: E402
from bedside_interfaces.msg import GazeRay, GazeTarget                    # noqa: E402


class Store:
    down = False

    def items(self):
        if self.down:
            raise ConnectionError("db")
        return {"water": Item("water", ("물", "물통"), "drink", 200, ())}


T = np.array([[0, -1, 0, 0.8], [1, 0, 0, -0.2], [0, 0, 1, 0.0], [0, 0, 0, 1]], float)


class Rig:
    def __init__(self, t):
        self.store = Store()
        self.node, self.probe = GazeNode(self.store, "base_link", t, port=0), rclpy.create_node("probe")
        self.got, self.rays = [], []
        self.probe.create_subscription(GazeTarget, "gaze_target", self.got.append, 10)
        self.probe.create_subscription(GazeRay, "gaze_ray", self.rays.append, 10)
        end = time.monotonic() + 5
        while self.node.pub.get_subscription_count() + self.node.pub_ray.get_subscription_count() < 2 and time.monotonic() < end:
            time.sleep(0.02)

    def post(self, body, path="/gaze"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.node.port}{path}", data), timeout=3) as r:
                code = r.status
        except urllib.error.HTTPError as e:
            code = e.code
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            rclpy.spin_once(self.probe, timeout_sec=0.02)
        return code


@pytest.fixture(params=[None, T], ids=["names", "lines"])
def rig(request):
    rclpy.init()
    r = Rig(request.param)
    yield r
    r.node.destroy_node()
    r.probe.destroy_node()
    rclpy.shutdown()


def test_names_and_lines(rig):
    assert rig.post({"name": "물통"}) == 200 and rig.got[-1].label == "water"
    assert rig.post({"name": "리모컨", "eye": [0.2, -0.5, 0.6], "to": [0, 2, -2]}) == 200 and rig.got[-1].label == ""
    if rig.node.t is None:
        assert not rig.rays
    else:
        r = rig.rays[-1]
        assert r.header.frame_id == "base_link" and (r.origin.x, r.origin.y, r.origin.z) == pytest.approx((1.3, 0.0, 0.6))
        assert (r.direction.x, r.direction.y, r.direction.z) == pytest.approx((-0.7071, 0, -0.7071), abs=1e-3)


def test_bad_input_does_not_stop_it(rig):
    for bad in (b"abc", b"[1]", b"{}", {"name": 3}, {"name": "", "eye": [0, 0, 0]}, b"x" * 5000, b""):
        assert rig.post(bad) == 400, bad
    if rig.node.t is not None:
        for eye, to in (([0, 0], [0, 0, 1]), ([0, 0, 0], [0, 0, 0]), ("abc", "abc"), ([0, 0, 0], [0, None, 1])):
            assert rig.post({"name": "물통", "eye": eye, "to": to}) == 400
    assert rig.post({"name": "물통"}, "/other") == 404 and not rig.got
    rig.store.down = True
    assert rig.post({"name": "물통"}) == 503 and not rig.got
    rig.store.down = False
    assert rig.post({"name": "물통"}) == 200 and rig.got[-1].label == "water"


def test_never_claims_to_watch_people(rig):
    names = {p.topic_name.strip("/") for p in rig.node.publishers}
    assert not names & {"heartbeat", "human_state"}
