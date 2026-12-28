"""재기 → 다가가기 → 다시 재기 → 잡기 → 내려놓기를, 팔을 따라 움직이는 가짜 카메라로 끝까지 이어 본다. 로봇을 움직이지 않는다."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fake_scene as fs  # noqa: E402
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

FILES = [rp.load_config(rp.config_path(rp.ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]


def config(label):
    c = rp.top_pick.setup(*FILES, label, moves=False)
    c["speed"]["tip_max"] = c["speed"]["low"]["tip_max"] = 1e9          # 가짜 팔은 30배로 움직인다
    c["loop"]["settle_s"] = 0.0
    return c


START = FILES[0]["start_joints"]
THINGS = {"bottle": fs.bottle(0.65, -0.05, 0.4), "cup": fs.cup(0.65, -0.05), "charger": fs.charger(0.45, -0.05, 0.4)}
HAND = np.load(rp.ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy")
TCP = rp.load_config(rp.config_path(rp.ROOT, "real.yaml"))["arm"]["tcp_length"]


class Leader:
    """처음 만든 길을 따라가라고 답하는 가짜 모델."""

    def __init__(self, plan, cfg):
        q = [x for n in ("far", "front", "near") for x in plan.legs[n]]      # 시연처럼 끝까지 내려간다. 어디서 끊을지는 로봇 쪽이 정한다
        self.q = np.array(joint_path.even(q[0], q[1:], cfg["limits"], cfg["speed"], most=400))

    def ask(self, img, now, width):
        i = int(np.abs(self.q - now).max(1).argmin())
        return self.q[np.minimum(np.arange(i + 1, i + 51), len(self.q) - 1)], np.ones(50)


def station(monkeypatch, tmp_path, bodies, vla=False, nudge=None, label="bottle", **arm):
    """nudge(팔): 움직이는 동안 사람이 하는 일."""
    said = []
    monkeypatch.setattr(rp, "wait", lambda text, show=None: said.append(text) or "")
    monkeypatch.setattr(rp, "LOG", tmp_path / "log.jsonl")
    cfg = config(label)
    LINKS = cfg["limits"]["links"]
    w = fs.FakeWorld(cfg["start_joints"], LINKS, bodies, **arm)
    pose = lambda q: sp.camera_pose(q, LINKS, HAND, TCP)  # noqa: E731
    cam, eyes = fs.FakeCamera(w, pose, w.scene), fs.FakeEyes(w, pose, w.scene)
    st = rp.Station(w, cam, eyes, cfg, label, rp.MockStream(w), tmp_path / "rec", "vla" if vla else "test")
    monkeypatch.setattr(rp.rt.Watch, "__call__", lambda self: (nudge and nudge(w)) or self.why)
    spot, plan = st.measure()
    if vla:
        st.policy = Leader(plan, cfg)
    return st, w, spot, plan, said


@pytest.mark.parametrize("vla", [False, True])
@pytest.mark.parametrize("label", THINGS)
def test_picks_a_thing_that_was_moved_after_leaving_home(monkeypatch, tmp_path, label, vla):
    b, done = copy.deepcopy(THINGS[label]), []
    x, y = b.x - 0.02, b.y - 0.04

    def push(w):
        if not done and np.abs(w.joints() - START).max() > 0.1:
            done.append(1)
            b.x, b.y, b.yaw = b.x - 0.02, b.y - 0.04, b.yaw + 0.3
    st, w, spot, plan, _ = station(monkeypatch, tmp_path, [b], vla, push, label)
    tops = []
    lift, old = rp.side_pick.SideRun._check_held, None
    monkeypatch.setattr(rp.side_pick.SideRun, "_check_held", lambda self, e, why: (tops.append((e, w.scene()[0].up)), lift(self, e, why)) and None)
    assert st.once(spot, plan) == "" and done
    assert dict(tops)["lift_done"] == pytest.approx(st.cfg["side"]["lift"], abs=0.005)       # 정말로 들렸다
    assert math.hypot(b.x - x, b.y - y) < 0.006 and b.up == 0.0 and w.width() == 0.1
    assert np.abs(w.joints() - START).max() < 0.01


def test_bottle_taken_away_is_not_grabbed_at(monkeypatch, tmp_path):
    bodies = [fs.bottle(0.65, -0.05, 0.4)]

    def take(w):
        if bodies and np.abs(w.joints() - START).max() > 0.1:
            bodies.clear()
    st, w, spot, plan, _ = station(monkeypatch, tmp_path, bodies, True, take)
    assert st.once(spot, plan) == "" and w.grips == [] and np.abs(w.joints() - START).max() < 0.01


def test_a_hand_beside_the_bottle_keeps_the_robot_home(monkeypatch, tmp_path):
    hand = fs.Body("hand", 0.65, 0.09, 0.0, [("box", 0.04, 0.03, 0.0, 0.10, (150, 180, 230))])
    monkeypatch.setattr(fs.FakeEyes, "find", (lambda f: lambda self, img, whole=False: [s for s in f(self, img) if s.label != "hand"])(fs.FakeEyes.find))
    with pytest.raises(sp.NotYet, match="바로 옆에"):
        station(monkeypatch, tmp_path, [fs.bottle(0.65, -0.05, 0.4), hand])


@pytest.mark.parametrize("label", ["charger", "cup_lying"])
def test_unapproved_limits_never_reach_the_real_arm(label, monkeypatch):
    """AI가 제안한 낮은 높이 값은 사람이 승인하기 전에는 실제 팔로 가지 않는다. 카메라도 로봇도 연결하기 전에 끝난다."""
    load = rp.load_config

    def not_yet(*paths):
        c = load(*paths)
        if label in c.get("things", {}):
            c["things"][label]["approved"] = False
        return c
    monkeypatch.setattr(rp, "load_config", not_yet)
    monkeypatch.setattr(rp, "topic_camera", lambda: pytest.fail("거부하기 전에 연결했다"))
    monkeypatch.setattr(rp.rt, "connect", lambda *a: pytest.fail("거부하기 전에 연결했다"))
    for mode in ("--test", "--vla", None):
        monkeypatch.setattr(sys, "argv", ["record_pick.py", "--thing", label, *([mode] if mode else [])])
        with pytest.raises(SystemExit, match="승인"):
            rp.main()


def test_the_bottle_keeps_its_own_limits():
    old = rp.side_pick.merge(*FILES[:2])
    new = rp.top_pick.setup(*FILES, "bottle")
    # 병은 손끝을 병 가운데까지 넣는다 (side.yaml bottle의 only.side.back 0.0, 2026-12-27 사용자 결정). 그 한 값만 다르고 나머지는 같아야 한다
    assert new["side"]["back"] == 0.0
    assert {k: v for k, v in new["side"].items() if k != "back"} == {k: v for k, v in old["side"].items() if k != "back"}
    assert new["force"]["near"] == 40.0                          # 내려갈 때 8N 제한을 없앤다 (side.yaml bottle의 only.force, 2026-12-26 사용자 결정)
    assert {k: v for k, v in new["force"].items() if k != "near"} == {k: v for k, v in old["force"].items() if k != "near"}
    assert new["limits"] == old["limits"]
