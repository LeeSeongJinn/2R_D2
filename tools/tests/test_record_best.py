"""새로 녹화하기: 가장 짧은 길, 놓을 자리 안내, 카메라 크기, 휴지 녹화 (record_pick.py --many, record_tissue.py). 가짜 팔과 만들어 낸 사진, 로봇을 움직이지 않는다."""
import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_scene as fs  # noqa: E402
import record_pick as rp  # noqa: E402
import record_tissue as rt  # noqa: E402
from bedside_core.safety import body, joint_path  # noqa: E402
from bedside_robot import side_pick as sd  # noqa: E402
from bedside_vla.record import check_episode  # noqa: E402
from integrated.table import desk  # noqa: E402
from test_vla_scene import HAND, TCP, config, sp  # noqa: E402

ROOT = rp.ROOT
ACT = rp.load_config(rp.config_path(ROOT, "act.yaml"))


def at(cfg, label, x, y, yaw=0.0):
    th, top = cfg["things"][label], {"cup": 0.088}.get(label, 0.185)
    return sd.Spot(x, y, sd.grip_z(-0.005, top, th), yaw, top, -0.005), th


def short(cfg):
    return {**cfg, "side": {**cfg["side"], "shortest": True}}


@pytest.mark.parametrize("xy,other", [((0.55, 0.05), None), ((0.62, -0.10), None), ((0.62, 0.05), (0.47, -0.09)), ((0.66, 0.0), (0.50, 0.0))])
def test_the_cup_is_reached_by_the_shortest_way(xy, other):
    cfg = config("cup")
    cfg["others"] = [body.Post("병", *other, 0.045, 0.0, 0.185, round=True)] if other else []
    s, th = at(cfg, "cup", *xy)
    best, first = sd.plan(s, th, short(cfg)), sd.plan(s, th, cfg)
    every = [p for w in sd.ways(s, cfg["side"], None, True) if (p := sd._paths(s, *w, cfg)) and not sd._why_not(p, sd.post_of(s, th), cfg)]
    assert not sd._why_not(best, sd.post_of(s, th), cfg)                       # 안전 검사는 그대로 통과한 길이다
    assert sd.length(best) <= min(map(sd.length, [first, *every])) + 1e-9


@pytest.mark.parametrize("yaw", [0.0, 0.5])
def test_a_square_bottle_is_still_held_squarely(yaw):
    cfg = config("bottle")
    s, th = at(cfg, "bottle", 0.60, -0.02, yaw)
    off = lambda p: abs((s.yaw - math.atan2(s.y, s.x) - p.turn + math.pi / 4) % (math.pi / 2) - math.pi / 4)  # noqa: E731
    best, first = sd.plan(s, th, short(cfg)), sd.plan(s, th, cfg)
    assert off(best) <= off(first) + 1e-6 and sd.length(best) <= sd.length(first) + 1e-9


def test_a_small_picture_is_refused():
    c = {"image": [848, 480]}
    cam = lambda w, h: NS(read=lambda: (np.zeros((h, w, 3), np.uint8), None, 0.0))  # noqa: E731
    rp.right_camera(cam(848, 480), c)
    with pytest.raises(SystemExit, match="640x480.*USB3"):
        rp.right_camera(cam(640, 480), c)


def station(monkeypatch, tmp_path, label, bodies, fixed=()):
    cfg = config(label)
    links = cfg["limits"]["links"]
    w = fs.FakeWorld(cfg["start_joints"], links, bodies)
    pose = lambda q: sp.camera_pose(q, links, HAND, TCP)  # noqa: E731
    st = rp.Station(w, fs.FakeCamera(w, pose, w.scene), fs.FakeEyes(w, pose, w.scene), cfg, label, rp.MockStream(w), tmp_path / "rec", "record", None, True)
    st.fixed = [*st.fixed, *fixed]
    return st


@pytest.mark.parametrize("label", ["cup", "bottle_open"])
def test_asks_for_places_that_can_be_reached(monkeypatch, tmp_path, label):
    st = station(monkeypatch, tmp_path, label, [fs.cup(0.6, 0.0)], desk())
    m, half = st.c["many"], st.thing.get("widest", st.thing["half"])
    for seed in range(3):
        x, y = st.place(np.random.default_rng(seed))
        assert m["x"][0] <= x <= m["x"][1] and m["y"][0] <= y <= m["y"][1]
        assert min(body.distance(np.array([[x, y, 0.02]]), o)[0] for o in desk()) > half + m["apart"] - 1e-9
        s, th = at(st.cfg, label, x, y)
        assert sd.plan(s, th, {**st.cfg, "others": st.fixed})
        st.spots.append([x * 1000, y * 1000])
    assert min(math.dist(a, b) for i, a in enumerate(st.spots) for b in st.spots[:i]) > 80      # 자리가 서로 다르다


def test_what_is_written_is_what_training_expects(monkeypatch, tmp_path):
    things = yaml.safe_load((ROOT / "tools/config/act.yaml").read_text(encoding="utf-8"))["many"]["things"]
    for label in ("cup", "bottle_open"):
        st = station(monkeypatch, tmp_path, label, [fs.cup(0.6, 0.0)])
        assert things[st.root.name]["task"] == st.said_as() and Path(things[st.root.name]["raw"]).name == st.root.name
    assert things["tissue_many"]["task"] == ACT["smolvla"]["task"]


def tissue(monkeypatch, tmp_path, others=(), fast=8.0, slip="", at=(0.45, 0.0), mode="record"):
    act, cup = copy.deepcopy(ACT), config("cup")
    act["aim"]["frames"] = 1                                  # 가짜 사진은 만드는 데 오래 걸린다
    for c in (act, cup):
        for v in (c["speed"], c["speed"]["low"]):
            v["tip_max"] = 1e9
    links = act["limits"]["links"]
    x, y = at
    bodies = [fs.tissue_box(x, y, 0.2), fs.Body("tissue", x, y, 0.9, [("box", 0.006, 0.035, 0.0, 0.040, (255, 255, 255))], up=0.118), *others]
    w = fs.FakeWorld(act["start_joints"], links, bodies, fast=fast, slip=slip)
    pose = lambda q: sp.camera_pose(q, links, HAND, TCP)  # noqa: E731
    cam = fs.FakeCamera(w, pose, w.scene)
    eyes = fs.FakeEyes(w, pose, lambda: [b for b in w.scene() if b.label not in ("tissue", "arm", "")])
    monkeypatch.setattr(rp, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(rp.rt.Watch, "__call__", lambda self: self.why)
    monkeypatch.setattr(check_episode, "__defaults__", (3.0,))
    st = rt.Station(w, cam, eyes, act, cup, rp.MockStream(w), tmp_path / "rec", mode, rt.rt.box_finder(cam, act), rt.rt.aimer(cam, act))
    st.show = lambda: None
    return st, w


def meta(st) -> dict:
    return json.loads((st.rec.last / "meta.json").read_text(encoding="utf-8"))


def test_a_tissue_is_pulled_and_recorded(monkeypatch, tmp_path):
    st, w = tissue(monkeypatch, tmp_path, [fs.cup(0.62, -0.18)])
    said = iter(["", "q"])                                    # 갑을 놓고 손을 뗐다, 끝
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    asked = []
    monkeypatch.setattr(rp, "wait", lambda text, show=None: asked.append(text) or next(said))
    assert st.loop(np.random.default_rng(0)) == 0, asked
    m, d = meta(st), st.rec.last
    assert m["result"] == "success" and m["object"] == d.parent.name == "tissue_many" and m["task"] == ACT["smolvla"]["task"]
    assert check_episode(d) == [] and len(m["others"]) == 1 + len(st.fixed) and math.dist(m["xy"], (450, 0)) < 15
    assert rt.rt.at_home(w, st.act) and w.width() > 0.09 and "[1/50]" in asked[1]
    rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["grip_cmd"] == "close" and rows[-1]["tcp"][2] > 350            # 들어 올린 데까지 담긴다
    tip = np.array([r["tcp"][:3] for r in rows if r["grip_cmd"] != "close"])
    gone, straight = np.linalg.norm(np.diff(tip, axis=0), axis=1).sum(), np.linalg.norm(tip[-1] - tip[0])
    assert gone < 1.35 * straight, (gone, straight)                                # 돌아가지 않는다


def test_the_fast_tissue_run_splits_at_the_low_zone(monkeypatch, tmp_path):
    """24cm를 지나는 길은 나눠 가고, 낮은 쪽은 낮은 곳의 속도와 힘 한계 그대로 간다 (2026-12-30 사용자: 최대 속도로)."""
    st, w = tissue(monkeypatch, tmp_path)
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    said = iter(["", "q"])
    monkeypatch.setattr(rp, "wait", lambda text, show=None: next(said))
    runs, was = [], rt.Pull.run
    monkeypatch.setattr(rt.Pull, "run", lambda self: runs.append(self) or was(self))
    assert st.loop(np.random.default_rng(0)) == 0 and meta(st)["result"] == "success"
    c, links = st.act, st.act["limits"]["links"]
    trace = runs[0].r.trace
    assert len(trace) >= 6
    crossing = 0
    for seg in trace:
        z = [rt.joint_path.pose(np.radians(q), links)[0][2] for q in seg["path"]]
        crossing += min(z) < c["speed"]["low"]["below"] - 0.01 and max(z) > c["speed"]["low"]["below"] + 0.02
        if min(z) < c["speed"]["low"]["below"] - 0.01:
            assert seg["limit"][2] == c["speed"]["low"]["tip_max"]
            assert seg["limit"][0] == (c["force"]["down"] if z[-1] < z[0] else c["force"]["travel"])
    assert crossing == 0


def test_an_empty_hand_goes_home_open(monkeypatch, tmp_path):
    st, w = tissue(monkeypatch, tmp_path, slip="empty", fast=30.0)
    monkeypatch.setattr(rp, "wait", lambda *a, **k: "")
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    assert st.once(*st.look_once()) == "" and st.why == ""                           # 놓쳤다고 단정하지 않고 표시만 남긴다
    assert meta(st)["result"] == "success" and meta(st)["unsure"] and rt.rt.at_home(w, st.act) and w.width() > 0.09


def test_a_thin_tissue_is_pulled_though_the_width_says_empty(monkeypatch, tmp_path):
    """한 겹짜리 휴지를 물고도 폭이 0.7mm로 재져 빈손이라고 멈췄다 (실물 2026-12-30 16:17, 16:19)."""
    st, w = tissue(monkeypatch, tmp_path, fast=30.0)
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    real = w.width
    monkeypatch.setattr(w, "width", lambda: real() if real() > 0.05 else 0.0007)
    paper, shut = next(b for b in w.bodies if b.label == "tissue"), w.close_gripper

    def pull():                                               # 뽑힌 휴지는 갑 위로 나와 있던 것보다 길게 늘어진다
        shut()
        paper.parts = [("box", 0.006, 0.060, -0.090, 0.040, (255, 255, 255))]
    monkeypatch.setattr(w, "close_gripper", pull)
    assert st.once(*st.look_once()) == "" and st.why == ""
    assert meta(st)["result"] == "success" and not meta(st)["unsure"] and w.width() > 0.09


def test_does_not_start_beside_a_hand_or_without_a_box(monkeypatch, tmp_path):
    hand = fs.Body("", 0.45, -0.16, 0.0, [("box", 0.03, 0.03, 0.0, 0.10, (120, 150, 200))])
    st, w = tissue(monkeypatch, tmp_path, [hand])
    st.find()                                                 # 막지 않고 피해 갈 것에 넣는다 (2026-12-30 사용자)
    assert st.lumps and st.lumps[0] in st.cfg["others"]
    w.bodies.remove(hand)
    st.look_once()
    w.bodies.clear()
    with pytest.raises(sp.NotYet, match="안 보여요"):
        st.look_once()


def test_does_not_start_when_something_tall_is_in_the_way(monkeypatch, tmp_path):
    st, w = tissue(monkeypatch, tmp_path, at=(0.50, 0.0))
    xy = st.find()
    st.cfg["others"] = [body.Post("꽃병", 0.36, 0.0, 0.04, 0.0, 0.45, round=True)]
    with pytest.raises(sd.NoWay, match="꽃병"):
        st.path_to(xy)


def test_asks_for_box_places_that_can_be_reached(monkeypatch, tmp_path):
    st, _ = tissue(monkeypatch, tmp_path)
    st.fixed = [*st.fixed, *desk()]
    for seed in range(4):
        xy = st.place(np.random.default_rng(seed))
        assert st.reaches(xy)
        st.spots.append([xy[0] * 1000, xy[1] * 1000])
    assert len({tuple(np.round(s, -1)) for s in st.spots}) == 4


def test_recording_goes_faster_with_the_same_stop_limits():
    cfg = config("cup")
    was = copy.deepcopy(cfg)
    rp.quicker(cfg)
    assert cfg["speed"]["tip"] > was["speed"]["tip"] and cfg["speed"]["low"]["tip"] > was["speed"]["low"]["tip"]
    for a, b in ((cfg["speed"], was["speed"]), (cfg["speed"]["low"], was["speed"]["low"])):
        assert a["tip_max"] == b["tip_max"] and 1.05 * a["tip"] < b["tip_max"]
    assert cfg["speed"]["low"]["below"] == was["speed"]["low"]["below"] and cfg["force"] == was["force"] and cfg["speed"]["slow"] == was["speed"]["slow"]


@pytest.mark.parametrize("fast", [False, True])
def test_the_high_part_of_the_way_is_gone_apart(fast):
    """지나는 자리는 같고, 낮은 곳의 한계는 낮은 곳에 그대로 쓴다."""
    cfg = config("cup")
    if fast:
        rp.quicker(cfg)
    s, th = at(cfg, "cup", 0.60, 0.0)
    w = fs.FakeWorld(cfg["start_joints"], cfg["limits"]["links"], [fs.cup(0.60, 0.0)], fast=200)
    for v in (cfg["speed"], cfg["speed"]["low"]):
        v["tip_max"], v["real"] = 1e9, v["tip_max"]              # 가짜 팔은 200배로 움직인다
    run = sd.SideRun(cfg, w, sd.plan(s, th, cfg), s, th)
    assert run.pick() == "" and run.leave() == ""
    gone = [np.radians(np.array(t["path"])) for t in run.r.trace]
    assert all(np.abs(a[-1] - b[0]).max() < 0.002 for a, b in zip(gone, gone[1:])) and np.abs(w.joints() - cfg["start_joints"]).max() < 0.01
    lows = [min(joint_path.pose(q, cfg["limits"]["links"])[0][2] for q in g) for g in gone]
    assert (len(gone) > 8) == fast and sum(z >= 0.24 for z in lows) >= (4 if fast else 1)


def test_the_tissue_trial_asks_nothing(monkeypatch, tmp_path):
    st, w = tissue(monkeypatch, tmp_path, fast=30.0, mode="test")
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    monkeypatch.setattr(rp, "wait", lambda text, *_: pytest.fail("물었다: " + text))
    assert st.loop(np.random.default_rng(0)) == 0 and meta(st)["result"] == "test" and not st.spots
    assert rt.rt.at_home(w, st.act) and w.width() > 0.09


@pytest.mark.parametrize("bgr,kept", [((190, 175, 170), False), ((135, 145, 160), True), ((40, 40, 40), True), ((90, 130, 30), True)])
def test_the_tissue_itself_is_not_an_unknown_thing_but_a_hand_is(monkeypatch, tmp_path, bgr, kept):
    """실물 2026-12-30: 높이 솟은 휴지를 모르는 물건으로 보고 멈췄다. 차례로 휴지, 손, 검은 옷, 초록 옷의 색."""
    st, w = tissue(monkeypatch, tmp_path, [fs.Body("", 0.45, -0.12, 0.0, [("box", 0.03, 0.03, 0.0, 0.16, bgr)])])
    st.find()
    assert any(math.hypot(o.x - 0.45, o.y + 0.12) < 0.05 for o in st.lumps) == kept


def test_it_waits_for_a_hand_to_leave(monkeypatch, tmp_path):
    hand = fs.Body("", 0.45, -0.12, 0.0, [("box", 0.03, 0.03, 0.0, 0.16, (135, 145, 160))])
    st, w = tissue(monkeypatch, tmp_path, [hand], fast=30.0, mode="test")
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    seen, was = [], st.look_once

    def look():
        seen.append(1)
        if len(seen) == 3:
            w.bodies.remove(hand)
        return was()
    monkeypatch.setattr(st, "look_once", look)
    assert st.loop(np.random.default_rng(0)) == 0 and len(seen) == 3 and meta(st)["result"] == "test"


@pytest.mark.parametrize("xy", [(0.57, 0.0), (0.56, 0.12), (0.46, 0.28), (0.42, -0.28)])
def test_a_far_box_is_reached_by_stopping_short_of_it(monkeypatch, tmp_path, xy):
    """갑 바로 위 34cm까지는 닿지 않는 자리: 앞에 서서 재고 낮게 뻗어 뽑는다 (2026-12-30 사용자: 먼 자리도 되게)."""
    st, w = tissue(monkeypatch, tmp_path, at=xy, fast=30.0)
    monkeypatch.setitem(rt.HAND, "catch_s", 0.05)
    assert st.once(*st.look_once()) == "" and st.why == ""
    m = meta(st)
    assert m["result"] == "success" and not m["unsure"] and rt.rt.at_home(w, st.act)
    assert math.hypot(m["aim"][0] - xy[0], m["aim"][1] - xy[1]) < 0.06
