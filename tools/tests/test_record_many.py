"""가는 길에 다시 재기(again.py), 막히면 돌아가기, 여러 물건을 놓은 녹화(record_pick.py --many). 가짜 팔과 만들어 낸 사진, 로봇을 움직이지 않는다."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_scene as fs  # noqa: E402
import record_pick as rp  # noqa: E402
from again import Again  # noqa: E402
from bedside_core.safety import body, joint_path  # noqa: E402
from bedside_vla.record import check_episode  # noqa: E402
from test_vla_scene import HAND, START, TCP, config, sp  # noqa: E402


def rig(monkeypatch, tmp_path, bodies, nudge=None, label="cup", many=False, **kw):
    cfg = config(label)
    links = cfg["limits"]["links"]
    w = fs.FakeWorld(cfg["start_joints"], links, bodies, **kw)
    pose = lambda q: sp.camera_pose(q, links, HAND, TCP)  # noqa: E731
    monkeypatch.setattr(rp, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(rp.rt.Watch, "__call__", lambda self: (nudge and nudge(w)) or self.why)
    st = rp.Station(w, fs.FakeCamera(w, pose, w.scene), fs.FakeEyes(w, pose, w.scene), cfg, label, rp.MockStream(w), tmp_path / "rec", "record" if many else "fetch", None, many)
    st.looks_again = True
    st.go = True
    return st, w


def once(did, far=0.15):
    """홈에서 far(rad)보다 떠났을 때 한 번만 did()를 한다."""
    done = []

    def nudge(w):
        if not done and np.abs(w.joints() - START).max() > far:
            done.append(1)
            did()
    return nudge


def room(run, cfg, post) -> float:
    """지나온 길에서 빈 손이 post에 가장 가까웠던 거리."""
    links, least = cfg["limits"]["links"], math.inf
    parts = np.concatenate([np.concatenate([body.skin(b, 0.015) for b in boxes]) for boxes in cfg["body"].values()])
    gone = [np.radians(q) for s in run.r.trace for q in s["path"]]              # 실제로 보낸 길
    for q in joint_path.split(gone[0], gone[1:], 0.05):
        p, r = joint_path.frame(q, links)
        least = min(least, float(body.distance(parts @ r.T + p, post).min()))
    return least


@pytest.mark.parametrize("dx,dy", [(-0.03, -0.09), (0.02, 0.10)])
def test_follows_a_cup_moved_on_the_way(monkeypatch, tmp_path, dx, dy):
    b = fs.cup(0.62, 0.0)
    st, w = rig(monkeypatch, tmp_path, [b], once(lambda: (setattr(b, "x", b.x + dx), setattr(b, "y", b.y + dy))))
    spot, plan = st.measure()
    said = []
    run = st.runner(spot, plan, watch=st.watch, say=said.append)
    assert run.pick() == "" and run.shifted, said
    assert any("옮겨졌어요" in t for t in said) and w.got and w.got[0] is b
    assert run.leave() == "" and np.abs(w.joints() - START).max() < 0.01
    assert math.hypot(b.x - 0.62 - dx, b.y - dy) < 0.012


@pytest.mark.parametrize("again", [True, False])
def test_goes_around_what_was_put_in_the_way(monkeypatch, tmp_path, again):
    """출발한 뒤 가는 길 바로 앞에 갑을 놓는다. 다시 보지 않으면 그 길로 부딪힌다 (시험이 진짜로 막는지)."""
    cup, box = fs.cup(0.62, 0.10), fs.tissue_box(0.45, -0.28)
    st, w = rig(monkeypatch, tmp_path, [cup, box], once(lambda: (setattr(box, "x", 0.60), setattr(box, "y", -0.03))))
    st.looks_again = again
    spot, plan = st.measure()
    said = []
    run = st.runner(spot, plan, watch=st.watch, say=said.append)
    why = run.pick()
    near = room(run, st.cfg, body.Post("갑", box.x, box.y, 0.060, 0.0, 0.113, 0.0585))
    if again:
        assert any("티슈" in t or "휴지" in t for t in said) and near > 0.010, (near, said, why)
        assert why == "" or isinstance(run.why, rp.side_pick.Miss)
        assert run.leave() == "" and np.abs(w.joints() - START).max() < 0.01
    else:
        assert near < 0.010


@pytest.mark.parametrize("cup,at", [((0.664, -0.090), (0.519, -0.076)), ((0.596, -0.155), (0.415, -0.177))])
def test_finds_another_way_from_where_it_stands(monkeypatch, tmp_path, cup, at):
    """가는 길 한가운데로 병이 옮겨졌지만 돌아갈 길은 있는 배치. 끝까지 가서 잡는다."""
    b, bottle = fs.cup(*cup), fs.bottle(0.60, 0.22, 0.0)
    st, w = rig(monkeypatch, tmp_path, [b, bottle], once(lambda: (setattr(bottle, "x", at[0]), setattr(bottle, "y", at[1]))))
    spot, plan = st.measure()
    said = []
    run = st.runner(spot, plan, watch=st.watch, say=said.append)
    why = run.pick()
    stands = body.Post("병", *at, 0.030, 0.0, 0.185, 0.030)
    old = [q for n in ("far", "front", "near") for q in plan.legs[n]]
    assert rp.side_pick.guard(old[0], old[1:], {**st.cfg, "others": [stands]}), "처음 길 그대로면 부딪히는 배치여야 한다"
    assert why == "" and w.got[0] is b, (why, said)
    assert room(run, st.cfg, stands) > 0.010
    assert run.leave() == "" and np.abs(w.joints() - START).max() < 0.01


def test_only_what_is_seen_is_changed(monkeypatch, tmp_path):
    cup, bottle = fs.cup(0.62, 0.0), fs.bottle(0.60, 0.20, 0.3)
    st, w = rig(monkeypatch, tmp_path, [cup, bottle])
    st.look()
    was, told = list(st.cfg["others"]), []
    see = Again(st, lambda *a: told.append(a))
    assert see.others(START, was, "cup") == (was, []) and not told
    hidden = body.Post("충전기", 0.30, 0.60, 0.035, 0.0, 0.02, 0.02)          # 화면 밖
    bottle.y = 0.10
    out, said = see.others(START, [*was, hidden], "cup")
    assert hidden in out and len(out) == len(was) + 1 and len(said) == 1 and told[0][0] == "bottle"
    assert abs(next(o for o in out if o.name == was[0].name).y - 0.10) < 0.012
    w.bodies.append(fs.charger(0.45, -0.12))
    out, said = see.others(START, was[:0] + out, "cup")
    assert any("새로 보여요" in t for t in said) and len(out) == len(was) + 2 - (0 if any(o is hidden for o in out) else 1)


@pytest.mark.parametrize("wish", ["free", "moved"])
def test_many_records_what_was_really_arranged(monkeypatch, tmp_path, wish):
    cup = fs.cup(0.62, 0.0)
    st, w = rig(monkeypatch, tmp_path, [cup, fs.bottle(0.55, 0.24, 0.2)], many=True, fast=8.0)
    spot, plan = st.measure()
    st.wish, st.arranged_as = wish, st.arranged_now(spot)
    assert st.arranged_as == "free"
    monkeypatch.setattr(check_episode, "__defaults__", (3.0,))                      # 가짜 사진을 그리는 것이 느리다. 끊김은 아래 시험이 따로 본다
    asked = []

    def wait(text, show=None):
        asked.append(text)
        assert "멈췄습니다" in text and not w.moving()
        cup.y -= 0.07
        return ""
    monkeypatch.setattr(rp, "wait", wait)
    assert st.once(spot, plan) == "" and len(asked) == (wish == "moved")
    d = st.rec.last
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert m["result"] == "success" and m["arranged"] == wish and m["object"] == "cup_many" and d.parent.name == "cup_many" and m["others"]
    assert check_episode(d) == [] and st.counts()[wish] == 1
    if wish == "moved":
        ev = {e["name"]: e["t"] for e in map(json.loads, (d / "events.jsonl").read_text(encoding="utf-8").splitlines())}
        assert not [f for f in map(json.loads, (d / "frames.jsonl").read_text(encoding="utf-8").splitlines()) if ev["pause"] + 0.1 < f["t"] < ev["resume"]]


def test_a_hand_left_beside_the_cup_keeps_the_arm_still(monkeypatch, tmp_path):
    cup = fs.cup(0.62, 0.0)
    st, w = rig(monkeypatch, tmp_path, [cup, fs.bottle(0.55, 0.24, 0.2)], many=True, fast=8.0)
    spot, plan = st.measure()
    st.wish, st.arranged_as, hand, asked = "moved", "free", fs.Body("", 0.62, -0.17, 0.0, [("box", 0.03, 0.03, 0.0, 0.10, (120, 150, 200))]), []

    def wait(text, show=None):
        asked.append(text)
        if len(asked) == 1:
            cup.y -= 0.06
            w.bodies.append(hand)
        else:
            w.bodies.remove(hand)
        return ""
    monkeypatch.setattr(rp, "wait", wait)
    assert st.once(spot, plan) == "" and len(asked) == 2 and "손이나 모르는 물건" in asked[1]


def test_a_real_break_in_the_video_is_still_a_problem(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "depth").mkdir()
    t = [*np.arange(0, 2, 0.1), *np.arange(12, 14, 0.1)]
    rows = lambda n, x: (tmp_path / n).write_text("".join(json.dumps(r) + "\n" for r in x))  # noqa: E731
    rows("frames.jsonl", [{"t": a, "i": i} for i, a in enumerate(t)])
    rows("states.jsonl", [{"t": a, "joint": [0] * 6} for a in t])
    rows("synced.jsonl", [{"i": i, "t": a, "joint": [0] * 6, "tcp": [0] * 6, "width": 100} for i, a in enumerate(t)])
    for i in range(len(t)):
        (tmp_path / "frames" / f"{i:06d}.jpg").touch()
        (tmp_path / "depth" / f"{i:06d}.png").touch()
    (tmp_path / "meta.json").write_text(json.dumps({"camera_clock": "capture"}))
    done = {"t": 13.0, "name": "close_done"}
    rows("events.jsonl", [done])
    assert any("끊김" in b for b in check_episode(tmp_path))
    rows("events.jsonl", [{"t": 2.0, "name": "pause"}, {"t": 11.9, "name": "resume"}, done])
    assert check_episode(tmp_path) == []
    rows("events.jsonl", [{"t": 5.0, "name": "pause"}, {"t": 6.0, "name": "resume"}, done])
    assert any("끊김" in b for b in check_episode(tmp_path))


def test_the_first_try_on_the_real_desk_stops_after_one(monkeypatch, tmp_path):
    """--many --test: 늘 있는 것을 알고 가며, 한 번 하고 끝난다. 학습에는 안 쓴다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.62, 0.0), fs.bottle(0.55, -0.24, 0.2)], many=True, fast=8.0)
    st.mode, st.go = "test", True
    monkeypatch.setattr(check_episode, "__defaults__", (3.0,))
    monkeypatch.setattr(rp, "wait", lambda text, *_: pytest.fail("물었다: " + text))
    assert st.many_loop(np.random.default_rng(0)) == 0
    assert json.loads((st.rec.last / "meta.json").read_text(encoding="utf-8"))["result"] == "test" and not st.spots
    assert np.abs(w.joints() - START).max() < 0.01


def test_it_moves_the_cup_by_itself_among_other_things(monkeypatch, tmp_path):
    """--many --auto: 컵만 다른 자리로 옮기며 되풀이한다. 병과 갑은 그 자리에 그대로 있다."""
    bottle, box = fs.bottle(0.48, 0.22, 0.2), fs.tissue_box(0.72, 0.16, 0.0)
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0), bottle, box], many=True, fast=20.0)
    monkeypatch.setattr(rp, "wait", lambda text, *_: pytest.fail("물었다: " + text))
    monkeypatch.setattr(rp, "check_episode", lambda d: [])
    monkeypatch.setattr(rp, "usable", lambda root: sorted(p.parent for p in Path(root).glob("*/meta.json")))
    st.c["auto"] = {**st.c["auto"], "wait_s": 0.02}
    st.cfg["give"] = {**st.cfg["give"], "tip_max": 1e9}            # 가짜 팔은 20배로 움직인다
    before, runs, runner = [(b.x, b.y) for b in (bottle, box)], [], st.runner
    monkeypatch.setattr(st, "runner", lambda *a, **k: runs.append(runner(*a, **k)) or runs[-1])
    assert st.auto(3, np.random.default_rng(0)) == 0
    xy = np.array(st.spots) / 1000
    assert len(xy) == 3 and min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[:i]) > 0.05, xy
    assert [(b.x, b.y) for b in (bottle, box)] == before and np.abs(w.joints() - START).max() < 0.01
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in st.root.glob("*/meta.json")]
    assert len(metas) == 3 and all(m["result"] == "success" and m["arranged"] in ("free", "blocked") and len(m["others"]) >= 2 for m in metas)
    for r in runs:                                                # 든 컵을 옮기는 길까지 통틀어 다른 물건과 떨어져 간다
        assert room(r, st.cfg, body.Post("병", *before[0], 0.030, 0.2, 0.185, 0.030)) > 0.008
        assert room(r, st.cfg, body.Post("갑", *before[1], 0.0605, 0.0, 0.113, 0.0585)) > 0.008


def test_by_itself_goes_with_only_the_cup_and_keeps_looking_when_it_cannot(monkeypatch, tmp_path):
    """2026-12-30 사용자: 부딪히는 것 말고는 막지 않는다. 컵만 있어도 가고, 안 보이면 보일 때까지 본다."""
    cup = fs.cup(0.60, 0.0)
    st, w = rig(monkeypatch, tmp_path, [cup], many=True)
    st.c["auto"] = {**st.c["auto"], "wait_s": 0.0, "looks": 1}
    monkeypatch.setattr(st, "once", lambda *a: "시험 끝")
    assert st.auto(3, np.random.default_rng(0)) == 1 and st.wish == "free"
    w.bodies.remove(cup)
    monkeypatch.setattr(st, "once", lambda *a: pytest.fail("출발했다"))
    seen = []
    monkeypatch.setattr(st, "_note", lambda step, why: seen.append(why))
    monkeypatch.setattr(st, "_pause", lambda rest=None, n=iter(["", "", "", "카메라 창에서 키를 눌렀어요"]): next(n))
    assert st.auto(3, np.random.default_rng(0)) == 0 and len(seen) == 1 and "안 보여요" in seen[0]


def test_after_being_blocked_it_warns_and_looks_again_before_going(monkeypatch, tmp_path, capsys):
    """사람이 물건을 바꾸는 중일 수 있다 (2026-12-30). 카메라 고장은 되풀이하지 않는다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0)], many=True)
    st.cfg["go_wait_s"], did, rests = 5, [], []
    s = sp.Spot(0.6, 0.0, 0.07, 0.0, 0.094, 0.0)
    answers = iter([sp.NotYet("손"), sp.NotYet("손"), s, sp.NotYet("손"), s, s])

    def following(rng):
        a = next(answers)
        did.append("본다")
        if isinstance(a, Exception):
            raise a
        return a, None, a
    monkeypatch.setattr(st, "_next", following)
    monkeypatch.setattr(st, "_note", lambda *a: None)
    monkeypatch.setattr(st, "arranged_now", lambda spot: "free")
    monkeypatch.setattr(st, "_pause", lambda rest=None: rests.append(rest) or "")
    monkeypatch.setattr(st, "once", lambda *a: did.append("간다") or "시험 끝")
    assert st.auto(3) == 1 and did == ["본다"] * 6 + ["간다"] and rests == [None, None, None, 5, None, 5]
    assert capsys.readouterr().out.count("손을 빼 주세요") == 2

    def broken(rng):
        raise RuntimeError("카메라가 끊겼어요")
    monkeypatch.setattr(st, "_next", broken)
    assert st.auto(3) == 1


def test_a_cup_measured_too_short_is_still_a_cup():
    """번들거리는 컵이 49mm로 재져 멈췄다 (실물 2026-12-30 11:27). 알아보기만 하면 된다."""
    from bedside_perception import objects
    load = lambda: rp.load_config(rp.config_path(rp.ROOT, "perception.yaml"))["objects"]
    h, plane = np.full(500, 0.049), np.zeros(3)
    old, new = load(), load()
    rp.any_size(new)
    with pytest.raises(objects.NotGraspable, match="49mm"):
        objects._round_top("cup", h, plane, old, old["sizes"]["cup"], None)
    for label, size in (("cup", new["sizes"]["cup"]), ("bottle", new["sizes"]["bottle"]["standing"])):
        for what in ("length", "width", "height"):
            objects._check(label, what, 0.049, size[what])
    assert "lying" not in new["sizes"]["cup"] and new["sizes"]["cup"]["true_height"] == 0.094


def test_a_bottle_missed_in_one_photo_is_still_the_bottle_but_a_hand_is_not():
    """뚜껑 연 병을 30장 가운데 9장에서만 알아봤다 (실물 2026-12-30). 가린 손은 병으로 치지 않는다."""
    from eyes import Seen
    c = rp.load_config(rp.config_path(rp.ROOT, "side.yaml"))["record"]
    st = NS(c=c, sure=[], label="cup")
    look = lambda every, d, pose=np.eye(4): rp.Station._still(st, every, d, pose)
    d, m = np.full((60, 60), 0.8), np.zeros((60, 60), bool)
    m[10:50, 20:40] = True
    d[m] = 0.6
    bottle, cup = Seen("bottle", 0.8, [20, 10, 40, 50], m), Seen("cup", 0.9, [0, 0, 9, 9], np.zeros((60, 60), bool))
    assert look([bottle, cup], d) == [bottle, cup]
    for _ in range(3):
        got = look([cup], d)
        assert [f.label for f in got] == ["cup", "bottle"] and (np.asarray(got[1].mask) == m).all()
    hand = d.copy()
    hand[10:18, 20:40] = 0.45
    assert not np.asarray(look([cup], hand)[1].mask)[10:18].any()                # 손이 가린 데는 모르는 것이다
    assert len(look([], d)) == 1                                                 # 잡을 물건은 기억으로 때우지 않는다
    assert len(look([cup], d, np.eye(4) * 1.1)) == 1                             # 카메라가 움직였다
    look([bottle], d)
    assert len(look([cup], np.full((60, 60), 0.8))) == 1 and not st.sure         # 치웠다


def test_an_unknown_thing_does_not_stop_the_arm_but_is_gone_around(monkeypatch, tmp_path):
    """2026-12-30 사용자: 녹화(--many)에서는 컵 옆에 모르는 것이 있어도 막지 않는다. 대신 피해 간다."""
    odd = fs.Body("", 0.62, 0.20, 0.0, [("box", 0.03, 0.03, 0.0, 0.12, (120, 150, 200))])
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0), odd], many=True)
    spot, plan = st.measure()
    x, y = (np.array([getattr(o, k) for o in st.lumps]) for k in "xy")
    assert np.hypot(x - 0.62, y - 0.20).max() < 0.05 and 0.10 < max(o.top for o in st.lumps) < 0.14 and st.lumps[0] in st.cfg["others"]
    real = body.Post("진짜", 0.62, 0.20, 0.03, 0.0, 0.12)
    assert side_gap(st, plan, real) > 0.005 and st.arranged_now(spot)
    st.goes = False
    with pytest.raises(sp.NotYet, match="손이나 다른 물건"):          # 다른 프로그램에서는 전처럼 막는다
        st.look()


def side_gap(st, plan, post) -> float:
    parts = np.concatenate([np.concatenate([body.skin(b, 0.015) for b in boxes]) for boxes in st.cfg["body"].values()])
    every = [q for leg in ("far", "front", "near", "up") for q in plan.legs[leg]]
    return min(float(body.distance(parts @ r.T + p, post).min()) for p, r in (joint_path.frame(q, st.links) for q in every))


def test_it_only_puts_the_cup_where_it_can_pick_it_up_again(monkeypatch, tmp_path):
    """병 옆에 놓고는 손가락과 병이 20mm라며 스스로 막혔다 (실물 2026-12-30 11:58). 놓을 때도 집을 때의 여유로 본다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0), fs.bottle(0.62, 0.17, 0.0)], many=True)
    at, plan, goal = st._next(np.random.default_rng(0))
    side = st.cfg["side"]
    st.kind.plan(goal, st.thing, {**st.cfg, "side": {**side, "space": side["space"] + side["spare"]}})      # 홈에서 집으러 갈 때와 같은 검사
    monkeypatch.setattr(st, "_placed_again", lambda slow: lambda g: False)
    assert st._next(np.random.default_rng(0))[2]                       # 넉넉한 데가 없으면 나머지에서 고른다


def test_goes_when_the_way_is_clear_even_if_it_is_not_roomy(monkeypatch, tmp_path):
    """틈 19~20mm인데 여유 5mm가 모자라 출발하지 않았다 (실물 2026-12-30 11:58). 녹화에서는 10mm까지 간다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0), fs.bottle(0.62, 0.17, 0.0)], many=True)
    real, asked, tight = st.kind.plan, [], [True]

    def plan(s, thing, cfg, **kw):
        asked.append(round(cfg["side"]["space"], 4))
        if asked[-1] > 0.010 or not tight[0]:
            raise rp.side_pick.NoWay("가는 길에 병이 있어요")
        return real(s, thing, cfg, **kw)
    monkeypatch.setattr(st, "kind", NS(plan=plan))
    s = sp.Spot(0.6, 0.0, 0.07, 0.0, 0.094, 0.0)
    assert st.measure(spot=s)[1] and asked == [0.015, 0.01]
    tight[0] = False
    with pytest.raises(rp.side_pick.NoWay):                             # 10mm도 안 되면 가지 않는다
        st.measure(spot=s)


def test_the_talking_program_remembers_but_still_stops_for_a_hand(monkeypatch, tmp_path):
    """통합 프로그램(many가 아님): 한 번 알아본 병을 놓쳐도 출발하지만, 모르는 것은 전처럼 막는다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0), fs.bottle(0.62, 0.17, 0.0)])
    find, missed = st.eyes.find, []
    monkeypatch.setattr(st.eyes, "find", lambda img, **k: [f for f in find(img, **k) if not (missed and f.label == "bottle")])
    st.look()
    missed.append(1)
    with pytest.raises(sp.NotYet, match="손이나 다른 물건"):
        st.look()
    missed.clear()
    st.remembers = True
    st.look()
    missed.append(1)
    st.look()
    assert any(o.name == st.names["bottle"] for o in st.cfg["others"])
    w.bodies.append(fs.Body("", 0.62, -0.17, 0.0, [("box", 0.03, 0.03, 0.0, 0.10, (120, 150, 200))]))
    with pytest.raises(sp.NotYet, match="손이나 다른 물건"):
        st.look()


def test_a_box_that_is_recognised_but_measured_wrong_is_gone_around(monkeypatch, tmp_path):
    """갑이 65mm로 재졌다며 멈췄다 (실물 2026-12-30 12:15). 알아봤으면 가되, 작게 잰 크기로 피하지 않고 보이는 겉면 전체를 피한다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0), fs.bottle(0.64, 0.20, 0.0)], many=True)
    real = sp.table_of

    def wrong(found, *a):
        if any(f.label == "bottle" for f in found):
            raise sp.NotYet("옆에 있는 병을 못 쟀어요 (긴 쪽이 65mm로 재졌어요)")
        return real(found, *a)
    monkeypatch.setattr(sp, "table_of", wrong)
    spot, plan = st.measure()
    x, y = (np.array([getattr(o, k) for o in st.rough]) for k in "xy")
    assert len(st.rough) and np.hypot(x - 0.64, y - 0.20).max() < 0.06 and max(o.top for o in st.rough) > 0.17
    assert all(o in st.cfg["others"] for o in st.rough) and st.arranged_now(spot)


def test_nothing_is_put_on_a_plate(monkeypatch, tmp_path):
    """접시는 깊이로는 책상과 구분이 안 돼, 그 위에 놓은 컵이 넘어졌다 (실물 2026-12-30). 색으로 보고 피한다."""
    plate = fs.Body("", 0.62, 0.08, 0.0, [("box", 0.07, 0.07, 0.0, 0.012, (235, 235, 235))])
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.55, -0.12), plate], many=True)
    spot = st.look()
    assert len(st.low) and not st.lumps                                           # 솟은 것으로는 안 보인다
    r = st.thing["widest"]
    off = lambda g: max(abs(g.x - 0.62), abs(g.y - 0.08)) - 0.07  # noqa: E731
    some = st.goals(spot, np.random.default_rng(0))
    assert len(some) > 20 and min(off(g) for g in some) > r - 0.005
    st.low = np.empty((0, 2))
    assert min(off(g) for g in st.goals(spot, np.random.default_rng(0))) < 0      # 이 검사가 없으면 접시 위도 고른다
    w.bodies.remove(plate)
    st.look()
    assert not len(st.low)                                                        # 빈 책상


def test_a_near_thing_is_not_refused_by_the_distance_table(monkeypatch, tmp_path):
    """로봇에서 멀리 3cm 옮겨 주세요 (실물 2026-12-30 13:25). 녹화에서는 거리로 거절하지 않고, 길이 있으면 간다."""
    st, w = rig(monkeypatch, tmp_path, [fs.cup(0.60, 0.0)], many=True)
    st.cfg["side"]["area"] = {"r": [0.70, 0.80], "y": 0.34}
    assert st.measure()
    st.goes = False
    with pytest.raises(sp.NotYet, match="멀리"):
        st.measure()


def test_a_shaky_or_unclear_measurement_does_not_refuse_while_recording():
    """몇 mm 흔들리거나 병 방향이 애매해도 녹화에서는 간다 (2026-12-30 사용자). 튄 것은 빼고 쓴다."""
    s = [rp.side_pick.Spot(0.60 + 0.003 * (i % 3), 0.0, 0.1, 0.0, 0.19, 0.0) for i in range(27)] + [rp.side_pick.Spot(0.70, 0.1, 0.1, 0.0, 0.19, 0.0)] * 3
    with pytest.raises(sp.NotYet):
        sp.steady(s, 0.004)
    got = sp.steady(sp.typical(s, 10), np.inf)
    assert abs(got.x - 0.603) < 0.002 and abs(got.y) < 1e-6
