"""tools/act/pour_record.py: 붓기를 자리를 바꿔 가며 녹화한다. 가짜 팔과 만들어 낸 그림만 쓴다."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import pour_record as pr  # noqa: E402


def metas(root):
    return [json.loads((d / "meta.json").read_text()) for d in sorted(root.glob("*"))]


def test_two_pours_are_saved_whole_and_the_place_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(pr.rp, "check_episode", lambda d: [])                # 가짜 팔은 너무 빨라 사진이 적다
    job, w = pr.mock(False, tmp_path / "pour")
    assert job.auto(2, np.random.default_rng(0)) == 0
    a, b = metas(tmp_path / "pour")
    assert a["result"] == b["result"] == "success" and a["task"] == job.c["task"] and a["object"] == "pour" and a["force_n"] == 40
    moved = [np.hypot(*np.subtract(a[k], b[k])) for k in ("xy", "cup_xy")]
    assert min(moved) > 25                                    # 병도 컵도 (2026-12-28 사용자)
    names = [json.loads(x)["name"] for x in (sorted((tmp_path / "pour").glob("*"))[0] / "events.jsonl").read_text().splitlines()]
    steps = [n for n in names if n in ("close_done", "pour_tilt", "pour_upright", "pour_done", "open")]
    assert steps == ["close_done", "pour_tilt", "pour_upright", "pour_done", "open"]      # 제자리에 놓는 것까지 들어 있고, 옮기는 것은 없다
    assert pr.rt.at_home(w, job.st.cfg)


def test_the_cup_can_be_moved_too(tmp_path):
    job, w = pr.mock(False, tmp_path / "pour", bottle=(0.54, 0.12, 0.58), cup=(0.62, -0.01))
    before = w.bodies[1].x, w.bodies[1].y
    assert job.shift(job.cup, np.random.default_rng(1)) == ("", "")
    cup, bottle = w.bodies[1], w.bodies[0]
    assert np.hypot(cup.x - before[0], cup.y - before[1]) > 0.03
    lo, hi = job.c["gap"]
    assert lo - 0.01 < np.hypot(cup.x - bottle.x, cup.y - bottle.y) < hi + 0.01 and pr.rt.at_home(w, job.st.cfg)


def test_a_nudged_cup_spoils_the_recording(tmp_path, monkeypatch):
    job, w = pr.mock(False, tmp_path / "pour")
    once = job.trial.once

    def push():
        got = once()
        w.bodies[1].x += 0.03
        return got
    monkeypatch.setattr(job.trial, "once", push)
    monkeypatch.setitem(job.st.c["auto"], "misses", 1)
    assert job.auto(1) == 1 and job.st.spots == []
    m = metas(tmp_path / "pour")[0]
    assert m["result"] == "fail" and "옮겨졌어요" in m["why"]


def test_a_stop_while_pouring_saves_a_failure_and_stands_still(tmp_path, monkeypatch):
    job, w = pr.mock(False, tmp_path / "pour")
    event = job.st.rec.event
    monkeypatch.setattr(job.st.rec, "event", lambda name, **kw: (event(name, **kw), setattr(job.st.watch, "why", "사람이 멈춤") if name == "pour_upright" else None))
    assert job.auto(1) == 2 and job.where == "붓기" and w.width() < 0.09
    assert metas(tmp_path / "pour")[0]["result"] == "fail" and job.st.rec.dir is None


def test_a_cup_behind_the_bottle_is_moved_after_the_bottle(tmp_path):
    """병이 길을 막아 컵을 집을 수 없는 배치 (무작위 11곳 가운데 3곳이 이랬다). 병을 옮긴 뒤 컵을 다시 해 본다."""
    job, w = pr.mock(False, tmp_path / "pour", bottle=(0.60, -0.14, 1.52), cup=(0.55, 0.0))
    job.turn, tried, shift = 1, [], job.shift

    def note(st, rng, then=None):
        got = shift(st, rng)
        tried.append((st is job.cup, got))
        return got
    job.shift = note
    assert job.shuffle(np.random.default_rng(0)) == ("", "")
    assert [cup for cup, _ in tried] == [True, False, True] and tried[0][1][1] and tried[1][1] == ("", "")
    assert np.hypot(w.bodies[0].x - 0.60, w.bodies[0].y + 0.14) > 0.03 and job.turn == 0


def test_a_place_where_it_cannot_pour_is_changed_without_a_person(tmp_path, monkeypatch):
    monkeypatch.setattr(pr.rp, "check_episode", lambda d: [])
    job, w = pr.mock(False, tmp_path / "pour")
    once, n, moved = job.trial.once, [], []

    def first_no():
        n.append(1)
        if len(n) <= 6:                                      # looks(5)보다 많이
            job.trial.refusal = pr.side_pick.NoWay("집어도 부을 수 없는 자리예요")
            return "refused", str(job.trial.refusal)
        return once()
    monkeypatch.setattr(job.trial, "once", first_no)
    monkeypatch.setattr(job, "shuffle", lambda rng: moved.append(1) or ("", ""))
    assert job.auto(1) == 0 and len(moved) == 6 and len(job.st.spots) == 1


def test_the_number_is_how_many_more_not_counting_old_ones(tmp_path, monkeypatch):
    """--auto 1이 전에 모은 2회 때문에 아무것도 안 하고 끝났다 (실물 2026-12-28)."""
    monkeypatch.setattr(pr.rp, "check_episode", lambda d: [])
    job, w = pr.mock(False, tmp_path / "pour")
    job.st.spots[:] = [[600.0, 0.0], [610.0, 0.0]]
    assert job.auto(1) == 0 and len(job.st.spots) == 3


def test_the_cup_is_handed_over_and_saved_apart(tmp_path, monkeypatch):
    """부은 뒤 컵을 건네는 자리까지 뻗어 들고 있는 것이 give에 따로 저장된다. 받는 사람은 없고, 컵은 새 자리에 놓인다 (2026-12-28 사용자)."""
    monkeypatch.setattr(pr.rp, "check_episode", lambda d: [])
    job, w = pr.mock(False, tmp_path / "pour", bottle=(0.60, -0.10, 0.3), cup=(0.60, 0.10))
    job.c, job.cup.c["give"]["hold_s"] = job.c, 0.05
    at, hold = [], job._hold
    monkeypatch.setattr(job, "_hold", lambda run, way, s: (hold(run, way, s), at.append(pr.pt.joint_path.frame(w.joints(), job.cup.links)[0])))
    assert job.give(np.random.default_rng(0)) == ("", "")
    m, = metas(tmp_path / "give")
    assert m["result"] == "success" and m["task"] == "hand over the cup" and m["object"] == "give" and m["force_n"] == 10
    assert np.allclose(at[0], job.cup.cfg["side"]["give"]["xyz"], atol=0.005)
    assert np.hypot(w.bodies[1].x - 0.60, w.bodies[1].y - 0.10) > 0.03 and w.width() == 0.1 and pr.rt.at_home(w, job.st.cfg)
    assert job.st.rec.root == tmp_path / "pour"


def test_it_goes_home_by_itself_unless_the_arm_is_being_moved(tmp_path):
    """실물 2026-12-28 11:15: 회 사이에 홈에서 벗어나 '홈 자세가 아니에요'로 끝났다."""
    job, w = pr.mock(False, tmp_path / "pour")
    off = np.asarray(job.st.cfg["start_joints"], float) + [0.05, 0, 0, 0, 0, 0]
    w.q = off.copy()
    assert not pr.rt.at_home(w, job.st.cfg)
    assert job.homeward(0.1) == ("", "") and pr.rt.at_home(w, job.st.cfg)
    w.q = off.copy()
    real, n = w.joints, []
    w.joints = lambda: real() + 0.01 * (n.append(1) or len(n))
    assert "움직이고" in job.homeward(0.3)[1]


def test_a_hand_that_goes_away_does_not_end_the_run(tmp_path, monkeypatch):
    """실물 2026-12-28 11:32: 옮기기 전에 한 번 보고 '바로 옆에 손이나 다른 물건'이라며 46회가 1회 뒤에 끝났다."""
    job, w = pr.mock(False, tmp_path / "pour")
    look, n = job.st.look, []

    def twice():
        n.append(1)
        if len(n) <= 2:
            look()
            raise pr.sp.NotYet("뚜껑 연 병 바로 옆에 손이나 다른 물건이 있어요. 비켜 주세요")
        return look()
    monkeypatch.setattr(job.st, "look", twice)
    job.st.spots.append([600.0, 0.0])
    assert job._clear(job.st) == "" and len(n) == 3
    monkeypatch.setattr(job.st, "look", lambda: (_ for _ in ()).throw(pr.sp.NotYet("바로 옆에")))
    assert "바로 옆에" in job._clear(job.st)                     # 계속 있으면 옮기지 않는다


def test_a_blocked_cup_gets_the_bottle_out_of_its_way(tmp_path, monkeypatch):
    """실물 2026-12-28 12:05~12:12: 병을 늘 컵 15~26cm 안에 놓아, 구석의 컵을 집을 길이 세 회 내내 막혔다."""
    job, _ = pr.mock(False, tmp_path / "pour")
    did = []

    def shift(st, rng, then=None):
        did.append(("bottle" if st is job.st else "cup", job.away))
        return "", "" if st is job.st or ("bottle", True) in did else "가는 길에 병이 있어요"
    monkeypatch.setattr(job, "shift", shift)
    job.turn = 0
    assert job.shuffle(None) == ("", "") and did == [("bottle", False), ("cup", False)] and job.stuck
    did.clear()
    assert job.shuffle(None) == ("", "") and did == [("bottle", True), ("cup", False)] and not job.stuck
    did.clear()
    job.turn = 1
    assert job.shuffle(None) == ("", "") and did == [("cup", False), ("bottle", True), ("cup", False)]


def _homes(w, job, monkeypatch) -> list:
    """팔이 움직일 때마다 어디로 갔는지: 홈에 닿은 때만 적는다."""
    seen, real = [], pr.PourRecording._carry

    def carry(self, st, run, *a):
        seen.append((st.label, bool(pr.rt.at_home(w, st.cfg))))
        return real(self, st, run, *a)
    monkeypatch.setattr(pr.PourRecording, "_carry", carry)
    return seen


def test_the_second_thing_is_moved_without_going_home_first(tmp_path, monkeypatch):
    """2026-12-28 사용자: 홈에 들르지 말고 바로 옮기기."""
    # 실물 2026-12-28 12:32의 자리: 병을 (50, 12)에 놓고 (68, 3)의 컵으로. 곧장 가는 길만 보고 홈에 들렀다
    job, w = pr.mock(False, tmp_path / "pour", bottle=(0.52, 0.191, 0.2), cup=(0.682, 0.026))
    job.c["direct"] = True
    seen, _ = _homes(w, job, monkeypatch), None
    job.st.goals = lambda spot, rng: [pr.replace(spot, x=0.503, y=0.116)]
    assert job.shuffle(np.random.default_rng(0)) == ("", "")
    assert seen == [("bottle", True), ("cup", False)]              # 컵은 홈이 아닌 곳에서 출발했다
    assert pr.rt.at_home(w, job.st.cfg) and job.ahead is None       # 끝나면 홈


def test_no_direct_way_goes_home_and_does_it_as_before(tmp_path, monkeypatch):
    job, w = pr.mock(False, tmp_path / "pour")
    job.c["direct"] = True
    seen = _homes(w, job, monkeypatch)
    monkeypatch.setattr(job, "_hop", lambda rng: None)
    assert job.shuffle(np.random.default_rng(0)) == ("", "") and job.ahead is None
    assert all(home for _, home in seen) and pr.rt.at_home(w, job.st.cfg)      # 컵은 병에 막혀 못 옮길 수도 있다


def test_pour_then_bottle_then_cup_then_home(tmp_path):
    """2026-12-28 사용자: 붓고 병 옮기고 컵 옮기고 홈. 녹화는 병을 새 자리로 옮기기 전에 끝난다."""
    job, w = pr.mock(False, tmp_path / "pour")
    job.c["direct"] = True
    was = [(f.x, f.y) for f in (job.st.look(), job.cup.look())]
    assert job.auto(1, np.random.default_rng(0)) == 0
    now = [(f.x, f.y) for f in (job.st.look(), job.cup.look())]
    assert pr.rt.at_home(w, job.st.cfg) and np.hypot(*(np.array(now[0]) - was[0])) > 0.03
    names = [json.loads(x)["name"] for x in (job.st.rec.last / "events.jsonl").read_text().splitlines()]
    assert "pour_done" in names and "open" not in names


def test_training_uses_the_pour_only_up_to_the_upright_bottle():
    import convert
    q6 = [0, 0, 0, 60, 125, 125, 60, 0.4, 0, 0, 90]
    rows = [{"t": float(i), "joint": [0, 0, 0, 0, 0, q]} for i, q in enumerate(q6)]
    ev = [{"name": "pour_tilt", "t": 2.0}, {"name": "pour_upright", "t": 5.0}, {"name": "pour_done", "t": 9.0}]
    assert len(convert.until_level(rows, ev)) == 8
    two = convert.parts(rows, [{"name": "lift_done", "t": 1.0}, *ev])
    assert [r["t"] for r in two["grasp"]] == [0, 1] and [r["t"] for r in two["pour"]] == [2, 3, 4, 5, 6, 7]
    c = {"many": {"things": {"cup": {}, "pour": {"parts": {"grasp": "a", "pour": "b"}}}}}
    assert convert.split_up([("cup", "x", "t"), ("pour", "y", "b"), ("pour", "z", "b")], [1], c) == (
        [("cup", "x", "t", ""), ("pour", "y", "a", "grasp"), ("pour", "y", "b", "pour"), ("pour", "z", "a", "grasp"), ("pour", "z", "b", "pour")], [1, 2])


def test_the_bottle_is_never_put_where_it_hides_the_cup(tmp_path):
    """2026-12-28 사용자: 놓는 자리 때문에 컵이 가려지면 안 된다."""
    job, _ = pr.mock(False, tmp_path / "pour", bottle=(0.55, -0.12, 0.0), cup=(0.66, 0.08))
    spot = job.st.look()
    assert job.hides(job.st, pr.replace(spot, x=0.50, y=0.06), "cup") and not job.hides(job.st, pr.replace(spot, x=0.60, y=-0.14), "cup")
    got = job.st.goals(spot, np.random.default_rng(0))
    assert got and not any(job.hides(job.st, g, "cup") for g in got)


def test_many_goes_around_what_it_does_not_know_and_holds_the_open_bottle_slowly(tmp_path, monkeypatch):
    """--many (2026-12-30 사용자): 모르는 것이 옆에 있어도 붓는다. 빈손일 때만 빠르고, 병을 들면 전과 같은 속도다."""
    import fake_scene as fs
    from bedside_robot import act_run
    monkeypatch.setattr(pr.rp, "check_episode", lambda d: [])                # 가짜 팔은 너무 빨라 사진이 적다
    job, w = pr.mock(False, tmp_path / "pour_many", many=True)
    odd = fs.Body("", 0.62, -0.20, 0.0, [("box", 0.02, 0.02, 0.0, 0.10, (120, 150, 200))])
    w.bodies.append(odd)
    asked, real = {True: set(), False: set()}, act_run.ActRun._move
    monkeypatch.setattr(act_run.ActRun, "_move", lambda self, now, points: asked[self.held].add(round(self.c["speed"]["joint"], 3)) or real(self, now, points))
    assert job.auto(1, np.random.default_rng(0)) == 0 and len(job.st.spots) == 1
    assert job.st.lumps and max(asked[False]) == 1.309 and max(asked[True]) <= 0.699
    assert (odd.x, odd.y) == (0.62, -0.20)


def test_many_waits_until_the_cup_is_back_then_warns(tmp_path, monkeypatch, capsys):
    job, w = pr.mock(False, tmp_path / "pour_many", many=True)
    cup = next(b for b in w.bodies if b.label == "cup")
    w.bodies.remove(cup)
    looks, real = [], job._freed

    def freed():
        looks.append(1)
        if len(looks) == 3:
            w.bodies.append(cup)
        return real()
    monkeypatch.setattr(job, "_freed", freed)
    job.st.cfg["go_wait_s"] = 0.01
    monkeypatch.setattr(job.trial, "once", lambda real=job.trial.once: real() if len(looks) < 3 else ("halted", "시험 끝"))
    assert job.auto(1, np.random.default_rng(0)) == 2 and len(looks) == 3
    assert capsys.readouterr().out.count("손을 빼 주세요") == 1


def test_many_carries_faster_but_tilts_as_before_and_never_raises_a_stop_limit():
    was = pr.pt.config("mock", None, True, slow=False)
    c = pr.quick(pr.pt.config("mock", None, True, slow=False))
    held = c["held_speed"]
    assert c["tilt_speed"] == was["speed"] and held["low"]["tip"] > was["speed"]["low"]["tip"]
    for v in (c["speed"], held):
        assert v["tip_max"] == was["speed"]["tip_max"] and v["low"]["tip_max"] == was["speed"]["low"]["tip_max"] > v["low"]["tip"]
    assert c["force"] == was["force"]
    from bedside_robot.give import slow_cfg
    slow = slow_cfg(c)
    assert "held_speed" not in slow and "acc" not in {**slow["speed"], **slow["speed"]["low"]}
    assert c["speed"]["margin"] == was["speed"]["margin"] and "acc" not in {**held, **held["low"], **c["tilt_speed"]}      # 계획 시간만 줄이면 헛멈춘다 (실물 2026-12-30)
