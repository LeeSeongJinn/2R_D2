"""tools/integrated: 휴지·컵·뚜껑 연 병을 함께 놓고 이어서 하기. 가짜 팔, 만들어 낸 사진, 가짜 모델. 로봇을 움직이지 않는다."""
import copy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from integrated import jobs, memory, session, stations, table as desk, voice  # noqa: E402
import fake_scene as sc  # noqa: E402
from bedside_core.safety import joint_path as jp  # noqa: E402

FILES = [jobs.rp.load_config(jobs.rp.config_path(jobs.ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
SPOTS = {"box": (0.45, 0.20), "cup": (0.45, -0.20), "bottle": (0.62, 0.0)}          # 왼쪽 앞, 오른쪽 앞, 가운데 뒤
BESIDE = (0.58, -0.04)                                            # 컵에서 20.6cm: 옆의 손을 보는 범위(22cm) 안


THREE = ("휴지", "컵", "물")


class Wrong:
    """무엇을 시켜도 늘 다른 물건 위로만 가는 가짜 모델 (2026-12-29 실물: 휴지 모델이 컵 위로 갔다)."""

    def __init__(self, goal):
        self.goal, self.n = np.asarray(goal, float), 0

    def ask(self, img, q, width):
        self.n += 1
        return q + (self.goal - q) * np.linspace(0.02, 1, 50)[:, None], np.ones(50)


@pytest.fixture(autouse=True)
def no_stood_charger(monkeypatch):
    """이 책상에는 고정대에 세워 둔 충전기(config.yaml stood)가 없다. 있을 때는 test_integrated_fixtures.py에서 본다."""
    monkeypatch.setitem(desk.C, "stood", None)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    def make(spots=SPOTS, wrong=True, stop=lambda w: ""):
        for name, value in (("OUT", tmp_path / "pour"),):
            monkeypatch.setattr(jobs.pt, name, value)
        monkeypatch.setitem(jobs.HAND, "catch_s", 0.05)
        act = copy.deepcopy(FILES[0])
        cfgs = {"cup": jobs.rp.top_pick.setup(*copy.deepcopy(FILES), "cup", moves=False), "bottle_open": jobs.pt.config("mock", None, True), "charger": jobs.rp.top_pick.setup(*copy.deepcopy(FILES), "charger", moves=False)}
        for c in (act, *cfgs.values()):
            c["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
            for v in (c["speed"], c["speed"]["low"]):
                v["tip_max"] = 1e9
        for c in cfgs.values():
            c["record"]["pour"]["cup_off"] = 0.0
        act["aim"]["frames"] = 1                                 # 가짜 사진은 만드는 데 오래 걸린다. 컴퓨터가 바쁘면 2초 안에 5장이 안 된다
        links = act["limits"]["links"]
        x, y = spots["box"]
        bodies = [sc.tissue_box(x, y, 0.2), sc.Body("tissue", x, y, 0.9, [("box", 0.006, 0.035, 0.0, 0.040, (255, 255, 255))], up=0.118),
                  sc.cup(*spots["cup"]), sc.bottle_open(*spots["bottle"], 0.3)]
        bodies += [sc.charger(*spots["charger"])] if "charger" in spots else []
        w = sc.FakeWorld(act["start_joints"], links, bodies, fast=200)
        pose = jobs.rp.eye_of(links)
        cam, eyes = sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, lambda: [b for b in w.scene() if b.label not in ("tissue", "arm")])
        over = np.radians([10.5, 13.1, 54.1, 0, 112.1, 107.1])
        policy = Wrong(over) if wrong else None
        st = {k: stations.Station(w, cam, eyes, cfgs[k], k, None, tmp_path, "fetch", None if k == "charger" else policy) for k in cfgs}
        class Watch:
            why = ""

            def __call__(self):
                self.why = self.why or stop(w)
                return self.why

            __enter__ = lambda self: self  # noqa: E731
            __exit__ = lambda self, *a: None  # noqa: E731
        watch = Watch()
        said = []
        for s in st.values():
            s.watch, s.rescue = watch, True
        table = desk.Table(st["bottle_open"], st["cup"], st["charger"])
        table.trial = stations.Trial(st["bottle_open"], lambda text: "", said.append, tmp_path)
        det = N(predict=lambda img, c: [[N(label="tissue_box", conf=0.9)]])
        do = jobs.Jobs(w, cam, det, act, cfgs, Wrong(over), table, watch, said.append, lambda text: "", 20, jobs.rt.box_finder(cam, act), jobs.rt.aimer(cam, act))
        todo = {"휴지": do.pull, "컵": do.mug, "물": do.water, "충전기": do.cable}
        return N(w=w, table=table, do=do, said=said, bodies=dict(zip(("box", "tissue", "cup", "bottle", "charger"), bodies)), watch=watch,
                 run=lambda names=THREE: jobs.run_all(names, table, todo, said.append, lambda text: "", do.home))
    return make


@pytest.mark.parametrize("change", [{}, {"box": (0.40, 0.15), "cup": (0.62, -0.20), "bottle": (0.62, 0.04)}])
def test_all_three_even_when_the_models_go_to_the_wrong_thing(rig, change):
    spots = {**SPOTS, **change}
    r = rig(spots)
    assert r.table.survey(THREE) == []
    out = r.run()
    assert [v[0] for v in out.values()] == ["done", "done", "poured"], (out, r.said)
    assert jobs.rt.at_home(r.w, r.do.act) and r.w.width() > 0.08
    for name in ("box", "cup", "bottle"):                         # 휴지 말고는 제자리에 있다
        b = r.bodies[name]
        assert np.hypot(b.x - spots[name][0], b.y - spots[name][1]) < 0.01, name
    assert np.hypot(r.bodies["tissue"].x - spots["box"][0], r.bodies["tissue"].y - spots["box"][1]) > 0.1      # 휴지는 뽑혀 나갔다


def test_missing_thing_is_told(rig):
    r = rig()
    r.w.bodies.remove(r.bodies["cup"])
    assert any("컵" in b for b in r.table.survey(THREE))
    assert r.table.survey(["휴지"]) == []                         # 휴지는 다른 물건이 안 보여도 한다


def test_a_stop_ends_everything_where_it_is(rig):
    """휴지를 하다가 정지하면 컵과 물로 넘어가지 않는다."""
    r = rig(stop=lambda w: "사람이 멈춤" if len(w.log) >= 2 else "")
    out = r.run()
    assert out["휴지"][0] == "halted" and "사람이 멈춤" in out["휴지"][1] and list(out) == ["휴지"]


def test_a_stop_pressed_between_jobs_is_not_forgotten(rig):
    r = rig()
    r.w.q = np.asarray(r.w.joints()) + np.radians([8, 0, 0, 0, 0, 0])
    r.watch.why, n = "사람이 멈춤", len(r.w.log)
    out = r.run(["컵"])
    assert out["컵"][0] == "halted" and len(r.w.log) == n


def test_empty_hand_is_tried_again_without_the_model():
    st, tries = N(policy="모델"), []

    def todo():
        tries.append(st.policy)
        return ("missed", "빈손이에요") if len(tries) == 1 else ("done", "")
    assert jobs.twice(todo, st, lambda t: None)[0] == "done" and tries == ["모델", None] and st.policy == "모델"
    tries.clear()
    assert jobs.twice(lambda: tries.append(1) or ("halted", "부딪힘"), st, lambda t: None)[0] == "halted" and len(tries) == 1


@pytest.mark.parametrize("text,want", [("컵", ["컵"]), (" 물 ", ["물"]), ("물, 휴지", ["물", "휴지"]), ("컵 컵", ["컵"]), ("충전기", ["충전기"]), ("", []), ("컵 과자", []), ("ㅋ", [])])
def test_only_known_words_choose_a_job(text, want):
    assert jobs.chosen(text) == want


@pytest.mark.parametrize("job,moved", [("휴지", "tissue"), ("컵", None), ("물", None)])
def test_only_the_chosen_one_is_done_with_all_three_on_the_table(rig, job, moved):
    """셋이 다 보여도 고른 것만 쥔다. 나머지는 그 자리에 있다."""
    r, held, was = rig(), [], None
    was = {k: (b.x, b.y) for k, b in r.bodies.items()}
    shut = r.w.close_gripper
    r.w.close_gripper = lambda: (shut(), held.append(r.w.got[0].label if r.w.got else None))
    out = r.run([job])
    assert list(out) == [job] and out[job][0] in ("done", "poured"), (out, r.said)
    assert held == [{"휴지": "tissue", "컵": "cup", "물": "bottle"}[job]], held
    assert all(np.hypot(b.x - was[k][0], b.y - was[k][1]) < 0.01 for k, b in r.bodies.items() if k != moved)


def test_a_long_tissue_is_named_instead_of_a_hand(rig):
    """실물 2026-12-29: 휴지가 8.8cm 나와 있어 셋 다 "손이나 다른 물건"이라며 막혔다. 막는 것은 그대로, 까닭을 바로 말한다."""
    r = rig({"box": (0.60, 0.0), "cup": (0.45, -0.20), "bottle": (0.62, 0.20)})
    r.bodies["tissue"].parts[0] = ("box", 0.006, 0.035, 0.0, 0.088, (255, 255, 255))
    assert r.table.survey(["휴지"]) == [] and "9cm까지" in r.table.long_paper()
    assert not any("손이나" in b for b in r.table.survey(["물"]))      # 까닭을 모르는 말로 막지 않는다


LEAN = {"box": (0.58, -0.10), "cup": (0.42, 0.12), "bottle": (0.60, 0.16)}


def lean(r, tip, high=0.055):
    """갑 구멍에서 뒤로 비스듬히 누운 휴지: 앞으로 tip(m)까지, 끝이 high(m). 계단 세 개로 (많으면 가짜 사진이 느려진다) 만든다."""
    box, t = r.bodies["box"], r.bodies["tissue"]
    n, back = 3, tip - box.x
    t.yaw, t.x, t.parts[:] = 0.0, box.x, []
    r.w.bodies.remove(t)
    for i in range(1, n + 1):
        r.w.bodies.append(sc.Body("tissue", box.x + back * i / n, box.y, 0.0, [("box", back / n / 2 + 0.001, 0.03, 0.0, high * i / n, (255, 255, 255))], up=0.118))


def test_a_leaning_tissue_is_taken_at_the_part_that_can_be_reached(rig):
    """실물 2026-12-29: 갑은 앞 55cm, 휴지 끝은 63cm. 막지 않고 가서, 닿는 쪽의 솟은 곳을 집는다."""
    r = rig({"box": (0.55, -0.10), "cup": (0.42, 0.12), "bottle": (0.60, 0.16)})
    lean(r, 0.63)
    assert r.table.survey(["휴지"]) == []
    shut, at = r.w.close_gripper, []
    r.w.close_gripper = lambda: (at.append(jp.pose(r.w.joints(), r.w.links)[0]), shut())
    result, why = r.do.pull()
    assert any("가까운 쪽을 집습니다" in t for t in r.said) and len(at) == 1, (result, why, r.said)
    assert 0.57 < at[0][0] < 0.625 and at[0][2] > 0.13                 # 갑 윗면(가짜 책상에서 11.3cm)보다 위


def test_out_of_reach_found_over_the_box_goes_home_and_touches_nothing(rig):
    r = rig({**LEAN, "box": (0.63, -0.10)})
    assert r.table.survey(["휴지"]) == []                         # 막지 않고 일단 간다
    result, why = r.do.pull()
    assert result == "missed", (result, why, r.said)
    assert jobs.rt.at_home(r.w, r.do.act) and r.w.width() > 0.08
    assert min(jp.pose(p, r.w.links)[0][2] for _, pts, _ in r.w.log for p in pts) > 0.32


def test_a_cup_close_to_the_box_does_not_matter_when_pulling_from_above(rig):
    """사용자 2026-12-29: 위에서 뽑으니 컵과의 거리는 상관없다. 20cm 규칙 대신 손이 지나는 길로 본다."""
    r = rig({"box": (0.45, 0.0), "cup": (0.45, -0.13), "bottle": (0.60, 0.20)})
    assert r.table.survey(["휴지"]) == []
    out = r.run(["휴지"])
    assert out["휴지"][0] == "done", (out, r.said)
    assert np.hypot(r.bodies["cup"].x - 0.45, r.bodies["cup"].y + 0.13) < 0.005


def test_a_thing_missed_in_one_photo_is_still_avoided(rig):
    """실물 2026-12-29: 눈이 병을 어떤 사진에서는 놓쳤다."""
    r = rig()
    find, n = r.table.bottle.eyes.find, []

    def blink(img):
        n.append(1)
        return [f for f in find(img) if f.label != "bottle" or len(n) % 3 == 0]
    r.table.bottle.eyes.find = blink
    assert r.table.survey(["휴지"]) == [] and len(r.table.others) == 2


TODAY = {"box": (0.545, -0.132), "cup": (0.40, 0.10), "bottle": (0.566, 0.195)}


@pytest.mark.parametrize("job", ["cup", "water"])
def test_todays_table_is_done_without_moving_anything(rig, job):
    """실물 2026-12-29: 컵은 "3cm 멀리", 물은 "휴지 갑이 있어요"로 막혔다. 둘 다 길이 있었다."""
    r = rig(TODAY)
    r.bodies["tissue"].x += 0.02
    name = {"cup": "컵", "water": "물"}[job]
    out = r.run([name])
    assert out[name][0] in ("done", "poured"), (out, r.said)
    assert jobs.rt.at_home(r.w, r.do.act)
    for k in ("box", "cup", "bottle"):
        assert np.hypot(r.bodies[k].x - TODAY[k][0], r.bodies[k].y - TODAY[k][1]) < 0.01, k


def test_an_arm_over_the_box_is_not_taken_for_tissue(rig):
    """갑 위에 얹은 손은 팔이 밖으로 이어진다. 휴지로 보지 않고 갑 위를 통째로 막는다."""
    r = rig()
    assert len(r.table.survey(["휴지"]) or r.table.paper()) == 1
    x, y = SPOTS["box"]
    r.w.bodies.append(sc.Body("arm", x + 0.08, y, 0.0, [("box", 0.12, 0.03, 0.0, 0.05, (90, 120, 200))], up=0.118))
    r.table.survey(["휴지"])
    assert r.table.paper() is None


class Whole:
    """배운 대로 끝까지 하는 가짜 모델: 규칙 길을 off(rad)만큼 비껴 따라가고, 끝에서 닫고, 들어 올린다. 다시 재기나 맞추기는 없다."""

    def __init__(self, st, off=0.0, bend=None):
        self.st, self.off, self.bend, self.n = st, off, bend, 0
        make = st.runner

        def runner(spot, plan, **kw):
            self.p = copy.copy(plan)
            self.p.legs = dict(plan.legs)
            return make(spot, plan, **kw)
        st.runner, st.policy = runner, self

    def ask(self, img, now, width):
        self.n += 1
        c, up = self.st.cfg, width < 0.095
        way = self.p.legs["up"] if up else [q for k in ("far", "front", "near") for q in self.p.legs[k]]
        q = np.array(jp.even(way[0], way[1:], c["limits"], c["speed"], most=400)) + np.array([self.off, 0, 0, 0, 0, 0])
        i = int(np.abs(q - np.asarray(now)).max(1).argmin())
        at = np.arange(i + 1, i + 51)
        grip = np.zeros(50) if up else np.where(at >= len(q) - 1, 0.0, 1.0)
        path = q[np.minimum(at, len(q) - 1)]
        return self.bend(path, grip, up) if self.bend else (path, grip)


def whole(r):
    r.table.cup.whole = r.table.bottle.whole = r.do.whole = True
    r.table.cup.rescue = r.table.bottle.rescue = False


@pytest.mark.parametrize("off", [0.0, 0.008])                     # 0.008rad: 물건 자리에서 4~5mm 비껴 (녹화로 잰 모델의 오차)
def test_whole_cup_is_picked_by_the_model_alone(rig, off):
    r = rig()
    whole(r)
    m = Whole(r.table.cup, off)
    out = r.run(["컵"])
    assert out["컵"][0] == "done" and m.n >= 4, (out, r.said)
    assert any("모델이 닫은 자리" in t for t in r.said) and not any("다시 잼" in t for t in r.said)
    assert jobs.rt.at_home(r.w, r.do.act) and np.hypot(r.bodies["cup"].x - SPOTS["cup"][0], r.bodies["cup"].y - SPOTS["cup"][1]) < 0.012


@pytest.mark.parametrize("how,word", [("early", "떨어진 곳에서 닫으려"), ("still", "움직이지 않으려"), ("open", "열려 해요"), ("through", "갈 수 없는 길|움직이지 않으려|떨어진 곳")])
def test_whole_model_mistakes_end_at_home_with_the_cup_in_place(rig, how, word):
    import re
    r = rig()
    whole(r)

    def bend(path, grip, up):
        if how == "early" and not up:
            return path, np.zeros(50)
        if how == "still":
            return np.repeat([r.w.joints()], 50, axis=0), np.ones(50)
        if how == "open" and up:
            return path, np.ones(50)
        if how == "through" and not up:                           # 병을 뚫고 옆으로
            return path + np.linspace(0, 0.6, 50)[:, None] * np.array([1.0, 0, 0, 0, 0, 0]), grip
        return path, grip
    Whole(r.table.cup, bend=bend)
    out = r.run(["컵"])
    assert out["컵"][0] == "missed" and re.search(word, out["컵"][1]), (out, r.said)
    assert jobs.rt.at_home(r.w, r.do.act) and r.w.width() > 0.08
    for k in ("cup", "bottle", "box"):
        assert np.hypot(r.bodies[k].x - SPOTS[k][0], r.bodies[k].y - SPOTS[k][1]) < 0.012, k


@pytest.mark.parametrize("bad", [False, True])
def test_whole_water_model_picks_and_carries(rig, bad):
    from fake_pour_model import FakeModel
    r = rig()
    whole(r)
    m, carry = Whole(r.table.bottle), FakeModel(r.table.trial)
    r.table.trial.model = N(at=lambda name: carry.at("pour"))
    if bad:                                                       # 든 채로 그리퍼를 열려 한다
        carry.bend = lambda name, path, grip: (path, np.ones(50))
    out = r.run(["물"])
    assert out["물"][0] == ("missed" if bad else "poured") and m.n >= 4 and "pour" in carry.asked, (out, r.said)
    assert jobs.rt.at_home(r.w, r.do.act) and r.w.width() > 0.08
    assert np.hypot(r.bodies["bottle"].x - SPOTS["bottle"][0], r.bodies["bottle"].y - SPOTS["bottle"][1]) < 0.012


@pytest.mark.parametrize("wrong", [False, True])
def test_whole_tissue(rig, wrong):
    from bedside_robot.act_run import over, toward
    from bedside_robot.tissue import Grasp
    r = rig()
    whole(r)
    c, t = r.do.act, r.bodies["tissue"]
    links = c["limits"]["links"]
    if not wrong:
        first = list(jp.split(c["start_joints"], [np.radians([10.5, 13.1, 54.1, 0, 112.1, 107.1])], 0.05))
        first += toward(first[-1], [t.x, t.y], c)
        g = Grasp(t.x, t.y, 0.145, t.yaw, 0.158, 0.118)
        way = first + list(over(first[-1], g, c))
        way += jp.line(way[-1], [g.x, g.y, g.z], links)
        up = [way[-1], *jp.line(way[-1], [g.x, g.y, 0.375], links)]

        class Pull:
            def ask(self, img, now, width):
                q = np.array(jp.even((up if width < 0.05 else way)[0], (up if width < 0.05 else way)[1:], c["limits"], c["speed"], most=400))
                at = np.arange(1, 51) + int(np.abs(q - now).max(1).argmin())
                return q[np.minimum(at, len(q) - 1)], np.zeros(50) if width < 0.05 else np.where(at >= len(q) - 1, 0.0, 1.0)
        r.do.tissue = Pull()
    assert r.table.survey(["휴지"]) == []
    result, why = r.do.pull()
    assert result == ("missed" if wrong else "done"), (result, why, r.said)
    assert jobs.rt.at_home(r.w, c) and r.w.width() > 0.08 and not any("티슈를 찾음" in x for x in r.said)



@pytest.mark.parametrize("job,gone,left", [("휴지", ["cup", "bottle"], ["box"]), ("컵", ["box", "bottle"], ["cup"]), ("물", ["box"], ["cup", "bottle"])])
def test_the_model_sees_only_the_chosen_thing(monkeypatch, rig, job, gone, left):
    """셋을 다 놓아도 모델은 배운 장면처럼 시킨 물건만 본다. 원래 사진과 피해 갈 물건은 그대로다."""
    r = rig()
    r.table.survey([job], ways=False)
    st, seen = r.table.bottle, []
    img = st._new(0)[0]
    was, now = img.copy(), r.w.joints()
    monkeypatch.setitem(desk.SEE, "hide", True)
    a = r.table.alone(N(ask=lambda i, q, w: seen.append(i)), job)
    a.ask(img, now, 0.1)
    a.ask(img, now, 0.03)
    masks = {f.label: np.asarray(f.mask).astype(bool) for f in st.eyes.find(img)}
    name = {"box": "tissue_box", "cup": "cup", "bottle": "bottle"}
    same = {k: (seen[0][masks[v]] == was[masks[v]]).all(1).mean() for k, v in name.items()}
    assert all(same[k] < 0.05 for k in gone) and all(same[k] > 0.97 for k in left), same
    assert (img == was).all() and (seen[1] == was).all()          # 원래 사진은 안 바뀌고, 쥔 뒤에는 지우지 않는다
    assert len(r.table.others) == 2


def test_the_model_gets_the_camera_picture_as_it_is(monkeypatch, rig):
    """see.hide를 끄면 사진을 바꾸지 않는다: 여러 물건이 보이는 원래 사진으로 배운 모델(v3)용 (2026-12-30)."""
    r = rig()
    monkeypatch.setitem(desk.SEE, "hide", False)
    mine = N(ask=lambda i, q, w: i)
    assert all(r.table.alone(mine, job) is mine for job in THREE)


CHARGER = {**SPOTS, "charger": (0.38, 0.0, 0.4)}


def test_the_charger_is_handed_without_touching_the_rest(rig):
    """배운 모델 없이 위에서 집어 건넨다. 옆의 휴지 갑, 컵, 병은 그대로다."""
    r, held = rig(CHARGER), []
    r.do.hands, was = True, {k: (b.x, b.y) for k, b in r.bodies.items()}
    shut = r.w.close_gripper
    r.w.close_gripper = lambda: (shut(), held.append(r.w.got[0].label if r.w.got else None))
    assert r.table.survey(["충전기"]) == [] and len(r.table.others) == 3
    g, told = r.do.cfgs["charger"]["give"], r.do.say

    def say(text):                                                # 건네러 출발하고 조금 뒤 사람이 위로 당긴다
        told(text)
        if "당기면" in text:
            threading.Timer(0.5, lambda: setattr(r.w, "push", np.array([0, 0, (g["lift_n"] + 1) * g["up_sign"]], float))).start()
    r.do.say = say
    out = r.run(["충전기"])
    assert held == ["charger"] and out["충전기"][0] == "done", (out, r.said)
    assert jobs.rt.at_home(r.w, r.do.act) and r.w.width() > 0.08
    assert np.hypot(r.bodies["charger"].x - was["charger"][0], r.bodies["charger"].y - was["charger"][1]) > 0.1
    assert all(np.hypot(b.x - was[k][0], b.y - was[k][1]) < 0.01 for k, b in r.bodies.items() if k != "charger")


def _pulls(r):
    """건네러 가면 조금 뒤 사람이 위로 당긴다."""
    g, told = r.do.cfgs["cup"]["give"], r.do.say
    g["tip_max"] = 1e9                                            # 가짜 팔은 200배로 움직인다

    def say(text):
        told(text)
        if "당기면" in text:
            threading.Timer(0.5, lambda: setattr(r.w, "push", np.array([0, 0, (g["lift_n"] + 1) * g["up_sign"]], float))).start()
    r.do.say = r.table.trial.say = say


@pytest.mark.parametrize("model", [False, True])                 # config.yaml model.whole. True: 배운 구간은 모두 모델이, False: 모델은 다가가기만 (기본)
@pytest.mark.parametrize("blocked", [False, True])
def test_after_pouring_it_goes_straight_to_the_cup(rig, monkeypatch, blocked, model):
    """따른 뒤 병을 제자리에 놓고 홈에 들르지 않고 컵을 집어 건넨다. 곧장 갈 길이 없으면 전처럼 홈에 들른다 (2026-12-29 사용자)."""
    r, homes = rig(), []
    r.do.hands = True
    if model:
        from fake_pour_model import FakeModel
        whole(r)
        Whole(r.table.bottle)
        Whole(r.table.cup)
        carry = FakeModel(r.table.trial)
        r.table.trial.model = N(at=lambda name: carry.at("pour"))
    _pulls(r)
    if blocked:
        monkeypatch.setattr(jobs.pour_record.PourRecording, "_across", staticmethod(lambda *a: (None, "막힘")))
    home, was = r.do.home, (r.bodies["bottle"].x, r.bodies["bottle"].y)
    r.do.home = lambda *a: homes.append(jobs.rt.at_home(r.w, r.do.act)) or home(*a)
    assert r.table.survey(["물"]) == []
    out = r.do.water()
    assert out == ("poured", "따르고 컵을 건넸어요"), (out, r.said)
    assert homes == ([True] if blocked else []) and jobs.rt.at_home(r.w, r.do.act)      # 홈에는 다 건넨 뒤에만. 막히면 병까지 온 길을 거꾸로 홈에 (낮은 자리라 go_home으로는 못 갈 수 있다)
    assert np.hypot(r.bodies["bottle"].x - was[0], r.bodies["bottle"].y - was[1]) < 0.01 and r.table.trial.after is None
    assert np.hypot(r.bodies["cup"].x - SPOTS["cup"][0], r.bodies["cup"].y - SPOTS["cup"][1]) > 0.1


def _bottle_unseen(r, monkeypatch):
    """컵을 볼 때와 탁자를 둘러볼 때 병을 못 알아본다 (실물 2026-12-29 21:25: 뚜껑 연 투명한 병). 병을 잡으러 갈 때는 알아본다."""
    st, sense = r.table.cup, r.table._sense
    st.eyes = N(find=lambda img, eyes=st.eyes, **kw: [f for f in eyes.find(img, **kw) if f.label != "bottle"])
    monkeypatch.setattr(r.table, "_sense", lambda: {**sense(), "bottle": []})


@pytest.mark.parametrize("blocked", [False, True])
def test_the_bottle_it_just_used_is_not_taken_for_a_hand(rig, monkeypatch, blocked):
    """병을 놓쳐도 로봇이 아는 병 자리는 손으로 세지 않는다. 곧장 갈 때도, 홈에 들를 때도 컵을 건넨다."""
    r, homes = rig({**SPOTS, "bottle": BESIDE}), []
    r.do.hands = True
    _pulls(r)
    _bottle_unseen(r, monkeypatch)
    if blocked:
        monkeypatch.setattr(jobs.pour_record.PourRecording, "_across", staticmethod(lambda *a: (None, "막힘")))
    home = r.do.home
    r.do.home = lambda *a: homes.append(1) or home(*a)
    r.table.survey(["물"], ways=False)
    out = r.do.water()
    assert out == ("poured", "따르고 컵을 건넸어요"), (out, r.said)
    assert len(homes) == blocked


def test_a_hand_beside_the_cup_still_stops_it_when_the_bottle_is_known(rig, monkeypatch):
    """아는 병 자리를 빼도, 그 옆의 손은 그대로 막는다."""
    r = rig({**SPOTS, "bottle": BESIDE})
    _bottle_unseen(r, monkeypatch)
    r.table.survey(["물"], ways=False)
    r.do._know_bottle(r.table.bottle.look())
    r.table.cup.look()                                            # 손이 없으면 잰다
    x, y = SPOTS["cup"]
    r.w.bodies.append(sc.Body("hand", x + 0.02, y - 0.13, 0.0, [("box", 0.04, 0.04, 0.0, 0.12, (150, 170, 220))]))
    r.table.cup.eyes = N(find=lambda img, eyes=r.table.cup.eyes, **kw: [f for f in eyes.find(img, **kw) if f.label != "hand"])
    with pytest.raises(jobs.sp.NotYet, match="바로 옆에 손"):
        r.table.cup.look()


def test_a_size_read_wrong_from_depth_no_longer_stops_it(rig):
    """투명한 병이 156mm로 재져도(실물 2026-12-29 21:37) 거절하지 않고, 잡는 높이는 자로 잰 값을 쓴다. 컵도 같다."""
    r = rig()
    for key, body, low in (("bottle", sc.Body("bottle", *SPOTS["bottle"], 0.3, [("box", 0.030, 0.030, 0.0, 0.121, (190, 170, 150)), ("round", 0.025, 0.025, 0.121, 0.156, (245, 245, 245))]), 0.156),
                           ("cup", sc.Body("cup", *SPOTS["cup"], 0.0, [("cup", 0.034, 0.034, 0.0, 0.060, (40, 40, 210))]), 0.060)):
        st = getattr(r.table, key)
        old = jobs.rp.load_config(jobs.rp.config_path(stations.rp.ROOT, "perception.yaml"))["objects"]["sizes"][key]
        assert low < old.get("standing", old)["height"][0]       # 전에는 거절하던 높이
        r.w.bodies[r.w.bodies.index(r.bodies[key])] = body
        s = st.look()
        assert s.top - s.table == pytest.approx(st.all_things[st.key]["height"], abs=0.001)


@pytest.mark.parametrize("yaw", np.arange(0, 6.2, 0.7).round(1).tolist())
def test_a_fallen_bottle_is_still_refused_without_the_size_limits(rig, yaw):
    r = rig()
    r.w.bodies[r.w.bodies.index(r.bodies["bottle"])] = sc.bottle_lying(*SPOTS["bottle"], yaw)
    with pytest.raises(jobs.sp.NotYet, match="누워"):
        r.table.bottle.look()


def test_a_hand_beside_the_cup_stops_the_straight_way():
    """홈에 들르지 않아도 컵으로 내려가기 전에 새 사진으로 옆의 손을 본다."""
    crowd = [True]
    cfg = {"loop": {"settle_s": 0.0}, "others": [], "limits": {}}
    st = N(arm=N(joints=lambda: np.zeros(6)), thing={"name": "컵"}, cfg=cfg, keep=None, k=None, links=None, hand=None, tcp=0.0,
           _new=lambda since: (None, np.zeros((4, 4)), 0.0), _crowded=lambda *a: crowd[0], _cause=lambda *a: "솟은 점")
    run = N(p=None, c={}, aim=lambda q: "다시 잰 자리")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(jobs, "replace", lambda p, **kw: N(**kw))
        m.setattr(jobs.pour_record.PourRecording, "_across", staticmethod(lambda *a: ([np.zeros(6)], "")))
        m.setattr(jobs.side_pick, "post_of", lambda *a: None)
        m.setattr(jobs.sp, "inside", lambda *a: np.ones((4, 4), bool))
        m.setattr(jobs.sp, "camera_pose", lambda *a: None)
        run.p = N(legs={"far": []})
        assert jobs.straight(st, run, None, [], lambda t: None) == ""
        with pytest.raises(jobs.sp.NotYet, match="바로 옆에 손"):
            run.aim(np.zeros(6))
        crowd[0] = False
        assert run.aim(np.zeros(6)) == "다시 잰 자리"


def test_an_unapproved_charger_never_moves_the_arm(rig):
    r = rig(CHARGER)
    r.do.cfgs["charger"]["blocked"], n = "승인 전", len(r.w.log)
    assert r.do.cable() == ("refused", "승인 전") and len(r.w.log) == n


def test_run_py_blocks_the_charger_exactly_while_it_is_unapproved(monkeypatch):
    """승인 표시(top.yaml)가 실제 실행의 설정에 그대로 이어진다."""
    from integrated import run
    monkeypatch.setattr(run.rt, "pick_model", lambda c, real: {})
    things = jobs.rp.load_config(jobs.rp.config_path(jobs.ROOT, "top.yaml"))["things"]
    ok = things["charger"]["approved"]
    for check in (False, True):
        assert bool(run.configs(N(check=check, step=False))[1]["adapter"].get("blocked")) is (things["adapter"]["approved"] is not True)
        assert bool(run.configs(N(check=check, step=False))[1]["charger"].get("blocked")) is (ok is not True)


def test_cup_and_water_keep_the_clearance_they_were_recorded_with():
    from integrated import run
    _, cfgs = run.configs(N(check=True, step=False))
    recorded = cfgs["cup"]["record"]["many"]["space"]
    assert cfgs["cup"]["side"]["space"] == cfgs["bottle_open"]["side"]["space"] == recorded == 0.010
    assert cfgs["charger"]["side"]["space"] == cfgs["adapter"]["side"]["space"] == 0.015


def test_mix_asks_each_job_from_its_own_model(monkeypatch):
    """휴지와 컵은 v3에 단계별 글로, 병과 붓기는 v1에 두 글로 묻는다. 하나라도 못 이으면 나머지 연결을 닫고 끝낸다."""
    from integrated import run
    sent, closed = [], []

    class Client:
        def __init__(self, m):
            self.m = m

        def ask(self, *a):
            sent.append((self.m["port"], self.m["task"]))

        def close(self):
            closed.append(self.m["port"])

    def model(cfg):
        m = cfg["smolvla_pour"]
        if m["port"] == dead:
            raise SystemExit("꺼져 있음")
        return run.pt.Tasks(Client(m), m["tasks"])
    dead = None
    monkeypatch.setattr(run.pt, "model", model)
    act, cfgs = run.configs(N(check=True, step=False))
    tasks = run.models(act, cfgs)
    for name in ("tissue", "cup", "grasp"):
        tasks.at(name).step("reach").ask(None, None, None)
    for name in ("cup", "grasp", "carry", "tilt", "upright"):       # 단계를 안 알리고 묻는 것 (모델은 다가가기만, 붓기)
        tasks.at(name).ask(None, None, None)
    assert sent == [(8791, "move to the tissue box"), (8793, "move to the cup"), (8792, "pick up the bottle"), (8793, "move to the cup"), (8792, "pick up the bottle"),
                    *[(8792, "pour from the bottle into the cup")] * 3]
    dead = 8792
    with pytest.raises(SystemExit):
        run.models(act, cfgs)
    assert sorted(closed) == [8791, 8793]


def test_the_charger_is_kept_out_of_the_pictures_for_the_models(monkeypatch, rig):
    r = rig(CHARGER)
    r.table.survey(["물"], ways=False)
    for job in THREE:
        monkeypatch.setitem(desk.SEE, "hide", True)
        a = r.table.alone(N(ask=lambda i, q, w: i), job)
        assert any(o is r.table.got["charger"][0] for o in a.hide()), job


def test_go_home_alone(rig, capsys):
    import go_home as gh
    r = rig()
    c, r.w.q = {**r.do.act, "go_wait_s": 0}, np.radians([20, 25, 60, 0, 95, 110])
    was = r.w.joints()
    assert gh.home(r.w, c, gh.Stop(), check=True) == 0 and np.allclose(r.w.joints(), was)     # 확인만: 안 움직인다
    assert gh.home(r.w, c, gh.Stop()) == 0 and jobs.rt.at_home(r.w, c)
    assert gh.home(r.w, c, gh.Stop()) == 0 and "이미 홈" in capsys.readouterr().out


def test_go_home_from_a_tilted_hand(rig):
    """2026-12-29 실물: 컵 앞에서 손이 33도 기운 채 서 있어 휴지 기준으로는 홈에 못 갔다."""
    import go_home as gh
    r = rig()
    c, r.w.q = {**r.do.act, "go_wait_s": 0}, np.radians([1.4, -3.4, 86.3, 7.0, 64.3, 63.4])
    was = r.w.joints()
    assert gh.home(r.w, c, gh.Stop()) == 1 and np.allclose(r.w.joints(), was)
    assert gh.home(r.w, c, gh.Stop(), tilted={**r.do.cfgs["cup"], "go_wait_s": 0}) == 0 and jobs.rt.at_home(r.w, c)


# --- 저장·되돌리기 (integrated/memory.py) ---
def put_back(r, goals, tell=None):
    force = {r.table.cup: 20, r.table.bottle: 20}
    return memory.undo(r.table, goals, lambda st: r.do._use(st.cfg, force[st]), r.said.append, tell)


def test_undo_puts_a_moved_cup_back(rig):
    r = rig({"box": (0.349, 0.182), "cup": (0.55, -0.12), "bottle": (0.66, 0.06)}, wrong=False)
    goals = memory.remember(r.table, lambda text: None)
    r.bodies["cup"].x, r.bodies["cup"].y = 0.60, -0.04
    told = []
    assert put_back(r, goals, told.append) and jobs.rt.at_home(r.w, r.do.act), r.said
    assert not told and np.hypot(r.bodies["cup"].x - 0.55, r.bodies["cup"].y + 0.12) < 0.03, r.said


def test_undo_swaps_two_things_by_moving_one_aside(rig):
    """2027-01-02 사용자: 좁은 탁자에서 되도록 많이 되돌린다. 맞바꾼 자리는 하나를 잠깐 비켜 놓는다."""
    r = rig({"box": (0.349, 0.182), "cup": (0.55, -0.12), "bottle": (0.66, 0.06)}, wrong=False)
    goals = memory.remember(r.table, lambda text: None)
    r.bodies["cup"].x, r.bodies["cup"].y, r.bodies["bottle"].x, r.bodies["bottle"].y = 0.66, 0.06, 0.55, -0.12
    told = []
    assert put_back(r, goals, told.append) and jobs.rt.at_home(r.w, r.do.act)
    assert not told and any("비켜 놓습니다" in x for x in r.said), r.said
    assert np.hypot(r.bodies["cup"].x - 0.55, r.bodies["cup"].y + 0.12) < 0.03 and np.hypot(r.bodies["bottle"].x - 0.66, r.bodies["bottle"].y - 0.06) < 0.03
    assert all(st.cfg["side"]["space"] != memory.C["memory"]["space"] and "roomy" not in st.cfg["side"] for st in (r.table.cup, r.table.bottle))      # 가져다주기의 틈은 그대로


def test_undo_never_moves_away_what_is_already_back(monkeypatch):
    """저장할 때 없던 병을 비켜 놓고 컵을 제자리에 놓았으면, 병을 돌려놓겠다고 그 컵을 다시 치우지 않는다 (시뮬 2027-01-02)."""
    N = type("N", (), {"__init__": lambda s, **k: s.__dict__.update(k)})
    at, asked, said = {"cup": (0.6, -0.1), "bottle": (0.6, 0.05)}, [], []
    side = lambda: N(policy=None, whole=None, search=None, cfg={"side": {"space": 0.01, "tilt": [0]}, "fetch": {"undo": {"near": 0.03}}}, usual={"tilt": [0]}, watch=lambda: "", only=None, noway=True, thing={})  # noqa: E731
    t = N(cup=side(), bottle=side(), got={"cup": {1: 1}, "bottle": {1: 1}}, survey=lambda *a, **k: None)
    key = {id(t.cup): "cup", id(t.bottle): "bottle"}
    for s in (t.cup, t.bottle):
        s.look = lambda k=key[id(s)]: at[k]

    def put_back(st, goal, *_, **__):
        k = key[id(st)]
        o = "bottle" if k == "cup" else "cup"
        asked.append((k, goal))
        if goal == at[o]:
            return "refused", f"원래 자리에 {memory.NAMES[o]}이 있어요"
        at[k] = goal
        return "returned", ""
    monkeypatch.setattr(memory.ft, "put_back", put_back)
    monkeypatch.setattr(memory, "_hides", lambda *_: False)
    monkeypatch.setattr(memory, "_off", lambda *_: 1.0)
    monkeypatch.setattr(memory, "_aside", lambda *_: [(0.5, -0.2)])
    monkeypatch.setattr(memory.side_pick, "post_of", lambda *_: 0)
    assert memory.undo(t, {"cup": (0.6, 0.05)}, lambda s: None, said.append)
    assert at == {"cup": (0.6, 0.05), "bottle": (0.5, -0.2)} and [k for k, _ in asked].count("cup") == 2, (asked, said)


def test_undo_takes_the_widest_way_and_sees_the_upper_arm():
    """틈이 넓은 방향부터 고르고, 손끝 쪽 검사가 모르는 위팔도 본다 (실물 2026-12-31 16:45: 위팔이 병을 침)."""
    from bedside_core.safety import body
    from integrated import room
    sp, c = jobs.rp.side_pick, jobs.rp.top_pick.setup(*copy.deepcopy(FILES), "cup", moves=False)
    spot, box = sp.Spot(0.60, -0.05, 0.065, 0.0, 0.089, -0.005), body.Post("휴지 갑", 0.60, 0.08, 0.06, 0.0, 0.113, 0.06)
    c["others"], ways = [box], sp.ways(sp.Spot(0.60, -0.05, 0.065, 0.0, 0.089, -0.005), c["side"], None, True)
    c["side"].update(roomy=0.015, space=0.005)
    got = room.widest(ways, spot, c)
    assert got and set(got) <= set(ways)
    plain, old = copy.deepcopy(c), (sp.ways, sp.plan, sp.guard)
    del plain["side"]["roomy"]
    with room.opened():
        assert sp.ways is not old[0] and sp.ways(spot, plain["side"], None, True) == ways      # roomy가 없는 설정(가져다주기)은 바꿔 낀 동안에도 그대로
    assert (sp.ways, sp.plan, sp.guard) == old                     # 끝나면 원래 함수로
    links, q = c["limits"]["links"], np.asarray(c["start_joints"], float)
    elbow = jp._joints(q[:2], links)[0][-1]
    post = lambda top: [body.Post("병", elbow[0], elbow[1], 0.03, 0.0, top)]  # noqa: E731
    assert "병" in room.check_arm(q, [q], links, post(elbow[2])) and not room.check_arm(q, [q], links, post(0.05))


def test_saving_does_not_mind_an_unknown_thing_nearby_but_picking_does(rig):
    """실물 2026-12-29 20:14: 저장만 하는데 컵 옆에 모르는 것이 있다며 저장하지 못했다."""
    r = rig({"box": (0.349, 0.182), "cup": (0.55, -0.12), "bottle": (0.66, 0.06)}, wrong=False)
    r.w.bodies.append(sc.Body("arm", 0.55, 0.03, 0.0, [("box", 0.03, 0.03, 0.0, 0.10, (240, 240, 240))]))
    goals = memory.remember(r.table, lambda text: None)
    assert set(goals) == {"cup", "bottle"} and np.hypot(goals["cup"].x - 0.55, goals["cup"].y + 0.12) < 0.01 and not r.w.log
    for st in (r.table.cup, r.table.bottle):
        with pytest.raises(memory.sp.NotYet, match="바로 옆에 손"):
            st.look()


def test_undo_leaves_a_thing_it_cannot_reach_and_says_so(rig):
    """병이 휴지 갑에 붙어 있어 어느 방향으로도 틈 15mm를 지키며 집을 수 없다 (방향 156가지 확인). 기준을 낮추지 않고, 건드리지 않고, 홈에서 알린다."""
    r = rig({"box": (0.36, -0.24), "cup": (0.715, -0.110), "bottle": (0.499, 0.171)}, wrong=False)
    goals = memory.remember(r.table, lambda text: None)
    r.bodies["cup"].x, r.bodies["cup"].y, r.bodies["bottle"].x, r.bodies["bottle"].y = 0.682, -0.118, 0.501, -0.112
    assert put_back(r, goals) and jobs.rt.at_home(r.w, r.do.act)
    assert np.hypot(r.bodies["bottle"].x - 0.501, r.bodies["bottle"].y + 0.112) < 0.005 and any("[병] 못 옮김" in x for x in r.said), r.said
    assert np.hypot(r.bodies["cup"].x - 0.715, r.bodies["cup"].y + 0.110) < 0.03 and np.hypot(r.bodies["box"].x - 0.36, r.bodies["box"].y + 0.24) < 0.005


def test_undo_stops_where_it_is(rig):
    r = rig({"box": (0.349, 0.182), "cup": (0.55, -0.12), "bottle": (0.66, 0.06)}, wrong=False, stop=lambda w: "사람이 말로 멈춤" if len(w.log) >= 2 else "")
    goals = memory.remember(r.table, lambda text: None)
    r.bodies["cup"].x, r.bodies["cup"].y = 0.60, -0.02
    assert put_back(r, goals) is False


# --- 말 (integrated/voice.py) ---
@pytest.mark.parametrize("said,want", [("휴지 줘", ["휴지"]), ("컵 갖다줘", ["컵"]), ("목말라", ["물"]), ("컵에 물 따라 줘", ["물"]), ("물컵 줘", ["컵"]), ("휴지랑 컵 줘", ["휴지", "컵"]), ("충전기 갖다줘", ["충전기"]), ("충전선 줘", ["충전기"]), ("충전기 치워 줘", []),
                                       ("컵 주지 마", []), ("컵 가져가", []), ("아까처럼 컵 놔 줘", []), ("저장해", []), ("점심 뭐 먹지", [])])
def test_only_asking_words_move_the_arm(said, want):
    assert voice.wanted(said) == want


@pytest.mark.parametrize("said,want", [("응", "yes"), ("되돌려", "yes"), ("그렇게 해", "yes"), ("ㅇㅇ", "yes"), ("아니", "no"), ("되돌리지 마", "no"), ("점심 뭐 먹지", "unclear")])
def test_answers(monkeypatch, said, want):
    monkeypatch.setattr(voice.understand, "agree", lambda *a: "unclear")      # LLM을 부르지 않는다
    assert voice.meaning("되돌릴까요?", said) == want


def test_a_cry_for_help_never_moves_the_arm():
    """도와달라는 말은 목소리를 확인하지 않고 온다. 물건 이름이 섞여 있어도 가져다주지 않는다."""
    told = []
    s = N(tell=told.append)
    assert session.Session.once(s, "도와줘 컵 줘", True) is True and told


# --- 환자 카드 (integrated/card.py) ---
@pytest.fixture
def ward(tmp_path, monkeypatch):
    """승우(demo-02)는 금식, 선우(demo-01)는 한도 400ml. 파일 카드로."""
    from bedside_core.config import config_path, load_config
    from bedside_core.store import make_store
    from integrated import card
    import yaml
    monkeypatch.setattr(card, "WAIT_S", 0.0)
    cfg = load_config(config_path(jobs.ROOT, "common.yaml"), config_path(jobs.ROOT, "real.yaml"))
    items = tmp_path / cfg["files"]["items"]
    items.parent.mkdir(parents=True)
    items.write_text((jobs.ROOT / cfg["files"]["items"]).read_text(encoding="utf-8"), encoding="utf-8")
    for pid, npo in (("demo-01", False), ("demo-02", True)):
        p = tmp_path / f"data/patient/{pid}/card.yaml"
        p.parent.mkdir(parents=True)
        p.write_text(yaml.safe_dump({"patient": pid, "npo": npo, "swallow": "normal", "head_up": True, "fluid_limit_ml": 400, "allergies": [], "forbidden": [],
                                     "updated_at": __import__("datetime").datetime(2026, 12, 29)}), encoding="utf-8")
    store = make_store(cfg, tmp_path)
    gate = card.Card(store, cfg["card_max_age_h"], cfg["card_recheck_s"], card.LABELS)
    did, told = [], []

    def job(name, result):
        return lambda: did.append(name) or result

    class W:
        why = ""
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *a: None  # noqa: E731
    do = N(pull=job("휴지", ("done", "")), mug=job("컵", ("done", "")), water=job("물", ("poured", "따르고 컵을 건넸어요")), cable=job("충전기", ("done", "")), home=lambda: "", _use=lambda *a: None)
    desk_ = N(survey=lambda *a, **k: [], told=lambda: "", box=None)
    arm = N(width=lambda: 0.1)
    s = session.Session(arm, {"gripper": {"open_min": 0.08}}, {}, desk_, do, W(), told.append, lambda t: "", 20, card=gate)
    s.tell = told.append
    return N(s=s, who=store.who, store=store, did=did, told=told, do=do, day=__import__("datetime").datetime.now)


def test_a_fasting_patient_gets_tissue_but_no_water(ward):
    ward.who.choose("demo-02")
    assert ward.s.once("물 휴지", False) is True and ward.did == ["휴지"]
    assert any("승우 님, 지금은 금식 중이에요. 물은 가져다드릴 수 없어요" in t for t in ward.told)
    ward.did.clear()
    assert ward.s.fetch(["물"]) is True and ward.did == [] and not ward.s.ok      # run.py 물 (바로 실행)도 같은 길


def test_the_charger_goes_to_a_fasting_patient_but_not_before_approval(ward):
    ward.who.choose("demo-02")
    ward.s.once("충전기", False)
    assert ward.did == ["충전기"] and ward.store.used_ml(ward.day()) == 0
    ward.s.cfgs = {"charger": {"blocked": "승인 전이에요"}}
    ward.s.once("충전기", False)
    assert ward.did == ["충전기"] and any("승인 전이에요. 충전기는 가져다드릴 수 없어요" in t for t in ward.told)


def test_water_counts_until_the_limit(ward):
    ward.who.choose("demo-01")
    for _ in range(3):
        ward.s.once("물", False)
    assert ward.did == ["물", "물"] and ward.store.used_ml(ward.day()) == 400 and any("하루 한도" in t for t in ward.told)


def test_the_limit_is_checked_again_between_two_drinks(ward):
    """한 번에 시킨 것도 하나마다 본다: 200ml를 마신 뒤 물과 컵을 함께 시키면 물만."""
    ward.who.choose("demo-01")
    ward.s.once("물", False)
    ward.did.clear()
    ward.s.once("물 컵", False)
    assert ward.did == ["물"] and not ward.s.ok


def test_no_card_or_a_broken_choice_moves_nothing(ward):
    ward.who.choose("demo-03")                                    # 카드가 없는 환자
    ward.s.once("휴지", False)
    ward.who.path.write_text("깨짐", encoding="utf-8")
    ward.s.once("휴지", False)
    assert ward.did == [] and sum("확인할 수 없어요" in t for t in ward.told) == 2


def test_only_what_was_handed_is_counted(ward):
    from integrated.card import given
    ward.who.choose("demo-01")
    ward.do.water = lambda: ("poured", "따랐지만 컵은 건네지 못함: 길이 없음")
    ward.s.once("물", False)
    assert ward.store.used_ml(ward.day()) == 0
    assert given("halted", "멈춤 (단계: back, 놓음)") and not given("halted", "멈춤 (단계: there)") and not given("missed", "")
    ward.do.water = lambda: ward.who.choose("demo-02") or ("poured", "따르고 컵을 건넸어요")      # 가는 사이에 화면에서 환자를 바꿨다
    ward.s.once("물", False)
    assert any("마신 양을 적지 못했어요" in t for t in ward.told) and ward.store.used_ml(ward.day()) == 0


def test_refusals_can_be_spoken():
    """로봇은 정지어가 든 글을 소리 내지 않는다 (voice.speak)."""
    from bedside_core.dialog.emergency_words import classify
    for why in ("지금은 금식 중이에요", "삼키기 어려운 상태예요", "환자 정보를 확인할 수 없어요", "오늘 400ml를 드셔서 하루 한도 400ml를 넘게 돼요"):
        assert classify(f"승우 님, {why}. 물은 가져다드릴 수 없어요", True) is None


class Seen:
    """음성 자리에 넣어 화면에 알린 것만 적는다."""
    def __init__(self):
        self.shown, self.stop = [], ""
        self.speak = self.aloud = lambda text: None
        self.why = lambda: self.stop
        self.soon = lambda text, s: not self.stop
        self.asked, self.reply = [], True
        self.sure = lambda text, names=(): self.asked.append(text) or self.reply

    def show(self, item="", step="", result="idle", reason=""):
        self.shown.append((item, step, result))


def test_the_screen_follows_each_step(ward):
    v = ward.s.voice = Seen()
    ward.who.choose("demo-01")
    ward.s.once("휴지 줘", True)
    assert v.shown[:2] == [("tissue", "confirm", "running"), ("tissue", "find", "running")] and v.shown[-2:] == [("tissue", "grasp", "running"), ("tissue", "done", "done")]
    v.shown.clear()
    ward.who.choose("demo-02")                                    # 금식
    ward.s.once("물 줘", True)
    assert v.shown == [("water", "safety", "refused")]
    v.shown.clear()
    v.stop = "사람이 말로 멈춤"                                      # 출발하기 전에 멈춤이나 취소
    ward.s.once("휴지 줘", True)
    assert v.shown[-1] == ("tissue", "find", "cancelled") and ward.did == ["휴지"]


def test_a_spoken_word_is_asked_about_first(ward):
    """말은 누구 것이든 들어온다: 물건 이름이 들리면 묻고, 승낙해야 간다. 화면에서 고른 것은 묻지 않는다."""
    v = ward.s.voice = Seen()
    ward.who.choose("demo-01")
    v.reply = False
    ward.s.once("휴지 어디 있지", True)
    assert v.asked == ["휴지 드릴까요?"] and ward.did == [] and v.shown[-1] == ("tissue", "confirm", "cancelled")
    v.reply = True
    ward.s.once("휴지 어디 있지", True)
    assert ward.did == ["휴지"]
    v.asked.clear()
    ward.s.once("컵 줘", "screen")
    assert v.asked == [] and ward.did == ["휴지", "컵"]
    assert ward.s.once("선물 사러 가자", True) is None and v.asked == []
    ward.who.choose("demo-02")                                    # 금식이면 묻지도 않는다
    ward.s.once("물 줘", True)
    assert v.asked == [] and ward.did == ["휴지", "컵"]


@pytest.mark.parametrize("said,want", [("휴지 어디 있지", ["휴지"]), ("컵이랑 물", ["컵", "물"]), ("물컵은", ["컵"]), ("선물 샀어", []), ("물어보고 올게", []), ("휴지 필요없어", []), ("충전기 꽂았어?", []), ("밥 먹자", [])])
def test_words_that_make_the_robot_ask(said, want):
    assert voice.mentioned(said) == want


@pytest.mark.parametrize("said,want", [("응", "yes"), ("응 휴지", "yes"), ("휴지 줘", "yes"), ("그래 갖다줘", "yes"), ("휴지", "unclear"), ("컵 줘", "unclear"), ("물어", "unclear"), ("아니", "no"), ("취소", "no"), ("휴지 안 줘도 돼", "no"), ("점심 뭐 먹지", "unclear")])
def test_spoken_answers_stay_on_this_pc(monkeypatch, said, want):
    monkeypatch.setattr(voice.understand, "agree", lambda *a: pytest.fail("LLM에 보냄"))
    assert voice.answer(said, ["휴지"]) == want


def test_many_ways_to_say_yes_and_talk_beside_the_bed_is_not_one(monkeypatch):
    """"물 드릴까요?"에 "응"만이 아니라 흔한 승낙은 다 듣는다. 옆 대화와 로봇이 한 말은 승낙이 아니다 (2026-12-29 사용자)."""
    monkeypatch.setattr(voice.understand, "agree", lambda *a: pytest.fail("LLM에 보냄"))
    yes = "네|네네|넵|어|웅|그래|그럼요|좋아요|좋지|오케이|OK|콜|당연하지|물론이죠|줘|주세요|네, 주세요|좀 갖다주세요|가져와|응 가져다줘|부탁드려요|마실래|네 물 마실래요|목말라|필요해요|고마워|빨리 줘|아 네|내|물 좀 줘"
    no = "아니|아뇨|괜찮아요|됐어|안 마실래|나중에|이따가 줘|별로|노|고마워 근데 안 마셔|안 필요해"
    other = "네가 마셔|네 시에 와|어디 가|어제 봤어|누가 줘|뭐 줘|줄까 말까|물 드릴까요?|물 가져다드릴게요|물 가져왔어|점심 뭐 먹지|감사합니다|컵 줘|물|좋아하는 거 뭐야|예약했어|어머니"
    for want, said in (("yes", yes), ("no", no), ("unclear", other)):
        assert [t for t in said.split("|") if voice.answer(t, ["물"]) != want] == []


def test_the_voice_program_hears_anyone_without_a_wake_word(tmp_path):
    import yaml
    from bedside_voice.voice_id import load_voice_id
    from bedside_voice.wake import Gate
    from bedside_voice import tts
    to = tmp_path / "ros2_ws/src/bedside_voice/config"
    to.mkdir(parents=True)
    for f in ("voice.yaml", "echo.conf"):
        (to / f).write_text((jobs.ROOT / "ros2_ws/src/bedside_voice/config" / f).read_text(encoding="utf-8"), encoding="utf-8")
    path = voice.open_config(tmp_path)
    c, was = yaml.safe_load(open(path, encoding="utf-8")), yaml.safe_load((to / "voice.yaml").read_text(encoding="utf-8"))
    assert {"네", "줘", "넵"} <= set(c["stt"]["short_answers"]) and load_voice_id(c["voice_id"]) is None and not Gate(c["wake"]).on and c["stop"] == was["stop"] and c["mic"] == was["mic"]
    assert tts.chime_wav(c["tts"]) and (tmp_path / "logs/integrated/echo.conf").exists()


def test_a_halt_is_shown_as_stopped(ward):
    v = ward.s.voice = Seen()
    ward.who.choose("demo-01")
    ward.do.pull = lambda: ("halted", "무언가에 닿은 것 같아요")
    assert ward.s.once("휴지 줘", True) is False and v.shown[-1] == ("tissue", "grasp", "stopped")
    ward.do.pull = lambda: ("missed", "빈손이에요")
    ward.s.once("휴지 줘", True)
    assert v.shown[-1] == ("tissue", "grasp", "failed")


def test_screen_and_program_talk_to_each_other(monkeypatch):
    """진짜 ROS로: 화면이 단계를 보이고, 화면의 [멈춤]과 [취소]가 팔을 세우는 곳까지 온다. 마이크와 로봇은 없다."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("bedside_interfaces.msg")
    import sys
    import threading
    import time
    import yaml
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from integrated import voice
    sys.path.insert(0, str(jobs.ROOT))
    from backend.app.ros_bridge import Bridge
    from backend.app.ros_send import Sender
    from backend.app.state import State
    monkeypatch.setattr(voice.subprocess, "Popen", lambda *a, **k: N(poll=lambda: None, terminate=lambda: None, wait=lambda s: 0))
    v = voice.Voice(jobs.ROOT)
    v.beat = float("inf")
    v.watch = watch = N(why="")
    rclpy.init(args=["--ros-args", "-r", f"__ns:={voice.NAMESPACE}"])
    ex = SingleThreadedExecutor()
    try:
        cfg = yaml.safe_load((jobs.ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))
        state = State(cfg, {k: [k] for k in ("water", "cup", "tissue", "charger")})
        node = Bridge(state)
        send = Sender(node)
        ex.add_node(node)
        threading.Thread(target=ex.spin, daemon=True).start()

        def until(ok):
            end = time.monotonic() + 8
            while not ok() and time.monotonic() < end:
                time.sleep(0.05)
            assert ok(), state.view()
        until(lambda: state.view()["screen"] == "idle" and state.view()["robot"])
        v.mark()
        v.busy = True
        v.show("tissue", "find", "running")
        until(lambda: state.view()["screen"] == "busy")
        send.send("취소")
        until(lambda: watch.why)
        v.mark()
        watch.why = ""
        v.show("tissue", "grasp", "running")
        until(lambda: state.view()["screen"] == "moving" and state.view()["done"] == 4)
        v.aloud("  건네줄 곳으로 가요")
        until(lambda: state.view()["done"] == 5)
        send.send("휴지 줘")
        send.stop()
        until(lambda: watch.why == "사람이 화면에서 멈춤")
        v.show("tissue", "grasp", "stopped")
        until(lambda: state.view()["screen"] == "stopped" and "화면에서 멈춤을 눌렀어요" in state.view()["sub"])
        v.busy = False
        v.show("tissue", "done", "done")
        until(lambda: state.view()["screen"] == "done")
    finally:
        ex.shutdown()
        rclpy.shutdown()
        v.node.context.shutdown()


def test_only_here_a_fallen_cup_is_not_told_apart(rig):
    """통합 프로그램은 누운 컵을 가리지 않는다. 크기로도 거절하지 않으므로 넘어진 컵도 선 컵으로 알고 갈 수 있다 (2026-12-29 사용자 결정). 다른 곳의 판정은 그대로다."""
    r = rig()
    assert all("lying" not in s.pcfg["sizes"]["cup"] for s in (r.table.cup, r.table.bottle, r.table.charger))
    assert "lying" in jobs.rp.load_config(jobs.rp.config_path(stations.rp.ROOT, "perception.yaml"))["objects"]["sizes"]["cup"]
