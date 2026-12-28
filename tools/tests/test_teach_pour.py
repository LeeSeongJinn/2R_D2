"""tools/act/teach_pour.py: 사람이 끌어 놓은 세 자세에서 값을 뽑아 붓기에 쓴다. 가짜 팔만 쓴다."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import pour_trial as pt  # noqa: E402
import teach_pour as tp  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

pour, D = pt.pour, math.radians


@pytest.fixture(scope="module")
def person():
    """사람이 놓을 자세: 계산한 길에서 뽑되, 붓기 시작은 6cm 옆, 입구는 컵 가운데에서 2cm 옆, 70도."""
    cfg = pt.config("mock", 70, True)
    cfg["side"]["pour"].update(aim=[0.0, -0.02], start=[0.0, -0.06, 0.03], az=D(50))
    st, w = pt.mock_station(cfg)
    st.watch = lambda: ""
    t = pt.Trial(st, None)
    spot, plan = t.measure()
    way = t._pour_way(spot, plan)
    assert way.moved
    return plan.legs["near"][-1], way.tilt[0], way.tilt[-1], spot, plan, way


def azimuth(q):
    r = joint_path.frame(q, pt.config("mock", None, True)["limits"]["links"])[1]
    return math.atan2(r[1, 2], r[0, 2])


def teach(person, shake=0.0, places=None):
    cfg = pt.config("mock", None, True)
    st, w = pt.mock_station(cfg)
    st.watch, sent = (lambda: ""), []
    start_path = w.start_path
    w.start_path = lambda *a: sent.append(a) or start_path(*a)
    poses = iter(places or person[:3])

    def ask(text, show):
        show()
        if text[0] in "134":
            w.q = np.array(next(poses), float) + shake * np.array([1, -1, 1, -1, 1, -1])
        if text[0] == "5":
            w.q = np.array(person[0], float)
        return ""
    t = tp.Teach(pt.Trial(st, None), ask, say=lambda s: None)
    return t, w, sent


def test_the_three_poses_come_back_and_the_arm_is_never_commanded(person):
    t, w, sent = teach(person)
    got, notes, spot = t.run()
    t.put_down()
    assert sent == [] and w.width() == 0.1
    assert got["pick"]["tilt"] == pytest.approx(person[4].tilt, abs=0.01)
    p = got["pour"]
    assert p["angle"] == pytest.approx(D(70), abs=0.02) and p["side"] == person[5].side
    assert np.allclose(p["aim"], [0.0, -0.02], atol=0.004) and np.allclose(p["start"], [0.0, -0.06, 0.03], atol=0.004)
    assert p["az"] == pytest.approx(azimuth(person[2]) - math.atan2(0.20, 0.60), abs=0.02) and 0.018 < p["above"] < 0.028      # 비뚤게 잡은 병은 손가락에 맞춰 돈다고 보아 5mm쯤 높게 나온다


def test_the_taught_values_drive_the_whole_trial(person, tmp_path):
    t, *_ = teach(person)
    got, _, spot = t.run()
    cfg = pt.config("mock", None, True, taught=got)
    st, w = pt.mock_station(cfg)
    st.watch = lambda: ""
    trial = pt.Trial(st, lambda text: "", say=lambda s: None, out=tmp_path)
    assert trial.once()[0] == "poured"
    b, way = w.bodies[0], trial.pouring.p
    assert way.moved and np.hypot(b.x - 0.60, b.y) < 0.006
    assert np.hypot(*(way.mouth[:2] - person[5].mouth[:2])) < 0.006
    assert abs(azimuth(way.tilt[-1]) - azimuth(person[2])) < D(16)                              # 막히면 손을 15도까지 돌려 본다
    axis = pour.mouth_in_hand(trial.run.spot, trial.run.p.legs["up"][0], st.links)[1]
    assert pour.lean(way.tilt[-1], axis, st.links) == pytest.approx(D(70), abs=0.02)
    lim = cfg["limits"]
    assert joint_path.check(way.tilt[0], way.tilt[1:], lim) == ""


def test_a_small_shake_and_lean_of_the_hand_are_straightened(person):
    clean = teach(person)[0].run()[0]
    shaken, notes, _ = teach(person, shake=D(0.4))[0].run()
    assert any("똑바로" in n or "가운데로" in n for n in notes)
    assert shaken["pick"]["turn"] == pytest.approx(clean["pick"]["turn"], abs=0.002)            # 옆면에 맞춘 방향은 그대로


@pytest.mark.parametrize("order,said", [((0, 2, 1), "세워"), ((0, 1, 1.5), "기울여"), ((1, 1, 2), "잡히지 않았어요")])
def test_wrong_poses_are_refused(person, order, said):
    g, s, e = person[:3]
    at = {0: g, 1: s, 2: e, 1.5: s + [0, 0, 0, 0, 0, D(5)]}
    with pytest.raises(ValueError, match=said):
        teach(person, places=[at[k] for k in order])[0].run()


def test_limits_are_not_loosened(person):
    got = teach(person)[0].run()[0]
    got["pour"].update(angle=3.0, above=0.0)
    a, b = pt.config("mock", None, True), pt.config("mock", None, True, taught=got)
    for k in ("limits", "speed", "force", "body"):
        assert a[k] == b[k]
    sa, sb = a["side"], b["side"]
    assert sb["pour"]["angle"] == sa["pour"]["angle"] and sb["pour"]["above"] == sa["pour"]["above"]
    assert sb["turn"] - sb["spread"] == pytest.approx(sa["turn"] - sa["spread"]) and sb["turn"] + sb["past"] == pytest.approx(sa["turn"] + sa["past"])


def test_saving_keeps_the_values_used_before(tmp_path):
    new, old = tmp_path / "c/t.yaml", tmp_path / "o/b.yaml"
    tp.save({"a": 1}, new, old)
    assert not old.exists()
    tp.save({"a": 2}, new, old)
    assert pt.rp.load_config(old) == {"a": 1} and pt.rp.load_config(new) == {"a": 2}
