"""시선 직선으로 고르기 (dialog/gaze_ray.py, desk.py, fsm.py)."""
import json
import math

import numpy as np
import pytest

from bedside_core import desk
from bedside_core.dialog import fsm
from bedside_core.dialog.gaze_ray import RayHistory, angle, rank
from bedside_core.llm.fake import FakeLLM
from test_dialog_commands import GAZE, Store, says

EYE = (0.9, 0.0, 0.6)
RAY = {"same": 0.12, "limit": 0.14, "next": 0.28}
AT = {"1": ("water", (0.5, -0.2, 0.1)), "2": ("tissue", (0.5, 0.2, 0.1)), "3": ("charger", (0.5, 0.0, 0.0))}
OBJS = [fsm.Obj(i, n, 0.9, p) for i, (n, p) in AT.items()]


def to(p, eye=EYE):
    return tuple(b - a for a, b in zip(eye, p))


def test_rank_nearest_first():
    objs = [(i, p) for i, (_, p) in AT.items()]
    assert rank((EYE, to((0.5, -0.19, 0.1))), objs, 0.14, 1.0) == ["1", "3", "2"]
    assert rank((EYE, to((0.5, -0.19, 0.1))), objs, 0.14, 0.14) == ["1"]
    assert rank((EYE, to((0.5, -0.6, 0.1))), objs, 0.14, 1.0) == [] and rank((EYE, (1, 0, 0)), [], 0.14, 1.0) == []
    assert angle((0, 0, 0), (1, 0, 0)) == math.pi and angle((math.nan, 0, 0), (1, 0, 0)) == math.pi


def history(*looks):
    h, t = RayHistory(**GAZE, same=0.12), 0.0
    rng = np.random.default_rng(0)
    for p, s in looks:
        for _ in range(round(s / 0.2)):
            h.add(EYE, np.array(to(p)) + rng.normal(0, 0.01, 3), t)
            t += 0.2
    return h, t


def test_history_picks_the_steady_look():
    a, b = AT["1"][1], AT["2"][1]
    h, t = history((b, 0.4), (a, 2.0))
    o, d = h.pick(t)
    assert o == pytest.approx(EYE) and angle(d, to(a)) < 0.03
    assert history((a, 1.2), (b, 1.2))[0].pick(2.4) is None                 # 둘을 비슷하게 봄
    h, t = history((a, 0.6))
    assert h.pick(t) is None and history((a, 2.0))[0].pick(20.0) is None    # 짧게 봄, 오래됨
    h.add(EYE, (math.nan, 0, 0), 0.0)
    h.add(EYE, (0, 0, 0), 0.0)
    assert len(h.seen) == 3


def dialog(target, objs=OBJS, seconds=2.0):
    t = [0.0]
    d = fsm.Dialog(FakeLLM(), Store(), 10, lambda: t[0], gaze=GAZE, ray=RAY, look_wait_s=3.0)
    d.t = t
    for _ in range(round(seconds / 0.2)):
        d.on_gaze("")
        d.on_ray(EYE, to(target))
        t[0] += 0.2
    d.on_objects(list(objs))
    return d


def test_that_without_a_name_uses_the_line_then_next_candidate():
    d = dialog((0.5, -0.17, 0.1))
    assert says(d.on_utterance("r", "저거 줘")) == ["물 드릴까요?"]
    assert says(d.on_utterance("r", "아니")) == ["충전기 드릴까요?"]
    out = d.on_utterance("r", "응")
    assert [a for a in out if isinstance(a, fsm.Deliver)][0].object_id == "3"


def test_name_wins_over_the_line():
    d = dialog((0.5, -0.17, 0.1))
    for _ in range(10):
        d.on_gaze("tissue")
        d.t[0] += 0.2
    d.on_objects(OBJS)
    assert says(d.on_utterance("r", "저거 줘")) == ["휴지 드릴까요?"]


def test_camera_turns_to_the_line_and_waits():
    d = dialog((0.5, -0.17, 0.1), objs=[])
    out = d.on_utterance("r", "저거 줘")
    assert out[0].ray and angle(out[0].ray[1], to((0.5, -0.17, 0.1))) < 1e-3
    assert d.on_look_done(True) == [] and says(d.on_objects(OBJS)) == ["물 드릴까요?"]
    d = dialog((0.5, -0.17, 0.1), objs=[])
    d.on_utterance("r", "저거 줘")
    assert says(d.on_look_done(False)) == [fsm.ASK_NAME] and d.state == fsm.IDLE
    d.on_objects(OBJS)
    assert says(d.on_utterance("r", "휴지 줘")) == ["휴지 드릴까요?"]         # 이름을 말하면 앞의 시선은 잊는다


def test_objects_without_a_place_or_unknown_are_not_picked():
    odd = [fsm.Obj("7", "water", 0.9), fsm.Obj("8", "knife", 0.9, (0.5, -0.17, 0.1))]
    out = dialog((0.5, -0.17, 0.1), objs=odd).on_utterance("r", "저거 줘")
    assert isinstance(out[0], fsm.Look)


def test_desk_fit_ray_and_file(tmp_path):
    a = math.radians(35)
    t = np.eye(4)
    t[:2, :2], t[:3, 3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], [0.8, -0.2, 0.001]
    pts = np.array([(x, y, 0) for y in (0.45, 0.225, 0) for x in (0, 0.225, 0.45)])
    got, err = desk.fit(pts, pts @ t[:3, :3].T + t[:3, 3])
    assert np.abs(got - t).max() < 1e-9 and err.max() < 1e-9
    for bad in (pts[:2], pts[:3]):                                          # 두 개, 한 줄
        with pytest.raises(ValueError):
            desk.fit(bad, bad)
    eye, thing = np.array([0.225, -0.55, 0.6]), np.array([0.1, 0.3, 0.05])
    o, d = desk.ray(t, eye, thing - eye)
    assert np.linalg.norm(np.cross((t[:3, :3] @ thing + t[:3, 3]) - o, d)) < 1e-9 and np.linalg.norm(d) == pytest.approx(1)
    for bad in (([0, 0], [0, 0, 1]), ([0, 0, 0], [0, 0, 0]), ([0, 0, math.nan], [0, 0, 1])):
        with pytest.raises(ValueError):
            desk.ray(t, *bad)
    f = tmp_path / "d.json"
    assert desk.load(f) is None
    f.write_text(json.dumps({"desk_to_robot": t.tolist()}))
    assert np.allclose(desk.load(f), t)
    f.write_text(json.dumps({"desk_to_robot": (2 * t).tolist()}))
    with pytest.raises(ValueError):
        desk.load(f)


def test_hit_table():
    assert desk.hit((0.9, 0, 0.6), (-0.4, 0.1, -0.6), 0.0) == pytest.approx((0.5, 0.1, 0.0))
    for d in ((1, 0, 0), (0, 0, 1), (1, 0, -0.05), (0, 0, 0), (math.nan, 0, -1)):
        assert desk.hit((0.9, 0, 0.6), d, 0.0) is None
