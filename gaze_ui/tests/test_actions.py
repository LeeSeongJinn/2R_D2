"""물 따르기, 과자, 위에서 본 화면 (web/actions.py, topview.py, flow.py). 카메라·모델·로봇 없음."""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import actions  # noqa: E402
import flow as fl  # noqa: E402
from confirm import asked  # noqa: E402
from test_flow import AWAY, CUP, NO, TISSUE, YES, look_at, make  # noqa: E402
from topview import top_view  # noqa: E402

NAMES = [["물", "물통", "생수", "물병"], ["컵", "물컵"], ["과자", "막대과자"]]


def item(label, angle):
    return actions.add({"label": label, "angle": angle, "poly": [], "box": [0, 0, 1, 1]})


@pytest.mark.parametrize("label,sent,question,end", [("물통", "물 따르기", "물을 컵에 따라 드릴까요?", "컵에 물을 따랐어요"),
                                                     ("과자", "과자", "과자를 먹여 드릴까요?", "과자를 드렸어요")])
@pytest.mark.parametrize("voice", [False, True])
def test_the_job_is_sent_only_after_yes(label, sent, question, end, voice):
    f, robot, clock = make([item(label, TISSUE), item("컵", CUP)])
    f.mode = "voice" if voice else "gaze"
    assert f.start()[0]
    if voice:
        f.ask_name(next(g for g in NAMES if label in g), clock.t + 1)
    else:
        look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    assert f.state == fl.CONFIRM and f.message.startswith(question) and robot.calls == []
    if voice:                                                   # 음성 모드에서는 눈으로 답하지 않는다
        look_at(f, clock, YES, 3)
        assert robot.calls == []
        f.confirm.step = lambda now, gaze: "yes"
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert robot.calls == [("fetch", sent)] and f.snapshot()["answer"] in ("예", "")
    stop = time.monotonic() + 5
    while f.state == fl.RUN and time.monotonic() < stop:
        clock.t += 0.5
        f.tick({"state": "ok", "angle": AWAY}, True, True)
        time.sleep(0.02)
    assert f.state == fl.DONE and f.message == end


def test_no_sends_nothing_and_is_shown():
    f, robot, clock = make([item("물통", TISSUE)])
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, NO, fl.CONFIRM_HOLD + 0.1)
    assert robot.calls == [] and f.snapshot()["answer"] == "아니오"
    clock.t += fl.ANSWER_S
    assert f.snapshot()["answer"] == ""


def test_words_for_water_and_snack():
    for t in ("물 줘", "물 따라 줘", "물 좀 따라 주세요", "물 마시고 싶어", "물병 줘", "목말라", "목이 말라요"):
        assert asked(t, NAMES)[:1] == ["물"], t
    for t in ("과자 줘", "과자 먹여 줘", "과자 먹고 싶어요"):
        assert asked(t, NAMES)[:1] == ["과자"], t
    for t in ("물 따르지 마", "물 마시기 싫어", "과자 안 먹어", "과자 먹지 마", "물 마시고 싶지 않아", "목 안 말라"):
        assert asked(t, NAMES) == [], t


def test_snack_spot_file(tmp_path):
    p = tmp_path / "s.json"
    assert actions.load_spot(p) is None
    for text, want in (("[10, 20]", [10.0, 20.0]), ("null", None), ("[1]", None), ("x", None)):
        p.write_text(text)
        assert actions.load_spot(p) == want


CORNERS = [[249, 102], [572, 96], [534, 369], [261, 371]]


def to_cm(corners, w=45, d=45):
    cv2 = pytest.importorskip("cv2")
    return cv2.getPerspectiveTransform(np.float32(corners), np.float32([(0, d), (w, d), (w, 0), (0, 0)]))


def at(m, u, v):
    p = np.reshape(m, (3, 3)) @ [u, v, 1.0]
    return p[:2] / p[2], p[2]


def test_top_view_is_square_to_the_desk_and_not_mirrored():
    t = top_view(to_cm(CORNERS), (45, 45), (640, 480))
    p = np.array([at(t["m"], *c)[0] for c in CORNERS])
    side = np.linalg.norm(p - np.roll(p, -1, 0), axis=1)
    assert np.ptp(side) < 0.5                                   # 45x45cm가 정사각형으로
    assert p[0][0] < p[1][0] and p[0][1] < p[3][1]               # 카메라와 같은 방향 (왼쪽은 왼쪽, 위는 위)
    assert ((p > 0) & (p < t["size"])).all()
    assert all(at(t["m"], u, v)[1] > 0 for u in (0, 640) for v in (0, 480))
    back = np.linalg.inv(np.reshape(t["m"], (3, 3)))
    for u, v in ((0, 0), (640, 480), (300, 200)):               # 누른 자리를 카메라 화소로 되돌려도 그대로
        q = at(t["m"], u, v)[0]
        assert np.abs(at(back, *q)[0] - (u, v)).max() < 1e-6


def test_top_view_keeps_a_turned_camera_turned():
    turned = [[480 - v, u] for u, v in CORNERS]
    p = np.array([at(top_view(to_cm(turned), (45, 45), (480, 640))["m"], *c)[0] for c in turned])
    assert p[0][0] > p[3][0] and p[1][1] > p[0][1]


def test_a_camera_too_low_is_not_flattened():
    assert top_view(to_cm([[290, 100], [350, 100], [640, 470], [0, 470]]), (45, 45), (640, 480)) is None
