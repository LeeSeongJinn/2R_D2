"""꽂기 자리 재기 (tools/probe/plug_points.py). 로봇 없이 계산만 본다."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from test_clutter import fs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
import plug_points as pp  # noqa: E402

from bedside_robot import plug, top_pick  # noqa: E402

CFG = fs.thing_config("adapter", moves=False)
LINKS = CFG["limits"]["links"]


def with_places(holder=(0.43, 0.17, 0.065, 1.57), socket=(0.43, -0.10, 0.065, 1.57)):
    c = copy.deepcopy(CFG)
    c["things"]["adapter"]["plug"].update(holder=list(holder), socket=list(socket), strip=[0.43, -0.10, 0.1, 0.03, 0.0])
    return c


def held(place, c):
    """그 자리의 어댑터를 쥐었을 때의 관절."""
    s = plug.spot_of(c["things"]["adapter"], place)
    return top_pick.plan(s, c["things"]["adapter"], c).legs["near"][-1]


def test_measuring_the_grasp_gives_back_the_place():
    c = with_places(holder=(0.44, 0.12, 0.055, 0.9))
    got = pp.measure([held("holder", c)] * 5, LINKS)
    assert np.allclose(got[:3], [0.44, 0.12, 0.055], atol=5e-4) and abs((got[3] - 0.9 + math.pi / 2) % math.pi - math.pi / 2) < 1e-3


def test_leaning_or_moving_is_refused():
    q = held("holder", with_places())
    lean = q + [0, 0, 0, 0, math.radians(5), 0]
    with pytest.raises(ValueError, match="기울"):
        pp.measure([lean] * 3, LINKS)
    with pytest.raises(ValueError, match="움직"):
        pp.measure([q, q + [0.01, 0, 0, 0, 0, 0]], LINKS)


def test_check_tells_whether_the_arm_can_do_it():
    empty = with_places()
    empty["things"]["adapter"]["plug"]["socket"] = None
    assert "재지 않았" in pp.check(empty)
    assert pp.check(CFG) == ""                                 # 2026-12-29에 잰 자리
    assert pp.check(with_places()) == ""
    assert pp.check(with_places(socket=(0.80, -0.10, 0.065, 1.57))) != ""
    assert "가까워요" in pp.check(with_places(socket=(0.43, 0.12, 0.065, 1.57)))


def test_the_tool_cannot_move_the_robot():
    text = Path(pp.__file__).read_text(encoding="utf-8")
    assert "이 스크립트는 로봇을 움직이지 않는다" in text.splitlines()[0]
    assert not any(w in text for w in ("start_path", "movej", "movel", "ActArm", "Rg2", "open_gripper", "close_gripper"))
