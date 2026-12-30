"""다른 책상에 있어 잘려 보이는 컵은 무시하고, 우리 책상의 것은 무시하지 않는다. 로봇을 움직이지 않는다."""
import sys
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import spot as sp  # noqa: E402

K, AREA = (400.0, 400.0, 212.0, 120.0), {"area": [0.15, -0.40, 0.96, 0.40]}
T = np.array([[0, -1, 0, 0.5], [-1, 0, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1.0]])      # 책상 위 1m에서 똑바로 내려다본다


def seen(x, y, deep=1.0):
    """로봇 기준 (x, y)에 보이는 것 하나와 그 깊이 사진."""
    d, m = np.zeros((240, 424)), np.zeros((240, 424), bool)
    u, v = int(K[2] + K[0] * -y / 1.0), int(K[3] + K[1] * -(x - 0.5) / 1.0)
    m[max(v - 8, 0):v + 8, max(u - 8, 0):u + 8] = True
    d[m] = deep
    return N(label="cup", conf=0.9, mask=m), d


@pytest.mark.parametrize("x,y,stays", [(0.55, 0.1, True), (0.6, 0.41, True), (0.6, 0.50, False), (0.6, -0.50, False)])
def test_only_things_well_off_the_desk_are_ignored(x, y, stays):
    f, d = seen(x, y)
    assert bool(sp.on_desk([f], d, K, T, AREA)) is stays


def test_a_thing_whose_distance_is_unknown_is_not_ignored():
    f, d = seen(0.6, 0.50, 0.0)
    assert sp.on_desk([f], d, K, T, AREA) == [f]
