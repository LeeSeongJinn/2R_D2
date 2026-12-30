"""실시간 과자 찾기 창 (tools/probe/snack_live.py). 카메라, 모델, 로봇 없이 계산과 그림만 본다."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/probe"), str(ROOT / "tools/act"), str(ROOT / "tools/tests")]
import snack_live as t  # noqa: E402
from test_snack_photos import setup  # noqa: E402

AREA = {"min": [0.40, -0.16], "max": [0.55, 0.05]}


def scene(at=(0.47, -0.05)):
    f = setup(at)
    img, mm, _ = f.cam.read()
    K, T = f.eye(f.arm.joints())
    return img, mm, K, T, (img == (40, 80, 160)).all(2)


def test_the_spot_is_where_the_snack_stands():
    _, mm, K, T, mask = scene()
    assert np.linalg.norm(t.spot(mask, mm, K, T) - [0.47, -0.05]) < 0.01
    assert t.spot(np.zeros_like(mask), mm, K, T) is None


def test_the_window_shows_fresh_results_only():
    img, _, K, T, mask = scene()
    s = SimpleNamespace(label="snack", conf=0.9, mask=mask, box=[300, 200, 340, 240])
    new = t.paint(img, (time.monotonic(), [s], [np.array([0.47, -0.05])]), 0.5, K, T, AREA, 9.0)
    old = t.paint(img, (time.monotonic() - 2, [s], [None]), 0.5, K, T, AREA, 9.0)
    yellow = lambda a: int((a == (0, 255, 255)).all(2).sum())  # noqa: E731
    assert yellow(new) > 50 and yellow(old) == 0


def test_no_robot_means_no_spot_but_still_a_picture():
    def off():
        raise SystemExit("관절값이 오지 않습니다")
    v = t.View(SimpleNamespace(k=(612.0, 612.0, 424.0, 240.0)), off, None, 0.2, None)
    time.sleep(0.05)
    K, T = v.eye(v.joints())
    assert T is None and t.paint(np.zeros((480, 848, 3), np.uint8), None, 0.5, K, T, AREA, 0.0).any()
