"""gaze_real.py --publish의 되풀이. 카메라, 화면, 모델 없이 돈다."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaze"))
try:
    import eyetrax  # noqa: F401
except ImportError:                                   # 시선 모델은 여기서 쓰지 않는다
    sys.modules["eyetrax"] = SimpleNamespace(GazeEstimator=object, run_9_point_calibration=None)
    sys.modules["eyetrax.constants"] = SimpleNamespace(LEFT_EYE_INDICES=[], RIGHT_EYE_INDICES=[], MUTUAL_INDICES=[])
try:
    import PIL  # noqa: F401
except ImportError:                                   # 글자 그리기. 시험에서는 바꿔 끼운다
    sys.modules["PIL"] = SimpleNamespace(Image=None, ImageDraw=None, ImageFont=None)
import gaze_real as gr  # noqa: E402


class Desk:
    def shoot(self):
        return np.zeros((480, 640, 3), np.uint8)

    def find(self, frame):
        return [("물통", (300, 200, 340, 300)), ("휴지", (40, 60, 90, 110)), ("리모컨", (600, 470, 639, 479))]


class Eyes:
    def __init__(self, reads):
        self.reads = list(reads)

    def flush(self):
        pass

    def read(self):
        return self.reads.pop(0)


@pytest.fixture
def table():
    return gr.Table((45, 45), (55, 60), [(100, 100), (540, 100), (540, 440), (100, 440)])


def test_sends_names_and_lines(monkeypatch, table):
    _, items, skipped = gr.look(Desk(), table)
    bottle = next(i for i in items if i["name"] == "물통")
    assert "휴지" in {i["name"] for i in skipped}                     # 예 카드 옆이라 고르기에서는 빠지지만 보내기에서는 쓴다
    tissue = next(i for i in skipped if i["name"] == "휴지")
    sent, keys, clock = [], [], [0.0]
    reads = [("ok", bottle["angle"]), ("ok", bottle["angle"]), ("blink", None), ("noface", None), ("ok", tissue["angle"]), ("ok", bottle["angle"])]

    def tick():
        clock[0] += 0.1
        return clock[0]
    monkeypatch.setattr(gr.publish, "send", lambda url, name, **more: sent.append((name, more)) or True)
    monkeypatch.setattr(gr, "show", lambda img: None)
    monkeypatch.setattr(gr, "write", lambda img, texts: img)
    monkeypatch.setattr(gr.cv2, "waitKey", lambda ms: keys.append(0) or (27 if len(keys) == 6 else 255))
    gr.publish_loop(Desk(), Eyes(reads), table, "http://x", every=0.05, clock=tick)
    names = [n for n, _ in sent]
    assert names == ["물통", "물통", "", "휴지", "물통"]                # 깜빡임은 보내지 않는다
    assert sent[2][1] == {} and sent[0][1]["eye"] == [0.225, -0.55, 0.6]
    e, d = np.array(sent[0][1]["eye"]), np.array(sent[0][1]["to"])
    want = np.array([*bottle["xy"], 10]) / 100 - e                    # 물통 가운데 높이 10cm
    assert np.degrees(np.arccos(want @ d / np.linalg.norm(want))) < 0.1


def test_no_more_than_five_a_second(monkeypatch, table):
    sent, n, t = [], [0], [0.0]
    monkeypatch.setattr(gr.publish, "send", lambda url, name, **m: sent.append(name) or True)
    monkeypatch.setattr(gr, "show", lambda img: None)
    monkeypatch.setattr(gr, "write", lambda img, texts: img)

    def key(ms):
        n[0] += 1
        t[0] += 0.03
        return 27 if n[0] >= 100 else 255
    monkeypatch.setattr(gr.cv2, "waitKey", key)
    gr.publish_loop(Desk(), Eyes([("noface", None)] * 100), table, "http://x", clock=lambda: t[0])
    assert 12 <= len(sent) <= 16                                      # 3초
