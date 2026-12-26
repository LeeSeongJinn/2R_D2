"""자동 연속 촬영 시험. 카메라·ROS·로봇 없이 가짜 영상으로만 돈다."""
import numpy as np
import pytest

from vision.capture.auto import FILL, AutoSession, MaskedSource
from vision.dataset import scene_io as io
from vision.settings import load_config

CAP = load_config()["capture"]
A = CAP["auto"]
SPEC = io.scene_specs({**CAP, "scenes": A["scenes"]})["train_charger"]


class Desk:
    """848x480 책상. box: 물건 왼쪽 위 (x, y). 매 프레임 잡음, light: 전체 밝기."""
    kind = "fake"

    def __init__(self):
        self.box, self.light, self.r, self.during = (250, 250), 0, np.random.default_rng(0), None
        self.n, self.size = 0, 40                      # 충전기 크기 정도

    def read(self):
        self.n += 1
        if self.during and self.n >= self.during[0]:
            self.box = self.during[1]
        img = np.full((480, 848, 3), 160, np.int16)
        if self.box:
            x, y = self.box
            img[y:y + self.size, x:x + self.size] = 225
        img = img + self.light + self.r.normal(0, 4, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), np.full((480, 848), 500, np.uint16)

    def camera(self):
        return {"source": "fake", "K": [[600, 0, 424], [0, 600, 240], [0, 0, 1]], "dist": [0] * 5,
                "depth_scale_m": 0.001}

    def close(self):
        pass


@pytest.fixture
def desk(tmp_path):
    d = Desk()
    s = AutoSession(MaskedSource(d, A["keep_px"]), CAP, SPEC, tmp_path, "t")
    clock = [0.0]

    def run(sec):
        out = []
        for _ in range(int(sec * 10)):
            clock[0] += 0.1
            out.append(s.tick(clock[0])[0])
        return out
    return d, s, run


def test_starts_paused_and_saves_once_per_layout(desk):
    d, s, run = desk
    assert set(run(3)) == {"paused"}
    s.toggle()
    assert run(5).count("saved") == 1
    d.box = (270, 250)                                 # 충전기를 20px 옮김
    assert run(5).count("saved") == 1
    assert [p.name for p in s.taken] == ["01", "02"]


def test_no_shot_while_moving_even_slowly(desk):
    d, s, run = desk
    s.toggle()
    for i in range(40):
        d.box = (100 + 4 * i, 300)
        assert "saved" not in run(0.1)
    assert run(2).count("saved") == 1


def test_brightness_change_is_not_a_new_layout(desk):
    d, s, run = desk
    s.toggle()
    run(3)
    d.light = 20
    assert "saved" not in run(3)
    s.trigger.force()                                  # F 키
    assert run(3).count("saved") == 1


def test_movement_during_the_shot_is_discarded(desk, tmp_path):
    d, s, run = desk
    s.toggle()
    run(0.9)
    d.during = (d.n + 5, (350, 300))                   # 찍는 도중에 물건이 옮겨짐
    states = run(0.4)
    assert "disturbed" in states and "saved" not in states
    assert io.shot_dirs(tmp_path, "t", "train_charger") == []


def test_undo_removes_only_shots_of_this_run(desk, tmp_path):
    d, s, run = desk
    assert s.undo() is None
    s.toggle()
    run(3)
    assert s.undo().name == "01"
    assert io.shot_dirs(tmp_path, "t", "train_charger") == []
    assert "saved" not in run(3) and s.undo() is None  # 지운 배치를 바로 다시 찍지 않는다


def test_outside_of_the_desk_is_hidden_in_the_saved_photo(desk):
    d, s, run = desk
    s.toggle()
    run(3)
    c = io.load_capture(s.taken[0])
    assert (c.color[100:200, :90] == FILL).all() and (c.color[:, 700:] == FILL).all()
    assert (c.color[250:290, 250:290] > 200).all()
    assert c.meta["camera"]["color_keep_px"] == A["keep_px"] and c.meta["quality"]["valid_depth"] == 1


def test_hands_scene_shoots_a_trembling_hand_but_not_the_empty_desk_again(tmp_path):
    spec = io.scene_specs({**CAP, "scenes": A["scenes"]})["train_hands"]
    d, clock = Desk(), [0.0]
    d.box, d.size = None, 100                                  # 손 크기 정도

    def session():
        s = AutoSession(MaskedSource(d, A["keep_px"]), CAP, spec, tmp_path, "t")
        s.toggle()
        return s

    def run(s, sec, hand=None):
        out = []
        for i in range(int(sec * 30)):
            clock[0] += 1 / 30
            d.box = hand and (hand[0] + i % 3, hand[1])        # 손이 2px씩 떨림
            out.append(s.tick(clock[0])[0])
        return out.count("saved")
    s = session()
    assert run(s, 2) == 1                                      # 빈 책상은 한 번만
    assert run(s, 2, (250, 250)) == 1 and run(s, 2) == 0
    assert run(s, 2, (350, 300)) == 1 and run(s, 2) == 0
    s = session()                                              # 껐다 켜도
    assert run(s, 2) == 0 and run(s, 2, (200, 350)) == 1
