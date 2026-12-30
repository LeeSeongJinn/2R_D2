"""책상 카메라 과자 촬영 (vision/tools/desk_photos.py). 카메라와 창 없이 그린 책상으로."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vision/tools"))
import desk_photos as D  # noqa: E402

C = yaml.safe_load((ROOT / "tools/config/snack_desk_photos.yaml").read_text(encoding="utf-8"))
TABLE = D.Table([45.0, 45.0], [[100, 100], [400, 100], [420, 400], [80, 400]])


def desk(at=None, light=0):
    img = np.full((480, 640, 3), 120 + light, np.uint8)
    if at:
        x, y = TABLE.px([(at[0] * 45, at[1] * 45)])[0]
        cv2.rectangle(img, (int(x) - 15, int(y) - 5), (int(x) + 15, int(y) + 5), (40, 120, 200), -1)
    return img


@pytest.fixture
def s(tmp_path):
    s = D.Session(tmp_path, C, TABLE, lambda: s.now, sleep=lambda t: None)
    s.now = desk()
    return s


def test_forty_photos_and_an_empty_desk(s):
    assert len(s.todo) == 41 and s.shot[0] == 0


def test_corners_are_the_same_points_as_the_gaze_table():
    sys.path.insert(0, str(ROOT / "backend/gaze"))
    import gaze_real
    g = gaze_real.Table([45.0, 45.0], [55.0, 60.0], [[100, 100], [400, 100], [420, 400], [80, 400]])
    for p in ((0, 0), (45, 45), (10, 30)):
        assert np.abs(TABLE.px([p])[0] - g.px(*p)).max() <= 1.0      # 그쪽은 화소를 정수로 버린다


def test_every_guide_is_in_the_kept_part():
    out = TABLE.outside((480, 640), C["margin_cm"])
    for _, _, at, turn in D.shots(C)[1:]:
        for x, y in D.spot(TABLE, C, at, turn):
            assert not out[int(y), int(x)]


def test_a_photo_hides_what_is_off_the_desk(s, tmp_path):
    s.press(" ")
    img = cv2.imread(str(tmp_path / "place0/01/color.png"))
    assert (img[0, 0] == D.GRAY).all() and (img[250, 250] == 120).all()
    assert json.loads((tmp_path / "place0/01/meta.json").read_text())["objects"] == [] and s.shot[0] == 1


def test_snack_must_be_on_the_line_unless_pressed_again(s, tmp_path):
    s.press(" ")
    s.press(" ")                                             # 과자를 놓지 않았다
    assert "안 보여요" in s.note and s.shot[:2] == (1, 1)
    s.now = desk(C["places"][1])                             # 다른 자리에 놓았다
    s.press("n"), s.todo.insert(0, D.shots(C)[1])
    s.press(" ")
    assert "안 보여요" in s.note
    s.press(" ")                                             # 한 번 더: 사람이 맞다고 했다
    assert (tmp_path / "place1/01/color.png").exists()


def test_snack_is_seen_even_when_the_light_changes(s, tmp_path):
    s.press(" ")
    s.now = desk(s.shot[2], light=25)
    s.press(" ")
    m = json.loads((tmp_path / "place1/01/meta.json").read_text())
    assert m["objects"][0]["name"] == "snack" and m["place"] == {"at": C["places"][0], "turn": 0}
    assert np.allclose(m["snack_px"], TABLE.px([(22.5, 22.5)])[0], atol=0.1)


def test_moving_hand_is_not_saved(s):
    frames = iter([desk(), 255 - desk()])
    s.shoot = lambda: next(frames)
    s.press(" ")
    assert "움직이고" in s.note and s.shot[0] == 0


def test_back_removes_only_the_last_one_and_the_rest_goes_on_later(s, tmp_path):
    s.press(" ")
    for _ in range(2):
        s.now = desk(s.shot[2])
        s.press(" ")
    s.press("b"), s.press("b")
    assert "지울 사진이 없어요" in s.note and s.shot[:2] == (1, 2) and (tmp_path / "place1/01").exists() and not (tmp_path / "place1/02").exists()
    assert D.Session(tmp_path, C, TABLE, None).shot[:2] == (1, 2)


def test_half_written_photo_is_taken_again(tmp_path):
    (tmp_path / "place0/01_partial").mkdir(parents=True)
    assert D.left(tmp_path, C)[0][0] == 0


def test_window_shows_the_guide(s):
    s.press(" ")
    assert D.view(desk(), s).shape == (720, 960, 3)


def test_photos_go_to_the_main_checkout():
    assert (D.main_folder() / ".git").is_dir()
