"""책상 사진에서 멀티탭 찾기. 그린 그림으로 본다. 카메라와 모델 없이 돈다."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "gaze"), str(Path(__file__).resolve().parents[2])]
import desk_seg  # noqa: E402
import strip  # noqa: E402
from backend.app.input import item_of  # noqa: E402


def desk(*strips):
    img = np.full((480, 640, 3), (165, 185, 200), np.uint8)           # 나무
    cv2.circle(img, (300, 150), 60, (215, 212, 210), -1)              # 흰 접시
    for x, y in strips:
        cv2.fillPoly(img, [np.int32(cv2.boxPoints(((x, y), (146, 36), -5)))], (215, 212, 210))
    return img


def test_the_strip_is_added_and_a_wrong_name_on_it_is_dropped():
    wrong, cup = desk_seg.Obj("tissue_box", "휴지", 0.95, (48, 335, 192, 385)), desk_seg.Obj("cup", "컵", 0.9, (10, 100, 60, 170))
    got = strip.added(lambda f: [wrong, cup])(desk((120, 360)))
    assert [o.label for o in got] == ["컵", "멀티탭"] and abs(got[1].box[0] - 47) < 8 and abs(got[1].box[3] - 384) < 8


def test_nothing_is_picked_without_one_clear_strip():
    for img in (desk(), desk((120, 360), (120, 250)), np.zeros((480, 640, 3), np.uint8)):
        assert strip.find(img) is None


def test_the_strip_means_plugging_only_where_that_tile_is():
    box = {"n": 0, "name": strip.NAME, "label": "멀티탭"}
    assert item_of(box, {}, {"plug": ("충전기 꽂기",)}) == "plug" and item_of(box, {}, {"charger": ("충전기",)}) == ""
