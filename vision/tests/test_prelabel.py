"""초벌 라벨 규칙 확인. 로봇·카메라·SAM 불필요."""
import cv2
import numpy as np
import pytest

from vision.dataset import prelabel as P
from vision.tools.prelabel import labelme, wanted

H, W = 480, 848
DESK = (150, 170, 190)      # BGR, 나무색


def scene():
    bg = np.full((H, W, 3), DESK, np.uint8)
    return bg, bg.copy(), np.zeros((H, W)), np.full((H, W), 255, np.uint8)


def hsv(h, s, v):
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_finds_the_four_objects_by_colour():
    bg, img, rise, area = scene()
    img[100:180, 100:150] = hsv(3, 200, 180)        # 컵
    img[200:320, 300:350] = hsv(98, 120, 150)       # 물통
    img[172:198, 305:345] = (235, 235, 235)         # 물통 뚜껑
    img[100:200, 500:600] = hsv(150, 40, 180)       # 곽티슈
    img[400:425, 200:235] = (240, 240, 240)         # 어댑터
    img[410:414, 235:300] = (20, 20, 20)            # 선
    rise[400:425, 200:235] = 20
    s = P.find_seeds(img, bg, area, list(P.CLASSES), rise, area)
    assert set(s) == set(P.CLASSES)
    assert P.iou(s["cup"], rect(100, 100, 150, 180)) > 0.9
    assert P.iou(s["charger"], rect(200, 400, 235, 425)) > 0.8
    assert P.box_of(s["bottle"])[1] < 185           # 뚜껑 포함


def test_only_wanted_names_and_nothing_on_an_empty_desk():
    bg, img, rise, area = scene()
    assert P.find_seeds(img, bg, area, list(P.CLASSES), rise, area) == {}
    img[100:180, 100:150] = hsv(3, 200, 180)
    assert P.find_seeds(img, bg, area, ["bottle"], rise, area) == {}


def test_unlabeled_white_object_is_reported_until_labeled():
    _, img, rise, area = scene()
    img[400:430, 200:235] = (240, 240, 240)
    rise[400:430, 200:235] = 20
    assert P.unlabeled(img, rise, area, {}) > 500
    assert P.unlabeled(img, rise, area, {"charger": P.polygons(rect(200, 400, 235, 430))}) == 0


def test_overlap_goes_to_one_object():
    a, b = rect(100, 100, 200, 200), rect(150, 100, 300, 200)
    out = P.split_overlap({"cup": a, "bottle": b}, {"cup": rect(100, 100, 200, 200), "bottle": rect(200, 100, 300, 200)})
    assert not (out["cup"] & out["bottle"]).any()
    assert ((out["cup"] | out["bottle"]) == (a | b)).all()
    assert out["cup"].sum() == a.sum()


def test_labelme_json_keeps_shape_and_class_order():
    m = rect(10, 20, 60, 90)
    d = labelme("x.png", np.zeros((H, W, 3), np.uint8), {"charger": P.polygons(m)})
    s, = d["shapes"]
    assert (d["imageHeight"], d["imageWidth"], s["label"], s["group_id"]) == (H, W, "charger", 3)
    back = np.zeros((H, W), np.uint8)
    cv2.fillPoly(back, [np.int32(s["points"])], 1)
    assert P.iou(back > 0, m) > 0.98


def test_objects_seen_in_the_photo_replace_the_scene_list():
    meta = {"objects": [{"name": n, "posture": None} for n in P.CLASSES]}
    cfg = {"objects": {"s": {"train_hands/01": [], "train_hands/02": ["cup"], "train_hands/03": ["hand"]}}}
    assert wanted(cfg, "s", "train_hands/01", meta) == []            # 손만 있는 사진: 아무것도 찾지 않는다
    assert wanted(cfg, "s", "train_hands/02", meta) == ["cup"]
    assert wanted(cfg, "s", "train_hands/09", meta) == list(P.CLASSES)
    assert wanted({}, "s", "train_hands/01", meta) == list(P.CLASSES)
    with pytest.raises(ValueError):
        wanted(cfg, "s", "train_hands/03", meta)
