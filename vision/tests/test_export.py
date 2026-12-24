"""학습 데이터 내보내기와 채점 확인. 모델·GPU 불필요."""
import numpy as np
import pytest

from vision.dataset import export as X
from vision.dataset import score as S

CLASSES = ("cup", "bottle", "tissue_box", "charger")


def sq(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def doc(*shapes):
    return {"imageWidth": 200, "imageHeight": 100,
            "shapes": [{"label": n, "points": p, "group_id": g, "shape_type": "polygon"} for n, p, g in shapes]}


def unrle(r):
    v = np.concatenate([np.full(n, i % 2) for i, n in enumerate(r["counts"])])
    return v.reshape(r["size"], order="F") > 0


def test_same_group_is_one_object_and_others_are_separate():
    items = X.instances(doc(("cup", sq(0, 0, 9, 9), 0), ("cup", sq(20, 0, 29, 9), 0), ("cup", sq(50, 0, 59, 9), None),
                            ("cup", sq(70, 0, 79, 9), None)), CLASSES)
    assert [len(ps) for _, ps in items] == [2, 1, 1]


def test_unknown_name_and_broken_shape_are_refused():
    with pytest.raises(ValueError):
        X.instances(doc(("cupp", sq(0, 0, 9, 9), 0)), CLASSES)
    with pytest.raises(ValueError):
        X.instances(doc(("cup", [[0, 0], [5, 5]], 0)), CLASSES)


def test_object_on_top_keeps_its_pixels():
    items = X.instances(doc(("tissue_box", sq(10, 10, 90, 90), 2), ("charger", sq(30, 30, 50, 50), 3)), CLASSES)
    ms = dict(X.masks(items, (100, 200)))
    assert ms[3].sum() == 21 * 21
    assert not (ms[2] & ms[3]).any()
    assert ms[2].sum() == 81 * 81 - 21 * 21


def test_coco_mask_survives_with_a_hole_and_at_the_corner():
    m = np.zeros((100, 200), bool)
    m[0:40, 0:60] = True
    m[10:20, 10:20] = False
    d = X.coco([("a.png", 200, 100, [(3, m)])], CLASSES)
    a, = d["annotations"]
    assert (unrle(a["segmentation"]) == m).all()
    assert (a["category_id"], a["bbox"], a["area"]) == (4, [0, 0, 60, 40], int(m.sum()))
    assert [c["name"] for c in d["categories"]] == list(CLASSES)


def test_yolo_line_is_normalized():
    v = X.yolo_line(1, [np.array(sq(20, 10, 100, 50), float)], 200, 100).split()
    assert v[0] == "1"
    assert [float(x) for x in v[1:5]] == [0.1, 0.1, 0.5, 0.1]


def test_split_takes_the_last_block_of_each_scene():
    names = [f"s__train_mix_{i:02d}" for i in range(1, 11)] + ["s__train_cup_01"]
    tr, va = X.split(names, 0.15)
    assert va == ["s__train_mix_09", "s__train_mix_10"]
    assert "s__train_cup_01" in tr and not set(tr) & set(va)


def test_score_counts_hits_misses_and_wrong_ones():
    a, b = np.zeros((50, 50), bool), np.zeros((50, 50), bool)
    a[:20, :20] = b[30:, 30:] = True
    truth = [(0, a), (1, b)]
    s = S.summarize([("x", truth, [(0, 0.9, a), (0, 0.8, a), (3, 0.7, b), (1, 0.3, b)])], CLASSES, 0.5)
    c = s["classes"]
    assert (c["cup"]["found"], c["cup"]["wrong"], c["cup"]["iou"]) == (1, 1, 1.0)
    assert (c["bottle"]["found"], c["bottle"]["total"]) == (0, 1)      # 점수 0.3은 기준 0.5 아래
    assert c["charger"]["wrong"] == 1
    assert set(s["bad"]["x"]) == {"cup 엉뚱함", "bottle 놓침", "charger 엉뚱함"}


def test_photos_used_for_training_cannot_be_scored():
    ds = {"classes": ["cup"], "keep_px": [[0, 0]], "mask_gray": 114, "train_sessions": ["a"], "val_names": ["a__cup_10"]}
    assert S.unfair(ds, ds) is None
    assert S.unfair(ds, {**ds, "val_names": ["b_val__cup_01"]}) is None
    assert "1장" in S.unfair(ds, {**ds, "val_names": ["a__cup_10", "a__cup_01"]})
    assert S.unfair(ds, {**ds, "classes": ["bottle"]})
    assert S.unfair(ds, {**ds, "keep_px": [[1, 1]]})
