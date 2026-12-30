"""새 촬영을 예전 데이터셋에 합치기 (tools/join_dataset.py)."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import join_dataset as J  # noqa: E402

CATS = lambda *n: [{"id": i, "name": x} for i, x in enumerate(n, 1)]  # noqa: E731


def test_numbers_do_not_clash_and_old_classes_keep_theirs():
    new = {"images": [{"id": 1, "file_name": "n"}], "annotations": [{"id": 1, "image_id": 1, "category_id": 3}], "categories": CATS("cup", "bottle", "snack")}
    old = {"images": [{"id": 1, "file_name": "o"}], "annotations": [{"id": 1, "image_id": 1, "category_id": 2}], "categories": CATS("cup", "bottle")}
    d = J.join(new, old, ["cup", "bottle", "snack"])
    assert len({i["id"] for i in d["images"]}) == 2 and len({a["id"] for a in d["annotations"]}) == 2
    name = {i["id"]: i["file_name"] for i in d["images"]}
    assert {(name[a["image_id"]], a["category_id"]) for a in d["annotations"]} == {("n", 3), ("o", 2)}
    with pytest.raises(SystemExit):
        J.join(new, {**old, "categories": CATS("bottle", "cup")}, ["cup", "bottle", "snack"])


def test_held_place_only_goes_to_val_and_unknown_things_stop(tmp_path):
    (tmp_path / "s").mkdir()
    (tmp_path / "dst").mkdir()

    def photo(stem, label):
        cv2.imwrite(str(tmp_path / "s" / f"{stem}.png"), np.zeros((40, 60, 3), np.uint8))
        shape = {"label": label, "points": [[5, 5], [30, 5], [30, 30]], "group_id": 1, "shape_type": "polygon"}
        (tmp_path / "s" / f"{stem}.json").write_text(json.dumps({"shapes": [shape], "imageWidth": 60, "imageHeight": 40}))
    photo("place1_01", "snack"), photo("place8_01", "snack")
    go = lambda part: [e[0] for e in J.entries(tmp_path, "s", "place8", part, ["cup", "snack"], tmp_path / "dst", hashlib.sha256())]  # noqa: E731
    assert go("train") == ["s__place1_01.png"] and go("val") == ["s__place8_01.png"]
    photo("place2_01", "bottle")
    with pytest.raises(SystemExit):
        go("train")
