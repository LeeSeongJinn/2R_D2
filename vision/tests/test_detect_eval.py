"""검출기 비교 지표 시험. 모델·카메라 없이 가짜 검출로만 돈다."""
import numpy as np
import pytest

from vision.detection.open_vocab import label_map
from vision.eval.detect_eval import box_iou, image_counts, inner_box_mask, locate, summarize
from vision.settings import load_config

EV = load_config()["detect_eval"]
C = ["cup", "bottle", "tissue_box"]


def det(label, conf=0.9, box=(0, 0, 10, 10), inside=True):
    return {"label": label, "conf": conf, "box": list(box), "inside": inside}


def test_config_runs_cover_every_model_and_prompt():
    for m in EV["models"]:
        if m["kind"] == "coco":
            assert set(label_map(m, None).values()) <= set(C)
        else:
            for p in EV["prompts"].values():
                assert set(label_map(m, p).values()) == set(C)


def test_label_map_rejects_bad_specs():
    with pytest.raises(ValueError):
        label_map({"name": "x", "kind": "sam"}, None)
    with pytest.raises(ValueError, match="프롬프트"):
        label_map({"name": "x", "kind": "yoloe"}, None)
    with pytest.raises(ValueError, match="같은 프롬프트"):
        label_map({"name": "x", "kind": "world"}, {"cup": "cup", "bottle": "cup"})


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert box_iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_counts_hits_false_duplicates_and_outside():
    dets = [det("cup"), det("cup", box=(50, 50, 60, 60)), det("tissue_box", box=(100, 100, 120, 120)),
            det("bottle", inside=False), det("cup", conf=0.1)]
    r = image_counts(dets, {"cup"}, C, conf=0.25, iou=0.5)
    assert r["cup_hit"] == 1 and r["cup_dup"] == 1
    assert r["tissue_box_false"] == 1 and r["bottle_false"] == 0
    assert r["outside"] == 1


def test_one_object_two_names():
    """곽티슈 한 개에 tissue_box와 cup이 같이 붙으면 두 이름 1건 + cup 오검출 1건."""
    dets = [det("tissue_box", box=(0, 0, 100, 100)), det("cup", 0.4, box=(5, 5, 100, 100))]
    r = image_counts(dets, {"tissue_box"}, C, conf=0.25, iou=0.5)
    assert r["two_names"] == 1 and r["cup_false"] == 1 and r["tissue_box_hit"] == 1


def test_summary_and_threshold():
    images = [{"truth": {"cup"}, "dets": [det("cup", 0.3)]},
              {"truth": {"cup", "bottle"}, "dets": [det("cup", 0.8)]},
              {"truth": set(), "dets": [det("cup", 0.6)]}]
    s = summarize(images, C, 0.25, 0.5)
    assert s["cup_recall"] == "2/2" and s["bottle_recall"] == "0/1" and s["tissue_box_recall"] == "0/0"
    assert s["recall_all"] == "2/3" and s["cup_false"] == 1 and s["false_all"] == 1
    s = summarize(images, C, 0.5, 0.5)
    assert s["cup_recall"] == "1/2"


def test_inner_box_is_clipped_to_image():
    m = inner_box_mask([-20, -20, 20, 20], (10, 10))
    assert m.sum() > 0 and m.shape == (10, 10)


def test_locate_prefers_points_above_table():
    """투명 물체: 마스크 대부분이 테이블(0mm)을 비추고 일부만 물체(높이 100). 위치는 물체 쪽."""
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    T = np.diag([1.0, -1.0, -1.0, 1.0])          # 카메라가 아래를 봄, 카메라 z 500 → 베이스 z -500
    T[2, 3] = 500.0                              # 베이스 z = 500 - 카메라 z
    depth = np.full((100, 100), 500.0)          # 테이블 z 0
    depth[40:60, 70:80] = 400.0                 # 물체 윗면 z 100 (오른쪽)
    mask = np.zeros((100, 100), np.uint8)
    mask[20:80, 20:80] = 1
    loc = locate(mask, depth, K, T, table=0.0, above_mm=10)
    assert loc["top_mm"] == pytest.approx(100, abs=1)
    assert loc["xy"][0] > 0                      # 물체가 있는 오른쪽 (카메라 x 양수)
    assert 0 < loc["above_ratio"] < 0.1
    assert locate(np.zeros((100, 100), np.uint8), depth, K, T, 0.0, 10) is None


def test_on_box_and_scoring_with_boxes():
    from vision.eval.detect_eval import on_box, score_label_with_boxes
    assert on_box([10, 10, 20, 20], [0, 0, 30, 30], 0.3)          # 중심이 안
    assert not on_box([100, 100, 120, 120], [0, 0, 30, 30], 0.3)
    gt = {"a": [0, 0, 50, 50], "b": [100, 100, 150, 150]}
    images = [
        {"id": "a", "dets": [det("bottle", 0.5, (5, 5, 45, 45))]},              # 맞음
        {"id": "b", "dets": [det("bottle", 0.5, (300, 300, 340, 340))]},        # 엉뚱한 곳 (컵 위 등)
        {"id": "c", "dets": [det("bottle", 0.5, (0, 0, 10, 10))]},              # 물통 없는 사진
        {"id": "d", "dets": [det("bottle", 0.05, (0, 0, 10, 10))]},             # 기준값 아래
    ]
    s = score_label_with_boxes(images, "bottle", gt, {"standing": ["a"], "lying": ["b", "x"]}, 0.25, 0.3)
    assert s == {"wrong": 2, "standing": "1/1", "lying": "0/1"}
