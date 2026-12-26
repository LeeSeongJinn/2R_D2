"""검출기: 잘못된 모델·영상은 거부하고, 학습 때처럼 화면 밖을 가린다. 모델 없이 확인한다."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
from bedside_perception.detector import Detector  # noqa: E402

KEEP = [[125, 0], [530, 0], [625, 480], [0, 480]]


def model_dir(tmp_path, kind="yolo"):
    (tmp_path / "best.pt").write_bytes(b"weights")
    (tmp_path / "info.json").write_text(json.dumps({
        "kind": kind, "weights": "best.pt", "train": {"imgsz": 864, "weights": "RFDETRSegSmall"},
        "dataset": {"classes": ["cup", "bottle"], "keep_px": KEEP, "mask_gray": 114}}), encoding="utf-8")
    return tmp_path


class FakeModel:
    def __init__(self):
        self.seen = []

    def __call__(self, image, imgsz, conf):
        self.seen.append((image.copy(), imgsz, conf))
        return [(1, 0.9, np.zeros((480, 848), bool))]


def test_outside_of_keep_area_is_gray_and_class_names_are_returned(tmp_path):
    model = FakeModel()
    detector = Detector(model_dir(tmp_path), 0.5, model=model)
    image = np.zeros((480, 848, 3), np.uint8)
    out = detector.detect(image)
    seen, imgsz, conf = model.seen[0]
    assert (seen[10, 800] == 114).all() and (seen[240, 300] == 0).all()
    assert (imgsz, conf) == (864, 0.5) and out[0][:2] == ("bottle", 0.9)
    assert not image.any()                        # 받은 영상은 바꾸지 않는다
    assert len(detector.sha256) == 64


def test_other_image_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="848"):
        Detector(model_dir(tmp_path), 0.5, model=FakeModel()).detect(np.zeros((720, 1280, 3), np.uint8))


def test_other_kind_of_model_is_refused(tmp_path):
    with pytest.raises(ValueError, match="yolo"):
        Detector(model_dir(tmp_path, "onnx"), 0.5, model=FakeModel())


def test_rfdetr_gets_rgb_and_drops_low_scores(tmp_path, monkeypatch):
    seen = {}

    class Net:
        class_names = ["cup", "bottle"]

        @classmethod
        def from_checkpoint(cls, path, device):
            seen["weights"] = path
            return cls()

        def predict(self, image, threshold, include_source_image):
            seen.update(image=image.copy(), threshold=threshold)
            return SimpleNamespace(mask=np.ones((2, 480, 848), bool), class_id=[1, 7], confidence=[0.9, 0.9])

    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSegSmall=Net))
    detector = Detector(model_dir(tmp_path, "rfdetr"), 0.75)
    bgr = np.zeros((480, 848, 3), np.uint8)
    bgr[..., 0] = 200                                            # 파랑
    out = detector.detect(bgr)
    assert seen["image"][240, 300].tolist() == [0, 0, 200] and seen["threshold"] == 0.75
    assert [(n, s) for n, s, _ in out] == [("bottle", 0.9)]      # 목록에 없는 번호는 뺀다


def test_whole_picture_of_another_camera_is_used_as_it_is(tmp_path):
    """책상 카메라: 손목 카메라의 크기와 가릴 곳을 쓰지 않는다."""
    model = FakeModel()
    detector = Detector(model_dir(tmp_path), 0.5, model=model)
    detector.detect(np.zeros((480, 640, 3), np.uint8), whole=True)
    assert model.seen[0][0].shape == (480, 640, 3) and not model.seen[0][0].any()
