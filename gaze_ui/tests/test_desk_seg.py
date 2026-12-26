"""책상 물건 찾기: rfdetr이 이 환경에 없을 때 venvs/detect로 돌리는 길. 모델과 카메라 없이 돈다."""
import sys
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "web"), str(Path(__file__).resolve().parents[2] / "tools/act")]
import desk_seg  # noqa: E402
import eyes  # noqa: E402


def test_rfdetr_from_another_venv(monkeypatch, tmp_path):
    asked, mask = {}, np.zeros((480, 640), bool)
    mask[100:200, 300:400] = True

    class Detr:
        def __init__(self, c):
            asked.update(c)

        def find(self, img, whole=False):
            asked["whole"] = whole
            return [N(label="tissue_box", conf=0.9, mask=mask), N(label="cup", conf=0.6, mask=mask)]
    (tmp_path / "info.json").write_text("{}")
    monkeypatch.setenv("GAZE_SEG_RUN", str(tmp_path))
    monkeypatch.setattr(eyes, "Detr", Detr)
    monkeypatch.setattr(desk_seg.importlib.util, "find_spec", lambda name: None)
    found = desk_seg.make("rfdetr", "")(np.zeros((480, 640, 3), np.uint8))
    assert asked["rfdetr"] == str(tmp_path) and asked["rfdetr_conf"] == 0.75 and asked["whole"] and {"answer_s", "start_s"} <= set(asked)
    assert [(o.label, o.conf) for o in found] == [("휴지", 0.9)] and found[0].box == (300, 100, 399, 199)


def test_default_folder_is_the_chosen_version(monkeypatch, tmp_path):
    monkeypatch.delenv("GAZE_SEG_RUN", raising=False)
    monkeypatch.setattr(desk_seg, "REPO", tmp_path)
    for name in ("objects-rfdetr_v1", "objects-rfdetr_v2", "objects-yolo_v1"):
        (tmp_path / "vision/models" / name).mkdir(parents=True)
        (tmp_path / "vision/models" / name / "info.json").write_text("{}")
    assert desk_seg.find_model("rfdetr").name == "objects-rfdetr_v2" and desk_seg.find_model("yolo").name == "objects-yolo_v1"
