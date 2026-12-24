"""물건 찾기의 답 풀기와 겹침 정리. 모델 파일과 GPU 없이 돈다."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import eyes  # noqa: E402


def seen(label, conf, y0, y1, x0, x1, shape=(20, 30)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return eyes.Seen(label, conf, [x0, y0, x1, y1], m)


def test_nothing_found_is_an_empty_list():
    assert eyes.unpack([], b"", 480, 848) == []            # 2026-12-24: 빈 테이블 사진에서 프로그램이 죽었다


def test_masks_come_back_the_same():
    a, b = np.random.default_rng(0).random((2, 5, 7)) > 0.5                                       # 35칸: 8로 나누어떨어지지 않는다
    head = [{"label": "cup", "conf": 0.9, "box": [0, 0, 1, 1]}, {"label": "bottle", "conf": 0.8, "box": [1, 1, 2, 2]}]
    got = eyes.unpack(head, np.packbits(a).tobytes() + np.packbits(b).tobytes(), 5, 7)
    assert [s.label for s in got] == ["cup", "bottle"] and (got[0].mask == a).all() and (got[1].mask == b).all()


def test_same_object_twice_keeps_the_surer_one():
    body, cap, other = seen("bottle", 0.8, 0, 20, 0, 10), seen("bottle", 0.9, 0, 5, 0, 10), seen("cup", 0.7, 0, 20, 15, 30)
    assert eyes.distinct([body, cap, other]) == [cap, other]


def test_outside_the_table_is_gray():
    img = np.full((20, 30, 3), 200, np.uint8)
    out = eyes.cover(img, [[5, 5], [15, 5], [15, 15], [5, 15]], 114)
    assert (out[10, 10] == 200).all() and (out[2, 2] == 114).all() and (img == 200).all()


def test_dead_helper_says_why(tmp_path):
    (tmp_path / "info.json").write_text('{"dataset": {"classes": ["cup"], "keep_px": [], "mask_gray": 114}, "train": {}}', encoding="utf-8")
    bad = tmp_path / "python"
    bad.write_text("#!/bin/sh\necho 첫 줄 >&2\necho GPU가 없음 >&2\n", encoding="utf-8")
    bad.chmod(0o755)
    with pytest.raises(RuntimeError, match="GPU가 없음"):
        eyes.Detr({"rfdetr": str(tmp_path), "rfdetr_python": str(bad), "rfdetr_conf": 0.7, "start_s": 10, "answer_s": 1})


def test_settings_name_every_object():
    c = eyes.settings()
    assert set(c["names"]) >= {"bottle", "cup", "tissue_box", "charger"} and 0.59 < c["eyes"]["rfdetr_conf"] <= 0.81
