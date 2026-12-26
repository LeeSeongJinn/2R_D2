"""pick.py --target의 마스크: 고른 종류만 합쳐 원본 크기로 돌려준다. 모델 없이 돈다."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import yolo_mask  # noqa: E402


class Fake:
    def detect(self, bgr, whole=False):
        self.asked = (bgr.shape, whole)
        a, b = np.zeros((480, 848), bool), np.zeros((480, 848), bool)
        a[100:200, 100:200], b[300:400, 300:400] = True, True
        return [("cup", 0.9, a), ("bottle", 0.9, b)]


def test_only_the_target_in_the_original_size():
    d = Fake()
    mask = yolo_mask.target_mask(d, np.zeros((960, 1696, 3), np.uint8), "cup", close=False)
    assert d.asked == ((480, 848, 3), False) and mask.shape == (960, 1696) and mask[300, 300] and not mask[700, 700]
    assert not yolo_mask.target_mask(d, np.zeros((480, 848, 3), np.uint8), "charger", close=True).any() and d.asked[1] is True
