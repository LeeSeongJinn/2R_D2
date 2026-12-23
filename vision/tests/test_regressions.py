import numpy as np
import pytest

from vision.settings import load_config


def test_vision_requires_original_view_before_rotation():
    """An empty retry list must not silently drop the original detection pass."""
    from vision.detection.detector import analyze

    cfg = load_config()

    image = np.zeros((10, 10, 3), dtype=np.uint8)
    for rotations in ([], [90]):
        probe = {**cfg["vision_probe"], "rotations_ccw": rotations}
        with pytest.raises(ValueError, match="rotations_ccw"):
            analyze(None, image, probe)
