"""pick.py --target이 부른다 (venvs/detect). 로봇을 움직이지 않는다.
사진에서 고른 종류의 마스크를 모두 합쳐 저장한다.  yolo_mask.py <사진> <종류> <저장할 .npy> [--close]

파일 이름과 달리 모델은 RF-DETR이다. 폴더와 기준값은 tools/config/pick.yaml의 eyes.rfdetr, rfdetr_conf. 읽는 방법은 인식 노드의 Detector와 같다.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "ros2_ws/src/bedside_perception"), str(ROOT / "tools")]
import model_fetch  # noqa: E402
from bedside_perception.detector import SIZE, Detector  # noqa: E402



def target_mask(detector, full: np.ndarray, target: str, close: bool) -> np.ndarray:
    """원본 크기의 bool 마스크 (K가 원본 기준). close: 물건 가까이에서 찍은 사진은 홈 자세용 가림을 쓰지 않는다."""
    small = cv2.resize(full, SIZE, interpolation=cv2.INTER_AREA)
    mask = np.zeros(SIZE[::-1], np.uint8)
    for name, _, m in detector.detect(small, whole=close):
        if name == target:
            mask |= m.astype(np.uint8)
    return cv2.resize(mask, full.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0


if __name__ == "__main__":
    image, target, out, *flags = sys.argv[1:]
    c = yaml.safe_load((ROOT / "tools/config/pick.yaml").read_text(encoding="utf-8"))["eyes"]
    model = ROOT / c["rfdetr"]
    if not model_fetch.ensure(model, ROOT):
        sys.exit(f"검출기가 없어요: {model}")
    np.save(out, target_mask(Detector(model, c["rfdetr_conf"]), cv2.imread(image), target, "--close" in flags))
