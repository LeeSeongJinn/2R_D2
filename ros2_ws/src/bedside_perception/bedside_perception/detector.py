"""학습한 분할 모델 → [(클래스 이름, 점수, 원본 크기 마스크)]. ROS를 import하지 않는다.

학습 때처럼 keep_px 밖(옆 사람, 옆 책상)을 회색으로 가리고 본다. ultralytics는 venvs/detect에 있다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = (848, 480)        # keep_px를 잰 영상 크기 (가로, 세로)


def _yolo(weights: Path):
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def run(image, imgsz, conf):
        r = model.predict(image, imgsz=imgsz, conf=conf, retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        return list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.masks.data.cpu().numpy() > 0.5))
    return run


class Detector:
    def __init__(self, model_dir: Path, conf: float, model=None):
        """model_dir: 가중치와 info.json이 있는 폴더. model: 시험에서 바꿔 넣는 추론 함수."""
        model_dir = Path(model_dir)
        info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
        if info["kind"] != "yolo":
            raise ValueError(f"yolo 모델만 읽습니다: {info['kind']}")
        weights = model_dir / info["weights"]
        self.sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
        data = info["dataset"]
        self.classes, self.gray = data["classes"], data["mask_gray"]
        self.imgsz, self.conf = info["train"]["imgsz"], conf
        self.keep = np.zeros(SIZE[::-1], np.uint8)
        cv2.fillPoly(self.keep, [np.asarray(data["keep_px"], np.int32)], 1)
        self.model = model or _yolo(weights)

    def detect(self, bgr: np.ndarray, whole: bool = False) -> list:
        """whole: 다른 카메라의 영상. 크기를 따지지 않고 가리지 않는다."""
        if whole:
            return [(self.classes[c], float(s), m) for c, s, m in self.model(bgr, self.imgsz, self.conf)]
        if bgr.shape[:2] != SIZE[::-1]:
            raise ValueError(f"영상 크기가 {bgr.shape[1]}x{bgr.shape[0]}입니다. {SIZE[0]}x{SIZE[1]}이어야 합니다")
        image = bgr.copy()
        image[self.keep == 0] = self.gray
        return [(self.classes[c], float(s), m) for c, s, m in self.model(image, self.imgsz, self.conf)]
