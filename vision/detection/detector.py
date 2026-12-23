"""로컬 YOLO 세그멘테이션과 원본 좌표계로의 마스크 복원."""

import os
from pathlib import Path

import cv2
import numpy as np

from vision.settings import ROOT
from vision.grasp.geometry import estimate
from vision.segmentation.mask import restore_mask


def load_model(cfg):
    """Only import Ultralytics for the offline probe, never during team mock tests."""
    weights = ROOT / cfg["weights"]
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} 없음. bash setup.sh 실행 필요")
    cache = ROOT / cfg["output"] / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    model = YOLO(str(weights))
    for name, idx in cfg["classes"].items():
        if model.names.get(idx) != name:
            raise ValueError(f"{name} 클래스와 모델의 ID {idx}가 일치하지 않습니다.")
    return model


def rotated_view(image, degrees, padding):
    """Rotate a full view without cutting off a corner. Return original -> view."""
    if degrees == 0:
        return image, None
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), degrees, 1.0)
    rw, rh = np.rint(np.abs(matrix[:, :2]) @ [w, h]).astype(int)
    matrix[:, 2] += [(rw - w) / 2, (rh - h) / 2]
    view = cv2.warpAffine(image, matrix, (int(rw), int(rh)), borderValue=(padding,) * 3)
    return view, matrix


def analyze(model, image, cfg, target="bottle", *, conf=None, retry=True):
    """Only bottles have a 2D geometry estimator. Preserve cups as masks."""
    class_id = cfg["classes"][target]
    conf = cfg["confidence"] if conf is None else conf
    padding = cfg["rotation_padding"]
    # First successful orientation wins. This does not detect all possible objects.
    angles = cfg["rotations_ccw"] if retry and target == "bottle" else (0,)
    inference_ms = 0.0
    if not angles or angles[0] != 0:
        raise ValueError("rotations_ccw must start with the original view (0)")
    tries = 0
    for degrees in angles:
        tries += 1
        view, matrix = rotated_view(image, degrees, padding)
        result = model.predict(
            view,
            classes=[class_id],
            conf=conf,
            device="cpu",
            imgsz=cfg["image_size"],
            retina_masks=True,
            verbose=False,
        )[0]
        inference_ms += result.speed["inference"]
        n = len(result.boxes)
        if n:
            break
    data = {
        "model": Path(cfg["weights"]).stem,
        "target": target,
        "image_wh": list(image.shape[1::-1]),
        "count": n,
        "inference_ms": round(inference_ms, 1),
        "attempts": tries,
        "view_rotation_ccw_deg": degrees if n else None,
    }
    mask = None
    if n == 0:
        data["status"] = "not_detected"
    elif n > 1:
        data["status"] = f"multiple_{target}s"
    elif result.masks is None:
        data["status"] = "no_mask"
    else:
        mask = restore_mask(result.masks.data[0], view.shape, image.shape, matrix)
        data["confidence"] = round(float(result.boxes.conf[0]), 4)
        if target == "bottle":
            data.update(estimate(mask, cfg["bottle"]))
        else:
            data["status"] = "mask_only"
    return data, mask
