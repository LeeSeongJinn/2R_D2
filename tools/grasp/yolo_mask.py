"""pick.py --target이 부른다 (venvs/detect). 로봇을 움직이지 않는다.
사진에서 고른 종류의 마스크를 모두 합쳐 저장한다.  yolo_mask.py <사진> <종류> <저장할 .npy> [--close]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = Path(__file__).resolve().parents[2] / "vision/runs/detect/desk4_v1_yolo_1224_151823/model"   # objects-yolo v1

image, target, out, *flags = sys.argv[1:]
info = json.loads((MODEL / "info.json").read_text(encoding="utf-8"))
# 학습 때와 같게: 848x480, 작업 영역 밖은 같은 회색 (bedside_perception의 Detector와 같은 방식)
data, size = info["dataset"], (848, 480)
full = cv2.imread(image)
small = cv2.resize(full, size, interpolation=cv2.INTER_AREA)
keep = np.zeros(size[::-1], np.uint8)
cv2.fillPoly(keep, [np.asarray(data["keep_px"], np.int32)], 1)
if "--close" not in flags:                # 물건 가까이에서 찍은 사진에는 홈 자세용 가림을 쓰지 않는다
    small[keep == 0] = data["mask_gray"]
r = YOLO(str(MODEL / info["weights"])).predict(small, imgsz=info["train"]["imgsz"], conf=0.5, retina_masks=True, verbose=False)[0]
mask = np.zeros(size[::-1], np.uint8)
if r.masks is not None:
    for c, m in zip(r.boxes.cls.int().tolist(), r.masks.data.cpu().numpy() > 0.5):
        if r.names[c] == target:
            mask |= m.astype(np.uint8)
np.save(out, cv2.resize(mask, full.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0)    # 원본 크기로 (K가 원본 기준)
