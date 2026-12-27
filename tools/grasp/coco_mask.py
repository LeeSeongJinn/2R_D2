"""pick.py --tumbler가 부른다 (venvs/detect). 로봇을 움직이지 않는다.
사진에서 COCO 사전학습 RF-DETR이 컵·병으로 본 것의 이름, 점수, 마스크를 저장한다. 어느 덩어리를 잡을지 고르는 데만 쓰고 크기는 재지 않는다.
  coco_mask.py <사진> <저장할 .npz>      폴더와 기준값은 tools/config/pick.yaml의 tumbler_eyes
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import model_fetch  # noqa: E402

if __name__ == "__main__":
    image, out = sys.argv[1:]
    c = yaml.safe_load((ROOT / "tools/config/pick.yaml").read_text(encoding="utf-8"))["tumbler_eyes"]
    folder = ROOT / c["model"]
    if not model_fetch.ensure(folder, ROOT):
        sys.exit(f"검출기가 없어요: {folder}")
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    import rfdetr
    try:
        from rfdetr.util.coco_classes import COCO_CLASSES                  # 번호 → 이름 (COCO 원래 번호)
    except ImportError:
        from rfdetr.assets.coco_classes import COCO_CLASSES
    model = getattr(rfdetr, info["model"])(pretrain_weights=str(folder / info["weights"]))
    bgr = cv2.imread(image)
    keep = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillPoly(keep, [np.asarray(info["keep_px"], np.int32)], 1)         # 책상 밖(선반의 컵, 사람)은 가린다
    bgr[keep == 0] = info["mask_gray"]
    d = model.predict(bgr[:, :, ::-1].copy(), threshold=c["conf"])
    found = [(COCO_CLASSES[int(k)], float(s), m) for k, s, m in zip(d.class_id, d.confidence, d.mask) if COCO_CLASSES[int(k)] in c["names"]]
    np.savez_compressed(out, names=np.array([f[0] for f in found]), scores=np.array([f[1] for f in found]),
                        masks=np.array([f[2] for f in found], bool).reshape(len(found), *bgr.shape[:2]))
