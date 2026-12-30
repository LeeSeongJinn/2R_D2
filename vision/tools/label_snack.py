"""과자 학습 사진(tools/act/snack_photos.py)의 초벌 라벨을 만든다. 로봇과 카메라에 연결하지 않는다. 사람이 그림을 보고 확인한다.

  cd vision && env -u PYTHONPATH ../venvs/detect/bin/python tools/label_snack.py --session 20261230_snack_train

과자: 찍을 때 적어 둔 자리(snack_xy)와 카메라 자세로 화면 자리를 알고, 그 둘레의 과자색을 상자로 삼아 SAM으로 윤곽을 딴다.
컵과 충전기: 촬영 내내 움직이지 않아 자리(FIXED)를 화면에 옮겨 같은 방법으로 딴다. 라벨이 없으면 배운 물건을 배경으로 가르치게 된다.
멀티탭과 보라색 통은 모델이 모르는 물건이라 라벨하지 않는다 (objects-rfdetr v2는 이 사진에서 멀티탭을 휴지로, 보라색 통을 물병으로 봤다).
결과: datasets/labels/<세션>/ 의 사진과 labelme JSON, <세션>_sheets/ 의 확인용 그림. 이미 있는 라벨은 건드리지 않는다.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vision.capture.auto import poly_mask  # noqa: E402
from vision.dataset import prelabel as P  # noqa: E402
from vision.settings import ROOT, load_config  # noqa: E402

# 이 촬영(20261230_snack_train)에서 잰 자리 (로봇 기준 m)와 화면에서 찾을 때 볼 상자 (반폭, 아래, 위)
FIXED = {"cup": ((0.711, -0.013), 0.055, 0.0, 0.10), "charger": ((0.431, 0.205), 0.035, 0.07, 0.115)}
CHARGER_OK = ("01", "08")     # 충전기가 반듯하게 보이는 멈춘 곳 (홈, 바로 위 먼 곳)
COLORS = {"snack": (0, 255, 255), "cup": (0, 0, 255), "bottle": (255, 140, 0), "tissue_box": (0, 200, 0), "charger": (255, 0, 255)}


def around(meta: dict, at=None, half: float = 0.045, low: float = 0.0, top: float = 0.055):
    """그 자리의 물건(없으면 과자)이 들어 있을 화면 상자 [x1, y1, x2, y2]. 화면 밖이면 None."""
    K, T, (x, y) = np.array(meta["camera"]["K"]), np.array(meta["base_T_camera"]), at or meta["snack_xy"]
    p = np.array([[x + a * half, y + b * half, z] for a in (-1, 1) for b in (-1, 1) for z in (low, top)])
    p = (p - T[:3, 3]) @ T[:3, :3]
    if (p[:, 2] < 0.05).any():
        return None
    uv = (p @ K.T)[:, :2] / p[:, 2:]
    (x1, y1), (x2, y2) = np.maximum(uv.min(0), 0).astype(int), np.minimum(uv.max(0), [847, 479]).astype(int)
    return [x1, y1, x2, y2] if x2 - x1 > 5 and y2 - y1 > 5 else None


def biscuit(img, box) -> np.ndarray:
    """상자 안의 과자색 덩어리. 흰 접시보다 노랗다."""
    x1, y1, x2, y2 = box
    m = np.zeros(img.shape[:2], np.uint8)
    h, s, _ = cv2.split(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV))
    m[y1:y2, x1:x2] = (h > 8) & (h < 32) & (s > 45)      # 2026-12-30 사진: 과자 색조 19~29, 접시는 100쯤. 과자의 진하기는 46부터
    b = P._blobs(P._close(P._open(m), 5), 80)
    if not b:
        raise SystemExit("과자색을 찾지 못함")
    return b[0][1]


def other(img, box, name: str):
    """상자 안의 빨간 컵 또는 흰 충전기 덩어리. 없으면 None."""
    x1, y1, x2, y2 = box
    m = np.zeros(img.shape[:2], np.uint8)
    h, s, v = cv2.split(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV))
    m[y1:y2, x1:x2] = ((h < 12) | (h > 168)) & (s > 130) if name == "cup" else (s < 70) & (v > 150)
    b = P._blobs(P._open(m), 120)
    return b[0][1] if b else None


def shape(name: str, group: int, poly) -> dict:
    return {"label": name, "points": poly.astype(float).tolist(), "group_id": group, "shape_type": "polygon", "flags": {}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    conf = load_config()
    from ultralytics.models.sam import SAM2Predictor

    sam = SAM2Predictor(overrides=dict(task="segment", mode="predict", imgsz=1024, conf=0.25, model=str(ROOT / conf["label"]["sam"]), device="cuda", verbose=False, save=False))
    keep = poly_mask((480, 848), conf["capture"]["auto"]["keep_px"]) > 0
    out = ROOT / conf["label"]["output"] / a.session
    sheets = out.with_name(out.name + "_sheets")
    out.mkdir(parents=True, exist_ok=True)
    sheets.mkdir(exist_ok=True)
    tiles, count = {}, {}
    for f in sorted((ROOT / conf["capture"]["root"] / a.session).glob("place*/*/meta.json")):
        place = f.parent.parent.name.split("_")[0]
        if f.parent.parent.name.endswith("_partial"):
            continue
        dst = out / f"{place}_{f.parent.name}.json"
        if dst.exists():
            continue
        meta, img = json.loads(f.read_text(encoding="utf-8")), cv2.imread(str(f.with_name("color.png")))
        if meta["stop"]["side"] == "home":                   # 홈 사진은 로봇에서 쓸 때와 같은 모양으로 가린다
            img[~keep] = 114
        seed = biscuit(img, around(meta))
        sam.reset_image()
        sam.set_image(img)
        r = sam(bboxes=[P.box_of(seed, 3)])[0]
        got = r.masks.data.cpu().numpy()[0] > 0.5
        mask = P.clean(got, seed)
        shapes = [shape("snack", 1, p) for p in P.polygons(mask)]
        for n, (name, (at, half, low, top)) in enumerate(FIXED.items(), 2):
            if name == "charger" and f.parent.name not in CHARGER_OK:      # 옆에서 본 충전기는 윤곽이 일정하지 않아 가린다
                box = around(meta, at, 0.055, 0.03, 0.13)
                if box is not None:
                    img[box[1]:box[3] + 1, box[0]:box[2] + 1] = np.where(mask[box[1]:box[3] + 1, box[0]:box[2] + 1, None], img[box[1]:box[3] + 1, box[0]:box[2] + 1], 114)
                continue
            box = around(meta, at, half, low, top)
            seen = None if box is None else other(img, box, name)
            if seen is None:
                continue
            r = sam(bboxes=[P.box_of(seen, 3)])[0]
            if r.masks is not None:
                m = P.clean(r.masks.data.cpu().numpy()[0] > 0.5, seen) & (img != 114).any(2)
                shapes += [shape(name, n, p) for p in P.polygons(m, min_area=100)]
        cv2.imwrite(str(dst.with_suffix(".png")), img)
        dst.write_text(json.dumps({"version": "5.0.0", "flags": {}, "shapes": shapes, "imagePath": dst.with_suffix(".png").name, "imageData": None,
                                   "imageHeight": 480, "imageWidth": 848}, ensure_ascii=False, indent=1), encoding="utf-8")
        for x in {(s["label"], s["group_id"]) for s in shapes}:
            count[x[0]] = count.get(x[0], 0) + 1
        pic = img.copy()
        for s in shapes:
            cv2.polylines(pic, [np.int32(s["points"])], True, COLORS[s["label"]], 2 if s["label"] != "snack" else 1)
        x1, y1, x2, y2 = P.box_of(mask, 25)
        crop = cv2.resize(pic[y1:y2, x1:x2], None, fx=240 / (y2 - y1), fy=240 / (y2 - y1), interpolation=cv2.INTER_CUBIC)[:, :300]
        crop = cv2.copyMakeBorder(crop, 0, 0, 0, 300 - crop.shape[1], cv2.BORDER_CONSTANT)
        tile = np.hstack([cv2.resize(pic, (424, 240), interpolation=cv2.INTER_AREA), crop])
        cv2.putText(tile, f"{dst.stem} seed {P.iou(seed, mask):.2f}", (4, 14), 0, 0.45, (255, 255, 255), 1)
        tiles.setdefault(place, []).append(tile)
    for place, t in tiles.items():
        t += [np.zeros_like(t[0])] * (-len(t) % 2)
        cv2.imwrite(str(sheets / f"{place}.jpg"), np.vstack([np.hstack(t[i:i + 2]) for i in range(0, len(t), 2)]))
    print("라벨:", count, "그림:", sheets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
