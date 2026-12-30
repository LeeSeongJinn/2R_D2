"""책상 카메라 과자 사진(desk_photos.py)의 초벌 라벨을 만든다. 로봇과 카메라에 연결하지 않는다. 사람이 그림을 보고 확인한다.

  env -u PYTHONPATH <원래 저장소>/venvs/detect/bin/python vision/tools/label_desk_snack.py --session 20261230_snack_desk

과자: 안내한 자리 둘레의 과자색을 상자로 삼아 SAM으로 윤곽을 딴다. 컵(빨간색)과 충전기(고정대에 세운 것)도 같은 방법으로 딴다.
보라색 병과 가장자리에 잘린 휴지 갑은 회색으로 가린다: 라벨 없이 두면 병과 휴지를 배경으로 가르치게 되고, 이 병은 모델이 배운 병과 달라 병으로 가르칠지 정하지 않았다.
결과: 원래 저장소의 vision/datasets/labels/<세션>/ 에 사진과 labelme JSON, <세션>_sheets/ 에 확인용 그림. 이미 있는 라벨은 건드리지 않는다.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from desk_photos import GRAY, main_folder  # noqa: E402
from vision.dataset import prelabel as P  # noqa: E402
from vision.settings import load_config  # noqa: E402

COLORS = {"snack": (0, 0, 255), "cup": (255, 255, 0), "charger": (255, 0, 255)}
CHARGER = (230, 344, 256, 386)        # 빈 책상 사진(20261230_snack_desk place0)에서 충전기가 있는 상자


def hsv(img):
    return [c.astype(int) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]


def biscuit(img, at) -> np.ndarray | None:
    """at 둘레의 과자색 덩어리 가운데 at에 가장 가까운 것. 노란 블록은 훨씬 진하고, 손은 더 붉다."""
    h, s, v = hsv(img)
    m = (h >= 17) & (h <= 32) & (s > 48) & (s < 175) & (v > 85)
    y, x = np.mgrid[:img.shape[0], :img.shape[1]]
    far = np.hypot(x - at[0], y - at[1])
    b = [x for _, x in P._blobs(P._open(P._close(P._open(m & (far < 42)), 3)), 60)]
    return min(b, key=lambda b: far[b].min() - b.sum() / 100) if b else None


def cup(img) -> np.ndarray:
    """왼쪽의 빨간 곳."""
    h, s, v = hsv(img)
    m = ((h < 9) | (h > 171)) & (s > 140) & (v > 60)
    m[:, 160:] = False                                       # 오른쪽의 빨간 블록
    return P._close(P._open(m), 5)


def charger_box(img, empty) -> list | None:
    """충전기 상자. 카메라가 조금 움직였으므로 빈 책상 사진의 충전기 모양을 둘레에서 찾는다."""
    x1, y1, x2, y2 = CHARGER
    pad = 30
    r = cv2.matchTemplate(img[y1 - pad:y2 + pad, x1 - pad:x2 + pad], empty[y1:y2, x1:x2], cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(r)
    return [x1 - pad + u, y1 - pad + v, x2 - pad + u, y2 - pad + v] if score > 0.5 else None


def hidden(img, but) -> np.ndarray:
    """가릴 화소: 보라색 병과 분홍 휴지 갑을 두르는 상자. but(라벨한 것)은 남긴다."""
    h, s, v = hsv(img)
    m = P._close(P._open((h > 118) & (h < 168) & (s > 22) & (v > 90), 5), 9)
    out = np.zeros(m.shape, bool)
    for n, b in P._blobs(m, 60):
        x1, y1, x2, y2 = P.box_of(b, 7)
        if n < 600 and x1 > 25:                              # 접시의 그늘. 작은 조각은 왼쪽 가장자리에 잘린 휴지 갑만
            continue
        out[max(0, y1 - 6):y2, x1:x2] = True
    return out & ~but


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    from ultralytics.models.sam import SAM2Predictor
    root = main_folder() / "vision"
    sam = SAM2Predictor(overrides=dict(task="segment", mode="predict", imgsz=1024, conf=0.1, model=str(root / load_config()["label"]["sam"]), device="cuda", verbose=False, save=False))
    raw, out = root / "datasets/raw" / a.session, root / "datasets/labels" / a.session
    sheets = out.with_name(out.name + "_sheets")
    out.mkdir(parents=True, exist_ok=True)
    sheets.mkdir(exist_ok=True)
    empty = cv2.imread(str(raw / "place0/01/color.png"))
    tiles, count, bad = {}, {}, []
    for f in sorted(raw.glob("place*/[0-9][0-9]/meta.json")):
        place, meta = f.parent.parent.name, json.loads(f.read_text(encoding="utf-8"))
        dst = out / f"{place}_{f.parent.name}.json"
        if dst.exists():
            continue
        img = cv2.imread(str(f.with_name("color.png")))
        sam.reset_image()
        sam.set_image(img)

        def trace(box, seed=None):
            r = sam(bboxes=[box])[0]
            if r.masks is None:
                return None
            m = r.masks.data.cpu().numpy()[0] > 0.5
            return P.clean(m, seed if seed is not None else m)
        got = {}
        if meta["snack_px"]:
            seed = biscuit(img, meta["snack_px"])
            m = None if seed is None else trace(P.box_of(seed, 2), seed)
            if m is None:                                    # 라벨 없이 두면 과자를 배경으로 가르친다
                bad.append(dst.stem)
                continue
            got["snack"] = m
        red = cup(img)
        seeds = P._blobs(red, 150)
        if seeds:
            got["cup"] = trace(P.box_of(seeds[0][1], 2), seeds[0][1])
        box = charger_box(img, empty)
        if box is not None:
            got["charger"] = trace(box)
        got = {k: m if k == "snack" or "snack" not in got else m & ~got["snack"] for k, m in got.items() if m is not None and m.any()}
        labeled = np.any(list(got.values()), axis=0) if got else np.zeros(img.shape[:2], bool)
        img[hidden(img, labeled)] = GRAY
        img[P._grow(red, 3) & ~labeled & ~P._grow(got["cup"], 4) if "cup" in got else P._grow(red, 3) & ~labeled] = GRAY      # 팔에 거의 가려 라벨하지 못한 컵 조각
        shapes = [{"label": k, "points": p.astype(float).tolist(), "group_id": n, "shape_type": "polygon", "flags": {}}
                  for n, (k, m) in enumerate(got.items(), 1) for p in P.polygons(m, min_area=30)]
        cv2.imwrite(str(dst.with_suffix(".png")), img)
        dst.write_text(json.dumps({"version": "5.0.0", "flags": {}, "shapes": shapes, "imagePath": dst.with_suffix(".png").name, "imageData": None,
                                   "imageHeight": img.shape[0], "imageWidth": img.shape[1]}, ensure_ascii=False, indent=1), encoding="utf-8")
        for k in got:
            count[k] = count.get(k, 0) + 1
        big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        for s in shapes:
            cv2.polylines(big, [np.int32(np.array(s["points"]) * 4 + 2)], True, COLORS[s["label"]], 2)
        x, y = (int(v) * 4 for v in meta["snack_px"] or (255, 355))
        pad = cv2.copyMakeBorder(big, 150, 150, 150, 150, cv2.BORDER_CONSTANT)
        near = [cv2.resize(p, (180, 180), interpolation=cv2.INTER_AREA) for p in (big[600:1240, :640], big[1180:1580, 880:1280])]      # 컵, 충전기
        tile = np.hstack([cv2.resize(big[:, :1880], (353, 360), interpolation=cv2.INTER_AREA), cv2.resize(pad[y:y + 300, x:x + 300], (360, 360)), np.vstack(near)])
        cv2.putText(tile, dst.stem, (4, 354), 0, 0.6, (0, 0, 255), 2)
        tiles.setdefault(place, []).append(tile)
    for place, t in tiles.items():
        t += [np.zeros_like(t[0])] * (-len(t) % 2)
        cv2.imwrite(str(sheets / f"{place}.jpg"), np.vstack([np.hstack(t[i:i + 2]) for i in range(0, len(t), 2)]))
    print("라벨:", count, "그림:", sheets, "과자를 못 찾아 라벨하지 않음:", bad or "없음")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
