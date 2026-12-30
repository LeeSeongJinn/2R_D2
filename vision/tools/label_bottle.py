"""과자 사진의 라벨에 물 따르는 병(보라색 물이 든 투명 병)을 더해 새 묶음 <세션>_b를 만든다. 원래 묶음은 그대로 둔다. 로봇과 카메라에 연결하지 않는다.

  env -u PYTHONPATH <원래 저장소>/venvs/detect/bin/python vision/tools/label_bottle.py 20261230_snack_train 20261230_snack_desk

왜: 이 병이 라벨 없이 보이거나(손목 사진) 회색으로 가려져(책상 사진) objects-rfdetr v3가 병을 덜 알아봤다 (책상 카메라 30장에서 확신 0.75 이상이 v2 26장, v3 4장. 2026-12-30).
책상 사진은 가렸던 병 자리를 원본으로 되돌린다. 가장자리에 잘린 휴지 갑은 회색으로 가린다. 확인용 그림은 <세션>_b_sheets/.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from desk_photos import GRAY, main_folder  # noqa: E402
from vision.dataset import prelabel as P  # noqa: E402
from vision.settings import load_config  # noqa: E402


def purple(img, neck: bool) -> tuple:
    """(병 덩어리, 휴지 갑 조각 덩어리들). 재 보니 병은 색조 115~142에 진하기 43 이상, 갑은 색조 136~161에 진하기 20~43 (2026-12-30 두 묶음)."""
    h, s, v = [c.astype(int) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]
    m = (h > 113) & (h < 172) & (s > 16) & (v > 60)
    bottle = P._blobs(P._close(P._open(m & (h < 146) & (s > 38), 5), 9), 300)
    b = bottle[0][1] if bottle and np.median(s[bottle[0][1]]) >= 41 else None
    if b is not None and neck:                           # 투명한 병목은 색이 옅다. 위로 이어진 곳만 더한다
        x1, y1, x2, y2 = P.box_of(b, 4)
        up = np.zeros(m.shape, bool)
        up[max(0, y1 - 30):y2, x1:x2] = True
        b = P.clean(P._close(b | m & up & (h > 121), 5), b)
    rest = m & (h > 134) if b is None else m & (h > 134) & ~P._grow(b, 12)
    edge = np.zeros(m.shape, bool)                       # 사진 가장자리에 닿은 것만: 손이나 접시 그늘은 가리지 않는다
    edge[:2], edge[-2:], edge[:, :2], edge[:, -2:] = True, True, True, True
    return b, [x for _, x in P._blobs(P._open(rest, 3), 150) if (x & edge).any()]


def main() -> int:
    from ultralytics.models.sam import SAM2Predictor
    root = main_folder() / "vision"
    sam = SAM2Predictor(overrides=dict(task="segment", mode="predict", imgsz=1024, conf=0.1, model=str(root / load_config()["label"]["sam"]), device="cuda", verbose=False, save=False))
    for session in sys.argv[1:]:
        src, dst = root / "datasets/labels" / session, root / "datasets/labels" / f"{session}_b"
        if dst.exists():
            raise SystemExit(f"이미 있음: {dst}")
        dst.mkdir()
        tiles, n = [], 0
        for f in sorted(src.glob("*.json")):
            doc, img = json.loads(f.read_text(encoding="utf-8")), cv2.imread(str(f.with_suffix(".png")))
            place, k = f.stem.rsplit("_", 1)
            raw = root / "datasets/raw" / session / place / k / "color.png"      # 책상 사진만 이 자리에 있다
            full = cv2.imread(str(raw)) if raw.exists() else img
            others = np.zeros(img.shape[:2], np.uint8)
            for s in doc["shapes"]:
                cv2.fillPoly(others, [np.int32(s["points"])], 1)
            seed, tissue = purple(np.where(others[..., None] > 0, 0, full).astype(np.uint8), raw.exists())
            if seed is not None:
                x1, y1, x2, y2 = P.box_of(seed, 14)
                y1 = max(0, y1 - 10)
                img[y1:y2, x1:x2] = full[y1:y2, x1:x2]
                sam.reset_image()
                sam.set_image(img)
                r = sam(bboxes=[P.box_of(seed, 3)])[0]
                m = P.clean(r.masks.data.cpu().numpy()[0] > 0.5, seed) & (others == 0) & (np.abs(img.astype(int) - GRAY).max(2) > 2)
                m = P._close(m, 3) & (others == 0)
                doc["shapes"] += [{"label": "bottle", "points": p.astype(float).tolist(), "group_id": 9, "shape_type": "polygon", "flags": {}} for p in P.polygons(m, min_area=60)]
                n += 1
            else:
                m = np.zeros(others.shape, bool)
            for t in tissue:
                img[P._grow(t, 5) & (others == 0) & ~m] = GRAY
            cv2.imwrite(str(dst / f"{f.stem}.png"), img)
            (dst / f.name).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            if seed is not None or tissue:
                pic = img.copy()
                for s in doc["shapes"]:
                    cv2.polylines(pic, [np.int32(s["points"])], True, (0, 0, 255) if s["label"] == "bottle" else (0, 255, 0), 2)
                pic = cv2.resize(pic, (round(pic.shape[1] * 240 / pic.shape[0]), 240), interpolation=cv2.INTER_AREA)
                cv2.putText(pic, f.stem, (4, 234), 0, 0.5, (255, 0, 0), 1)
                tiles.append(pic)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
        sheets = dst.with_name(dst.name + "_sheets")
        sheets.mkdir(exist_ok=True)
        cv2.imwrite(str(sheets / "bottle.jpg"), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
        print(session, "병", n, "그림", sheets / "bottle.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
