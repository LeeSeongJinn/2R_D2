"""고친 라벨을 학습용 폴더 하나로 내보낸다. 로봇과 카메라에 연결하지 않는다.

  cd vision
  env -u PYTHONPATH .venv/bin/python tools/export_dataset.py --name desk4_v1 --train 20261224_train
  env -u PYTHONPATH .venv/bin/python tools/export_dataset.py --name desk4_v2 --train 20261224_train --val 20261226_val

--val이 없으면 학습 세션에서 장면마다 마지막 몇 장을 떼어 확인용으로 쓴다 (같은 날 사진이라 점수가 좋게 나온다).
결과: datasets/export/<이름>/ (yolo/, coco/, info.json). 이 폴더만 GPU PC로 옮기면 된다. 같은 이름은 덮어쓰지 않는다.
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vision.dataset import export as X
from vision.dataset.prelabel import CLASSES
from vision.settings import ROOT, load_config


def load(labels: Path, session: str) -> dict:
    """이름 → (원본 사진, 물건들, 마스크들, w, h)"""
    files = sorted((labels / session).glob("*.json"))
    if not files:
        raise SystemExit(f"라벨이 없음: {labels / session}")
    out = {}
    for f in files:
        img = f.with_suffix(".png")
        im = cv2.imread(str(img))
        if im is None:
            raise SystemExit(f"사진이 없음: {img}")
        h, w = im.shape[:2]
        try:
            doc = X.read(f)
            if (doc["imageWidth"], doc["imageHeight"]) != (w, h):
                raise ValueError("사진 크기가 라벨과 다름")
            items = X.instances(doc, CLASSES)
        except (ValueError, KeyError) as e:
            raise SystemExit(f"{f.name}: {e}")
        out[f"{session}__{f.stem}"] = (img, items, X.masks(items, (h, w)), w, h)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="학습용 데이터셋 내보내기")
    ap.add_argument("--name", required=True, help="데이터셋 이름과 버전. 예: desk4_v1")
    ap.add_argument("--train", required=True, nargs="+", help="학습 세션")
    ap.add_argument("--val", nargs="*", default=[], help="따로 찍은 확인용 세션")
    a = ap.parse_args()
    conf = load_config()
    labels = ROOT / conf["label"]["output"]
    out = ROOT / conf["train"]["export"] / a.name
    if out.exists():
        ap.error(f"이미 있음: {out}. 라벨이 바뀌었으면 새 버전 이름을 쓴다")
    if set(a.train) & set(a.val):
        ap.error("같은 세션을 학습과 확인에 같이 쓸 수 없다")
    data = {}
    for s in a.train:
        data.update(load(labels, s))
    if a.val:
        parts = {"train": sorted(data)}
        held = {}
        for s in a.val:
            held.update(load(labels, s))
        parts["val"] = sorted(held)
        data.update(held)
    else:
        tr, va = X.split(data, conf["train"]["val_ratio"])
        parts = {"train": tr, "val": va}

    tmp = out.with_name(out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    digest, counts = hashlib.sha256(), {}
    for part, names in parts.items():
        yi, yl = tmp / "yolo/images" / part, tmp / "yolo/labels" / part
        cd = tmp / "coco" / {"train": "train", "val": "valid"}[part]
        for d in (yi, yl, cd):
            d.mkdir(parents=True)
        entries, n = [], dict.fromkeys(CLASSES, 0)
        for name in names:
            img, items, ms, w, h = data[name]
            shutil.copy2(img, yi / f"{name}.png")
            shutil.copy2(img, cd / f"{name}.png")
            text = "\n".join(X.yolo_line(c, ps, w, h) for c, ps in items)
            (yl / f"{name}.txt").write_text(text, encoding="utf-8")
            digest.update(name.encode() + part.encode() + img.read_bytes() + text.encode())
            entries.append((f"{name}.png", w, h, ms))
            for c, _ in ms:
                n[CLASSES[c]] += 1
        (cd / "_annotations.coco.json").write_text(json.dumps(X.coco(entries, CLASSES)), encoding="utf-8")
        counts[part] = {"photos": len(names), **n}
    (tmp / "yolo/data.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    info = {"name": a.name, "created": f"{datetime.now():%Y-%m-%d %H:%M}", "classes": list(CLASSES),
            "train_sessions": a.train, "val_sessions": a.val or None, "counts": counts, "sha256": digest.hexdigest(),
            "val_note": None if a.val else "학습 세션에서 뗀 확인용. 같은 날 같은 조명이라 점수가 실제보다 좋게 나온다",
            "keep_px": conf["capture"]["auto"]["keep_px"],   # 추론할 때도 이 밖을 같은 회색으로 가려야 한다
            "mask_gray": 114, "val_names": parts["val"]}
    (tmp / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.rename(out)
    for part, c in counts.items():
        print(part, c)
    print(f"끝: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
