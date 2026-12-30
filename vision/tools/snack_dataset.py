"""과자 라벨(tools/label_snack.py)로 학습용 데이터셋을 만든다. 로봇과 카메라에 연결하지 않는다.

  cd vision
  python tools/snack_dataset.py --name snack_v1 --session 20261230_snack_train                    # 과자만 (시험용)
  python tools/snack_dataset.py --name desk5_v1 --session 20261230_snack_train --base desk4_v3    # 예전 4종 사진과 합침 (정식)

--held 자리(기본 place5)의 사진은 통째로 확인용이다. --base의 학습·확인 나눔은 그대로 둔다. 같은 이름은 덮어쓰지 않는다.
결과: datasets/export/<이름>/ (coco/, info.json). RF-DETR용이다 (YOLO 형식은 만들지 않는다).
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
from vision.dataset import export as X  # noqa: E402
from vision.settings import ROOT, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--base")
    ap.add_argument("--held", default="place5")
    a = ap.parse_args()
    conf = load_config()
    exports, labels = ROOT / conf["train"]["export"], ROOT / conf["label"]["output"] / a.session
    out, tmp = exports / a.name, exports / (a.name + ".part")
    if out.exists():
        ap.error(f"이미 있음: {out}. 새 버전 이름을 쓴다")
    base = json.loads((exports / a.base / "info.json").read_text(encoding="utf-8")) if a.base else None
    classes = [*(base["classes"] if base else []), "snack"]
    shutil.rmtree(tmp, ignore_errors=True)
    digest, counts, held = hashlib.sha256((base or {}).get("sha256", "").encode()), {}, []
    for part, folder in (("train", "train"), ("val", "valid")):
        dst = tmp / "coco" / folder
        dst.mkdir(parents=True)
        entries = []
        for f in sorted(labels.glob("*.json")):
            if f.stem.startswith(a.held + "_") != (part == "val"):
                continue
            doc, img = X.read(f), f.with_suffix(".png")
            doc["shapes"] = [s for s in doc["shapes"] if s["label"] in classes]
            h, w = cv2.imread(str(img)).shape[:2]
            name = f"{a.session}__{f.stem}.png"
            shutil.copy2(img, dst / name)
            entries.append((name, w, h, X.masks(X.instances(doc, classes), (h, w))))
            digest.update(name.encode() + part.encode() + img.read_bytes() + json.dumps(doc["shapes"]).encode())
        doc = X.coco(entries, classes)
        if base:
            old = X.read(exports / a.base / "coco" / folder / "_annotations.coco.json")
            if [c["name"] for c in old["categories"]] != base["classes"]:
                raise SystemExit("--base의 물건 순서가 info.json과 다름")
            ni, na = len(doc["images"]), len(doc["annotations"])
            for im in old["images"]:
                shutil.copy2(exports / a.base / "coco" / folder / im["file_name"], dst / im["file_name"])
            doc["images"] += [{**im, "id": im["id"] + ni} for im in old["images"]]
            doc["annotations"] += [{**x, "id": x["id"] + na, "image_id": x["image_id"] + ni} for x in old["annotations"]]
        (dst / "_annotations.coco.json").write_text(json.dumps(doc), encoding="utf-8")
        n = {c["id"]: c["name"] for c in doc["categories"]}
        counts[part] = {"photos": len(doc["images"]), **{c: sum(n[x["category_id"]] == c for x in doc["annotations"]) for c in classes}}
        held += [im["file_name"][:-4] for im in doc["images"]] if part == "val" else []
    auto = conf["capture"]["auto"]
    info = {"name": a.name, "created": f"{datetime.now():%Y-%m-%d %H:%M}", "classes": classes, "train_sessions": [*(base["train_sessions"] if base else []), a.session],
            "val_sessions": None, "counts": counts, "sha256": digest.hexdigest(), "base": a.base,
            "val_note": f"과자는 {a.held} 자리를 통째로 뗀 것. 같은 날 같은 조명이라 점수가 실제보다 좋게 나온다",
            "keep_px": auto["keep_px"], "mask_gray": 114, "val_names": held}
    (tmp / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.rename(out)
    print(counts, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
