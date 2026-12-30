"""새 촬영의 라벨 여러 묶음을 예전 데이터셋에 합쳐 새 데이터셋을 만든다 (RF-DETR용 coco만). 로봇과 카메라에 연결하지 않는다.

  env -u PYTHONPATH <원래 저장소>/venvs/detect/bin/python vision/tools/join_dataset.py --name desk5_v1 --base desk4_v3 \\
      --add snack --session 20261230_snack_train:place5 20261230_snack_desk:place8

--session <촬영>:<자리>: 그 자리의 사진은 통째로 확인용. --base의 학습·확인 나눔은 그대로 둔다. --add: 예전에 없던 물건 이름.
모든 폴더는 원래 저장소의 vision/datasets/ 아래. 같은 이름은 덮어쓰지 않는다.
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from desk_photos import main_folder  # noqa: E402
from vision.dataset import export as X  # noqa: E402


def entries(labels: Path, session: str, held: str, part: str, classes: list, dst: Path, digest) -> list:
    out = []
    for f in sorted((labels / session).glob("*.json")):
        if f.stem.startswith(held + "_") != (part == "val"):
            continue
        doc, img = X.read(f), f.with_suffix(".png")
        strange = {s["label"] for s in doc["shapes"]} - set(classes)
        if strange:                                          # 빼고 넘어가면 그 물건을 배경으로 가르친다
            raise SystemExit(f"{f}: 모르는 물건 {strange}")
        h, w = cv2.imread(str(img)).shape[:2]
        name = f"{session}__{f.stem}.png"
        shutil.copy2(img, dst / name)
        out.append((name, w, h, X.masks(X.instances(doc, classes), (h, w))))
        digest.update(name.encode() + part.encode() + img.read_bytes() + json.dumps(doc["shapes"]).encode())
    if not out:
        raise SystemExit(f"{session}: {part}에 넣을 사진이 없음 (확인용 자리 {held})")
    return out


def join(new: dict, old: dict, names: list) -> dict:
    """coco 두 개를 하나로. old의 물건 번호는 그대로다 (새 물건은 뒤에 붙는다)."""
    if [c["name"] for c in old["categories"]] != names[:len(old["categories"])] or [c["id"] for c in old["categories"]] != [c["id"] for c in new["categories"]][:len(old["categories"])]:
        raise SystemExit("예전 데이터셋의 물건 순서나 번호가 다름")
    ni, na = max((i["id"] for i in new["images"]), default=0) + 1, max((a["id"] for a in new["annotations"]), default=0) + 1
    return {**new, "images": new["images"] + [{**i, "id": i["id"] + ni} for i in old["images"]],
            "annotations": new["annotations"] + [{**a, "id": a["id"] + na, "image_id": a["image_id"] + ni} for a in old["annotations"]]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--name", "--base", "--add"):
        ap.add_argument(k, required=True)
    ap.add_argument("--session", nargs="+", required=True)
    a = ap.parse_args()
    sets = main_folder() / "vision/datasets"
    exports, out = sets / "export", sets / "export" / a.name
    if out.exists():
        ap.error(f"이미 있음: {out}. 새 버전 이름을 쓴다")
    base = X.read(exports / a.base / "info.json")
    classes, added = [*base["classes"], a.add], [s.split(":") for s in a.session]
    tmp = exports / (a.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    digest, counts, held = hashlib.sha256(base["sha256"].encode()), {}, []
    for part, folder in (("train", "train"), ("val", "valid")):
        dst = tmp / "coco" / folder
        dst.mkdir(parents=True)
        new = [e for session, place in added for e in entries(sets / "labels", session, place, part, classes, dst, digest)]
        old = X.read(exports / a.base / "coco" / folder / "_annotations.coco.json")
        for i in old["images"]:
            shutil.copy2(exports / a.base / "coco" / folder / i["file_name"], dst / i["file_name"])
        doc = join(X.coco(new, classes), old, classes)
        (dst / "_annotations.coco.json").write_text(json.dumps(doc), encoding="utf-8")
        n = {c["id"]: c["name"] for c in doc["categories"]}
        counts[part] = {"photos": len(doc["images"]), **{c: sum(n[x["category_id"]] == c for x in doc["annotations"]) for c in classes}}
        if part == "val":
            held = [i["file_name"][:-4] for i in doc["images"]]
    info = {**base, "name": a.name, "created": f"{datetime.now():%Y-%m-%d %H:%M}", "classes": classes, "train_sessions": [*base["train_sessions"], *(s for s, _ in added)],
            "val_sessions": None, "counts": counts, "sha256": digest.hexdigest(), "base": a.base, "val_names": held,
            "val_note": f"확인용은 {a.base}의 것에 {', '.join(':'.join(s) for s in added)}를 통째로 떼어 더한 것. 학습과 같은 날 같은 책상이라 점수가 실제보다 좋게 나온다"}
    (tmp / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.rename(out)
    print(json.dumps(counts, ensure_ascii=False), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
