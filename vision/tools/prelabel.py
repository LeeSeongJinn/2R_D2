"""학습 사진의 초벌 라벨을 만든다. 로봇과 카메라에 연결하지 않는다.

  cd vision && unset PYTHONPATH && source .venv/bin/activate
  python tools/prelabel.py --session 20261224_train            # 새 사진만. 이미 있는 라벨은 건드리지 않는다
  python tools/prelabel.py --session 20261224_train --only train_mix/13 --force   # 한 장을 다시 (고친 것도 덮어씀)

결과: datasets/labels/<세션>/ 의 사진, labelme JSON, check.txt(먼저 볼 사진과 이유). 한눈에 보기: datasets/labels/<세션>_sheets/
고치기: labelme로 연다 (README "라벨 고치기").
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vision.capture.auto import poly_mask  # noqa: E402
from vision.dataset import prelabel as P  # noqa: E402
from vision.dataset.scene_io import iter_captures, load_capture  # noqa: E402
from vision.settings import ROOT, load_config  # noqa: E402

COLORS = {"cup": (0, 255, 255), "bottle": (0, 0, 255), "tissue_box": (0, 200, 0), "charger": (255, 0, 255)}
W = {}


def background(root, session, scene, last):
    cs = [c for c in iter_captures(root, session, scene) if int(c.path.name) <= last]
    if not cs:
        raise SystemExit(f"빈 책상 사진이 없음: {session}/{scene}")
    return (np.median(np.stack([c.color for c in cs]), 0).astype(np.uint8), np.median(np.stack([c.depth_mm for c in cs]), 0))


def start(cfg, bg, bgd, threads):
    import torch
    from ultralytics.models.sam import SAM2Predictor
    sam = SAM2Predictor(overrides=dict(task="segment", mode="predict", imgsz=1024, conf=0.25, model=str(ROOT / cfg["sam"]),
                                       device="cpu", verbose=False, save=False))
    W.update(cfg=cfg, bg=bg, bgd=bgd, sam=sam, threads=threads,
             area=poly_mask(bg.shape, cfg["area_px"]), desk=poly_mask(bg.shape, cfg["desk_px"]))


def sam_masks(**prompt):
    """미리 set_image한 사진에 묻는다 (사진 계산 2.3초는 한 번만, 질문은 0.1초)."""
    r = W["sam"](**prompt)[0]
    return [] if r.masks is None else [m > 0.5 for m in r.masks.data.cpu().numpy()]


def wanted(cfg, session, key, meta) -> list:
    """사진에 놓인 물건 이름. label.objects에 적혀 있으면 그것을, 없으면 촬영 장면의 목록을 쓴다."""
    seen = (cfg.get("objects") or {}).get(session, {}).get(key)
    if seen is None:
        return [o["name"] for o in meta["objects"]]
    if set(seen) - set(P.CLASSES):
        raise ValueError(f"label.objects {session} {key}: 모르는 이름 {sorted(set(seen) - set(P.CLASSES))}")
    return list(seen)


def label(path):
    c = load_capture(path)
    want = wanted(W["cfg"], path.parent.parent.name, f"{path.parent.name}/{path.name}", c.meta)
    if not want:
        return path, c.color, {}, []
    d = c.depth_mm
    rise = np.where((d > 0) & (W["bgd"] > 0), W["bgd"] - d, 0)
    seeds = P.find_seeds(c.color, W["bg"], W["area"], want, rise, W["desk"])
    why = [f"{n} 못 찾음" for n in want if n not in seeds]
    names = list(seeds)
    masks = {}
    if names:
        import torch
        torch.set_num_threads(W["threads"])     # ultralytics가 처음 부를 때 바꿔 놓는다
        W["sam"].reset_image()
        W["sam"].set_image(c.color)
        got = sam_masks(bboxes=[P.box_of(seeds[n], 4) for n in names])
        masks = {n: P.clean(m, seeds[n]) for n, m in zip(names, got)}
    if "charger" in seeds:      # 색으로는 일부만 찾는 때가 많아, 점 하나로 전체를 다시 딴다
        dist = cv2.distanceTransform(seeds["charger"].astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(dist.argmax(), dist.shape)
        for m in sam_masks(points=[[int(x), int(y)]], labels=[1])[:1]:
            m = P.clean(m, seeds["charger"])
            if (350 <= m.sum() <= 4500 and P._solidity(m) > 0.8 and (m & seeds["charger"]).sum() > 0.7 * seeds["charger"].sum()
                    and m.sum() > masks["charger"].sum()):
                masks["charger"] = m
    masks = P.split_overlap(masks, seeds)
    if "tissue_box" in masks:
        masks["tissue_box"] = P.fill_box(masks["tissue_box"], seeds["tissue_box"], [m for n, m in masks.items() if n != "tissue_box"])
    for n in list(masks):
        if masks[n].sum() < 40:
            why.append(f"{n} 윤곽 실패")
            del masks[n]
        else:
            why += P.doubts(n, masks[n], seeds[n])
    polys = {n: P.polygons(m) for n, m in masks.items()}
    left = P.unlabeled(c.color, rise, W["desk"], polys)
    if left:
        why.append(f"라벨이 없는 흰 물건 {left}px")
    return path, c.color, polys, why


def labelme(name, img, polys) -> dict:
    ids = {n: i for i, n in enumerate(P.CLASSES)}
    return {"version": "5.5.0", "flags": {}, "imagePath": name, "imageData": None,
            "imageHeight": img.shape[0], "imageWidth": img.shape[1],
            "shapes": [{"label": n, "points": p.astype(float).tolist(), "group_id": ids[n], "description": "",
                        "shape_type": "polygon", "flags": {}} for n, ps in polys.items() for p in ps]}


def sheets(out: Path):
    """지금 JSON(고친 것 포함)을 그림으로. labelme가 하위 폴더까지 열어서 라벨 폴더 밖에 둔다."""
    dst = out.with_name(out.name + "_sheets")
    dst.mkdir(exist_ok=True)
    for f in dst.glob("*.jpg"):
        f.unlink()
    tiles = {}
    for j in sorted(out.glob("*.json")):
        im = cv2.imread(str(j.with_suffix(".png")))
        fill = im.copy()
        shapes = json.loads(j.read_text(encoding="utf-8"))["shapes"]
        for s in shapes:
            cv2.fillPoly(fill, [np.int32(s["points"])], COLORS.get(s["label"], (255, 255, 255)))
        im = cv2.addWeighted(im, 0.72, fill, 0.28, 0)
        for s in shapes:
            cv2.polylines(im, [np.int32(s["points"])], True, COLORS.get(s["label"], (255, 255, 255)), 1)
        im = cv2.resize(im[:, :620], (465, 360))
        cv2.putText(im, j.stem, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.setdefault(j.stem.rsplit("_", 1)[0], []).append(im)
    for scene, ims in tiles.items():
        for p in range(0, len(ims), 16):
            x = ims[p:p + 16]
            x += [np.zeros_like(x[0])] * (-len(x) % 4)
            cv2.imwrite(str(dst / f"{scene}_{p // 16 + 1}.jpg"),
                        np.vstack([np.hstack(x[i:i + 4]) for i in range(0, len(x), 4)]))


def main() -> int:
    ap = argparse.ArgumentParser(description="초벌 라벨 만들기")
    ap.add_argument("--session", required=True)
    ap.add_argument("--background", help="빈 책상 사진이 있는 세션 (기본: 같은 세션)")
    ap.add_argument("--only", nargs="*", help="장면/번호. 예: train_mix/13")
    ap.add_argument("--force", action="store_true", help="이미 있는 라벨도 다시 만든다 (사람이 고친 것도 덮어씀)")
    ap.add_argument("--sheets", action="store_true", help="그림만 다시 만든다")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    conf = load_config()
    cfg, root = conf["label"], ROOT / conf["capture"]["root"]
    out = ROOT / cfg["output"] / a.session
    if a.sheets:
        sheets(out)
        print(out.with_name(out.name + "_sheets"))
        return 0
    if a.force and not a.only:
        ap.error("--force는 --only와 같이 쓴다 (고친 라벨을 한꺼번에 덮어쓰지 않게)")
    skip = set(cfg["skip"].get(a.session, []))
    todo = []
    for c in iter_captures(root, a.session):
        key = f"{c.path.parent.name}/{c.path.name}"
        if (a.only and key not in a.only) or (key in skip and not a.only):
            continue
        if a.force or not (out / f"{key.replace('/', '_')}.json").exists():
            todo.append(c.path)
    print(f"{a.session}: 만들 사진 {len(todo)}장, 제외 {len(skip)}장")
    if not todo:
        return 0
    own = {} if a.background else (cfg.get("backgrounds") or {}).get(a.session, {})
    bg, bgd = background(root, a.background or a.session, own.get("scene", cfg["empty_scene"]), own.get("shots", cfg["background_shots"]))
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    f = out / "check.txt"
    if f.exists():
        checks = dict(line.split("\t", 1) for line in f.read_text(encoding="utf-8").splitlines() if "\t" in line)
    n = max(1, min(a.workers, len(todo)))
    try:
        with mp.get_context("spawn").Pool(n, start, (cfg, bg, bgd, max(1, min(4, mp.cpu_count() // n - 1)))) as pool:
            for i, (path, img, polys, why) in enumerate(pool.imap_unordered(label, todo), 1):
                name = f"{path.parent.name}_{path.name}"
                cv2.imwrite(str(out / f"{name}.png"), img)
                (out / f"{name}.json").write_text(json.dumps(labelme(f"{name}.png", img, polys), ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
                checks.pop(name, None)
                if why:
                    checks[name] = ", ".join(why)
                if i % 20 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}", flush=True)
    finally:                        # 중간에 멈춰도 이미 만든 사진의 이유는 남긴다
        f.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(checks.items())), encoding="utf-8")
    sheets(out)
    print(f"끝: {out}\n먼저 볼 사진 {len(checks)}장: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
