"""labelme 라벨 → 학습 데이터셋 (YOLO-seg, COCO). 파일 형식 변환만 한다.

한 사진에서 이름과 group_id가 같은 다각형은 물건 하나다 (가려져 나뉜 것).
두 물건이 겹친 곳은 작은 물건(위에 놓인 것)의 것으로 한다. YOLO는 학습 때 스스로 같은 규칙을 쓴다.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


def instances(doc: dict, classes) -> list:
    """labelme JSON → [(클래스 번호, [다각형 (N, 2), ...])]. 모르는 이름이나 점 3개 미만은 거부한다."""
    out, index = {}, {n: i for i, n in enumerate(classes)}
    w, h = doc["imageWidth"], doc["imageHeight"]
    for k, s in enumerate(doc["shapes"]):
        if s["label"] not in index:
            raise ValueError(f"모르는 이름: {s['label']}")
        p = np.asarray(s["points"], float)
        if s.get("shape_type", "polygon") != "polygon" or len(p) < 3:
            raise ValueError(f"{s['label']}: 점 3개 이상의 다각형이 아님 ({s.get('shape_type')}, {len(p)}점)")
        g = s.get("group_id")
        p = np.clip(p, 0, [w - 1, h - 1])
        out.setdefault((s["label"], g if g is not None else f"단독{k}"), []).append(p)
    return [(index[n], ps) for (n, _), ps in out.items()]


def raster(polys, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.int32(np.round(p))], 1)
    return m > 0


def masks(items, shape) -> list:
    """[(클래스, 마스크)]. 겹친 곳은 작은 물건에 준다."""
    ms = [(c, raster(ps, shape)) for c, ps in items]
    taken = np.zeros(shape, bool)
    done = {}
    for i in sorted(range(len(ms)), key=lambda i: ms[i][1].sum()):
        done[i] = (ms[i][0], ms[i][1] & ~taken)
        taken |= ms[i][1]
    return [done[i] for i in range(len(ms))]


def rle(mask) -> dict:
    """COCO 압축 안 한 RLE (세로 방향, 0부터 센다). 구멍도 그대로 담긴다."""
    v = np.asarray(mask, np.uint8).ravel(order="F")
    edge = np.flatnonzero(np.diff(v)) + 1
    runs = np.diff(np.r_[0, edge, v.size]).tolist()
    return {"counts": ([0] + runs) if v[0] else runs, "size": list(mask.shape)}


def yolo_line(cls: int, polys, w: int, h: int) -> str:
    if len(polys) > 1:
        from ultralytics.data.converter import merge_multi_segment
        seg = np.concatenate(merge_multi_segment([p.reshape(-1).tolist() for p in polys]), axis=0)
    else:
        seg = polys[0]
    return " ".join([str(cls)] + [f"{v:.6f}" for v in (np.asarray(seg) / [w, h]).reshape(-1)])


def split(names, ratio: float) -> tuple:
    """장면마다 마지막 번호부터 ratio만큼을 확인용으로 뗀다. 이어 찍은 비슷한 사진이 양쪽에 섞이지 않게 덩어리로 뗀다."""
    scenes = {}
    for n in sorted(names):
        scenes.setdefault(n.rsplit("_", 1)[0], []).append(n)
    train, val = [], []
    for ns in scenes.values():
        k = min(len(ns) - 1, math.ceil(len(ns) * ratio)) if ratio > 0 else 0
        train += ns[:len(ns) - k]
        val += ns[len(ns) - k:]
    return train, val


def coco(entries, classes) -> dict:
    """entries: [(파일 이름, w, h, [(클래스, 마스크)])]. 번호는 1부터."""
    images, anns = [], []
    for i, (name, w, h, ms) in enumerate(entries, 1):
        images.append({"id": i, "file_name": name, "width": w, "height": h})
        for c, m in ms:
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            x, y = int(xs.min()), int(ys.min())
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1, "iscrowd": 0, "area": int(m.sum()),
                         "bbox": [x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1], "segmentation": rle(m)})
    return {"images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(classes)]}


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
