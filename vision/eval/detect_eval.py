"""검출 결과를 깊이로 위치시키고 장면 정답(물체 목록)과 비교한다. 모델과 카메라 없이 동작한다.

정답은 meta.json의 물체 목록뿐이다 (상자·마스크 정답 없음). 그래서 사진 단위로 센다:
- hit: 그 물체가 있는 사진에서 그 이름의 검출이 작업 구역 안에 하나 이상
- false: 그 물체가 없는 사진에서 그 이름의 검출이 작업 구역 안에 있음 (검출 개수)
- duplicate: 있는 사진에서 같은 이름이 둘 이상 (정답은 이름마다 최대 1개)
- two_names: 다른 이름의 두 상자가 크게 겹침 = 한 물체를 두 이름으로 봄 (예: 곽티슈를 cup으로도)
- outside: 작업 구역 밖 (옆 책상, 사람, 노트북). 지표에는 넣지 않고 따로 센다
같은 물체에 이름이 바뀌어 붙은 경우(곽티슈에만 cup)는 이 숫자로 다 잡히지 않는다. 그림으로 확인한다.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

import numpy as np

from vision.dataset.scene_io import deproject


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inner_box_mask(box, shape, keep: float = 0.5) -> np.ndarray:
    """상자만 있는 검출: 가운데 keep 비율 영역 (가장자리의 바닥을 덜 넣으려고)."""
    x1, y1, x2, y2 = box
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * keep / 2, (y2 - y1) * keep / 2
    m = np.zeros(shape, np.uint8)
    m[int(max(cy - hh, 0)):int(np.ceil(min(cy + hh, shape[0]))),
      int(max(cx - hw, 0)):int(np.ceil(min(cx + hw, shape[1])))] = 1
    return m


def locate(mask: np.ndarray, depth_mm: np.ndarray, K: np.ndarray, T: np.ndarray, table: float,
           above_mm: float) -> Optional[dict]:
    """마스크 영역의 베이스 좌표 위치. 테이블보다 높은 점이 30개 이상이면 그것만 쓴다 (투명 물체는 테이블이 비침)."""
    p = deproject(depth_mm, K, mask)
    if len(p) < 10:
        return None
    b = p @ T[:3, :3].T + T[:3, 3]
    up = b[b[:, 2] > table + above_mm]
    use = up if len(up) >= 30 else b
    return {"xy": np.median(use[:, :2], axis=0).round(1).tolist(),
            "top_mm": round(float(np.percentile(b[:, 2], 95) - table), 1),
            "above_ratio": round(len(up) / len(b), 3)}


def in_area(xy, area) -> bool:
    return xy is not None and area[0] < xy[0] < area[2] and area[1] < xy[1] < area[3]


def image_counts(dets: list, truth: set, classes: list, conf: float, iou: float) -> dict:
    """사진 하나. dets: {'label','conf','box','inside'} 목록. truth: 이 사진에 있는 클래스."""
    keep = [d for d in dets if d["conf"] >= conf and d["inside"]]
    n = Counter(d["label"] for d in keep)
    out = {"outside": sum(1 for d in dets if d["conf"] >= conf and not d["inside"])}
    for c in classes:
        if c in truth:
            out[f"{c}_hit"] = int(n[c] > 0)
            out[f"{c}_dup"] = max(n[c] - 1, 0)
            out[f"{c}_false"] = 0
        else:
            out[f"{c}_false"] = n[c]
    out["two_names"] = sum(1 for i, a in enumerate(keep) for b in keep[i + 1:]
                           if a["label"] != b["label"] and box_iou(a["box"], b["box"]) >= iou)
    return out


def summarize(images: list, classes: list, conf: float, iou: float) -> dict:
    """images: {'truth': set, 'dets': [...]} 목록 → 클래스별 재현율과 오검출 수."""
    rows = [(im["truth"], image_counts(im["dets"], im["truth"], classes, conf, iou)) for im in images]
    s = {"conf": conf, "images": len(images)}
    for c in classes:
        pos = [r for t, r in rows if c in t]
        s[f"{c}_recall"] = f"{sum(r[f'{c}_hit'] for r in pos)}/{len(pos)}"
        s[f"{c}_false"] = sum(r[f"{c}_false"] for _, r in rows)
        s[f"{c}_dup"] = sum(r.get(f"{c}_dup", 0) for _, r in rows)
    s["two_names"] = sum(r["two_names"] for _, r in rows)
    s["outside"] = sum(r["outside"] for _, r in rows)
    hits = sum(int(v.split("/")[0]) for k, v in s.items() if k.endswith("_recall"))
    total = sum(int(v.split("/")[1]) for k, v in s.items() if k.endswith("_recall"))
    s["recall_all"] = f"{hits}/{total}"
    s["false_all"] = sum(s[f"{c}_false"] for c in classes) + sum(s[f"{c}_dup"] for c in classes) + s["two_names"]
    return s


def best_conf(images: list, label: str) -> list:
    """물체가 있는 사진마다, 작업 구역 안 그 이름 검출의 최고 신뢰도 (없으면 0). 기준값 고를 때 본다."""
    return [max([d["conf"] for d in im["dets"] if d["label"] == label and d["inside"]], default=0.0)
            for im in images if label in im["truth"]]


def on_box(det_box, gt_box, iou: float) -> bool:
    """검출이 정답 상자의 물체를 가리키는가: 상자가 iou 이상 겹치거나 검출 중심이 정답 상자 안."""
    cx, cy = (det_box[0] + det_box[2]) / 2, (det_box[1] + det_box[3]) / 2
    inside = gt_box[0] <= cx <= gt_box[2] and gt_box[1] <= cy <= gt_box[3]
    return inside or box_iou(det_box, gt_box) >= iou


def score_label_with_boxes(images: list, label: str, gt: dict, groups: dict, conf: float, iou: float) -> dict:
    """정답 상자가 있는 한 클래스의 채점. images: {'id','dets'}. gt: id → 상자 (없는 사진은 그 물체 없음).
    groups: 이름 → id 목록 (예: 세움/누움). 맞음은 그룹별 (찾음/전체), 엉뚱한 곳의 검출은 wrong."""
    hit, wrong = {}, 0
    for im in images:
        ds = [d for d in im["dets"] if d["label"] == label and d["conf"] >= conf and d["inside"]]
        box = gt.get(im["id"])
        good = [d for d in ds if box is not None and on_box(d["box"], box, iou)]
        wrong += len(ds) - len(good)
        hit[im["id"]] = bool(good)
    out = {"wrong": wrong}
    for g, ids in groups.items():
        ids = [i for i in ids if i in hit]
        out[g] = f"{sum(hit[i] for i in ids)}/{len(ids)}"
    return out
