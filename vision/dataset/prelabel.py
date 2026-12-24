"""학습 사진의 초벌 라벨: 색으로 물건을 찾고 SAM으로 윤곽을 딴다. 사람이 고칠 것을 전제로 한다.

이 책상과 이 물건(빨간 컵, 파란 자갈 물통, 분홍 곽티슈, 흰 어댑터)에만 맞는 규칙이다. 로봇에서 쓰는 검출기가 아니다.
충전기는 어댑터만 라벨한다 (선 제외).
"""
from __future__ import annotations

import cv2
import numpy as np

CLASSES = ("cup", "bottle", "tissue_box", "charger")


def _blobs(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return sorted(((int(st[i, 4]), lab == i) for i in range(1, n) if st[i, 4] >= min_area), key=lambda b: -b[0])


def _grow(mask, px):
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)) > 0


def _open(mask, k=3):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) > 0


def find_seeds(img, bg, area, want, rise=None, desk=None) -> dict:
    """rise: 빈 책상보다 카메라 쪽으로 나온 거리(mm). 책상과 밝기가 비슷한 흰 어댑터를 찾는 데 쓴다. desk: 책상 윗면(충전기는 여기서만)
    이름 → 물건의 대략적인 영역(bool). want에 있는 이름만 찾고, 못 찾으면 뺀다."""
    diff = np.abs(img.astype(np.int16) - bg).max(2) > 22
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ok = diff & (area > 0)
    diff_v = img.astype(np.int16).min(2) - bg.min(2).astype(np.int16)   # 흰 물건은 가장 어두운 색도 밝아진다
    red = _open(ok & (s > 110) & ((h < 12) | (h > 168)))
    blue = _open(ok & (h > 88) & (h < 108) & (s > 55) & (v > 70))
    pink = _open(ok & (h > 112) & (h < 165) & (s > 18) & (s < 80) & (v > 95), 5)
    if rise is not None:                             # 곽의 옆면은 분홍이 옅다. 책상에서 솟은 곳에서만 느슨하게
        pink |= _open((area > 0) & (rise > 25) & (h > 112) & (h < 172) & (s > 8) & (s < 80) & (v > 80), 5)
    white = _open(ok & (s < 62) & (v > 148) & ~pink & (diff_v > 18))
    out = {}
    for name, m, least in (("cup", red, 250), ("bottle", _close(blue), 500), ("tissue_box", _close(pink), 1200)):
        b = _blobs(m, least) if name in want else []
        if b:
            near = _grow(b[0][1], 12)
            keep = b[0][1].copy()
            for _, x in b[1:]:                       # 가려지거나 반사로 끊긴 조각
                if (x & near).any():
                    keep |= x
            out[name] = keep
    whites = _blobs(white, 60)
    if "bottle" in out and rise is not None:         # 푸르게 보이는 뚜껑(s 62 이상)은 위 white에서 빠진다
        lid = _open((area > 0) & (h > 85) & (h < 118) & (s > 20) & (s < 100) & (v > 150) & (rise > 15) & ~out["bottle"], 5)
        near = _grow(out["bottle"], 9)
        whites = [b for b in whites if not (b[1] & lid).any()] + [(n, x) for n, x in _blobs(lid, 150) if (x & near).any()] \
            + [b for b in whites if (b[1] & lid).any()]
    if "bottle" in out:                              # 흰 뚜껑
        i = next((i for i, (n, x) in enumerate(whites) if n < 3200 and _on_axis_end(out["bottle"], x)), None)
        if i is not None:
            cap = whites.pop(i)[1]
            if rise is not None:                     # 그늘진 쪽까지. SAM에 줄 상자가 뚜껑을 자르지 않게
                for n, x in _blobs(_open((area > 0) & (s < 62) & (v > 115) & (rise > 15) & ~pink & ~_grow(blue, 1), 5), 60):
                    if n < 3200 and (x & cap).any():
                        cap = cap | (x & _grow(cap, 14))
            out["bottle"] = _close(out["bottle"] | cap, 15)
    if "charger" in want:
        dark = v < 75                                # 어댑터에는 검은 선이 붙어 있다
        on_desk = area > 0 if desk is None else desk > 0
        taken = np.zeros(ok.shape, bool)
        for m in out.values():
            taken |= _grow(m, 3)
        pale = (area > 0) & (s < 62) & (v > 105) & (diff_v > -8) & ~pink
        cand = _open(pale & (diff_v > 10) & diff)
        if rise is not None:
            cand |= _open(pale & (rise > 7) & (rise < 70), 5)
        best = (0.6, None)
        # 어댑터는 푸른 기가 도는 흰색(h 100, s 44~48, v 195~204). 노출이 바뀌어 밝아진 책상은 s 20 미만, 휴지는 h 125 근처
        bluish = _open((area > 0) & (h > 90) & (h < 113) & (s > 30) & (s < 66) & (v > 165) & ~taken_by(out, ("bottle", "cup"), ok.shape)
                       & (diff if rise is None else diff | (rise > 7)))
        bright = [(n, x, True) for n, x in _blobs(bluish, 90)] + [(n, x, False) for n, x in whites]
        for n, x, is_white in bright + [(n, x, False) for n, x in _blobs(cand & ~taken, 90)]:
            if not 90 <= n <= 3500 or (x & on_desk).sum() < 0.8 * n or _solidity(x) < 0.7 or _aspect(x) > 3.2:
                continue
            ring = _grow(x, 7) & ~x
            inside = "tissue_box" in out and _inside(out["tissue_box"], x)
            score = (min(1.0, diff_v[x].mean() / 40) + min(1.5, (ring & dark).sum() / 25)
                     + min(1.0, n / 900) + (0 if rise is None else min(1.0, max(0.0, float(np.median(rise[x])) / 12)))
                     + (1.5 if is_white else 0)      # 선이 만든 고리 안쪽보다 정말 흰 것을 먼저
                     - (1.5 if inside and not is_white else 0.5 if inside else 0))
            if score > best[0]:
                best = (score, x)
        if best[1] is not None:
            out["charger"] = best[1]
    return out


def taken_by(found, names, shape):
    m = np.zeros(shape, bool)
    for n in names:
        if n in found:
            m |= _grow(found[n], 3)
    return m


def fill_box(mask, seed, others) -> np.ndarray:
    """곽티슈: 튀어나온 휴지는 빼고, 휴지 때문에 파인 곳은 볼록하게 메운다. 다른 물건 자리는 뺀다. seed: 분홍 부분."""
    body = _open(mask & seed, 5)
    if body.sum() < 0.5 * mask.sum():
        return mask
    out = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.argwhere(body)[:, ::-1].astype(np.int32)), 1)
    out = out > 0
    for m in others:
        out &= ~m
    return out


def _solidity(mask) -> float:
    c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return float(mask.sum() / max(1.0, cv2.contourArea(cv2.convexHull(c))))


def _aspect(mask) -> float:
    w, h = cv2.minAreaRect(np.argwhere(mask)[:, ::-1].astype(np.float32))[1]
    return max(w, h) / max(1.0, min(w, h))


def _inside(outer, x) -> bool:
    hull = cv2.convexHull(np.argwhere(outer)[:, ::-1].astype(np.int32))
    cy, cx = np.argwhere(x).mean(0)
    return cv2.pointPolygonTest(hull, (float(cx), float(cy)), False) >= 0


def _on_axis_end(body, x) -> bool:
    """흰 조각 x가 물통 몸통의 긴 축 끝에 붙어 있는가."""
    p = np.argwhere(body)[:, ::-1].astype(float)
    c = p.mean(0)
    w, vec = np.linalg.eigh(np.cov((p - c).T))
    axis, side = vec[:, 1], vec[:, 0]
    along, half_w = np.abs((p - c) @ axis).max(), np.percentile(np.abs((p - c) @ side), 95)
    q = np.argwhere(x)[:, ::-1] - c
    a, off = abs((q @ axis).mean()), abs((q @ side).mean())
    return 0.75 * along < a < along + 1.6 * half_w and off < 1.2 * half_w


def _close(mask, k=9):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0


def box_of(mask, pad=0) -> list:
    ys, xs = np.nonzero(mask)
    hh, ww = mask.shape
    return [max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(ww - 1, int(xs.max()) + pad), min(hh - 1, int(ys.max()) + pad)]


def iou(a, b) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def polygons(mask, eps=0.8, min_area=40) -> list:
    """윤곽 → 다각형들 [(N, 2) 픽셀]. 가려져 나뉜 물건은 여러 개."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = [cv2.approxPolyDP(c, eps, True)[:, 0, :] for c in cs if cv2.contourArea(c) >= min_area]
    return [p for p in sorted(out, key=lambda p: -cv2.contourArea(p)) if len(p) >= 3]


def clean(mask, seed) -> np.ndarray:
    """SAM 결과에서 seed와 닿는 조각만 남기고 작은 구멍을 메운다."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    keep = np.zeros(mask.shape, bool)
    for i in range(1, n):
        x = lab == i
        if (x & seed).any() and x.sum() >= 40:
            keep |= x
    holes = ~keep
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    for i in range(1, n):
        if st[i, 4] < 60:
            keep |= lab == i
    return keep


def split_overlap(masks: dict, seeds: dict) -> dict:
    """두 물건이 같은 픽셀을 가지면 색으로 찾은 쪽에 준다. 둘 다 아니면 작은 물건(앞에 있는 경우가 많다)에 준다."""
    out = {k: m.copy() for k, m in masks.items()}
    names = sorted(out, key=lambda k: out[k].sum())
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = out[a] & out[b]
            if both.any():
                to_b = both & seeds[b] & ~seeds[a]
                out[a] &= ~to_b
                out[b] &= ~(both & ~to_b)
    return out


def unlabeled(img, rise, desk, polys, least=250) -> int:
    """빈 책상보다 솟은 흰 것(병뚜껑, 어댑터, 휴지)인데 라벨이 없는 가장 큰 덩어리의 픽셀 수 (least보다 작으면 0). 윤곽 근처의 깊이 번짐은 뺀다."""
    done = np.zeros(rise.shape, np.uint8)
    for ps in polys.values():
        cv2.fillPoly(done, [np.int32(p) for p in ps], 1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b = _blobs(_open((hsv[..., 1] < 62) & (hsv[..., 2] > 148) & (rise > 10) & (rise < 400) & (desk > 0) & ~_grow(done > 0, 3), 5), least)
    return b[0][0] if b else 0


def doubts(name, mask, seed) -> list:
    """사람이 먼저 볼 이유들."""
    why = []
    n = int(mask.sum())
    lo, hi = {"cup": (600, 9000), "bottle": (1500, 16000), "tissue_box": (2500, 22000), "charger": (350, 4500)}[name]
    if not lo <= n <= hi:
        why.append(f"{name} 크기 {n}px")
    if (mask & seed).sum() < 0.75 * seed.sum():
        why.append(f"{name} 색으로 찾은 영역과 다름")
    if name == "charger" and _aspect(mask) > 3.5:
        why.append("charger 너무 길쭉함 (선일 수 있음)")
    if _solidity(mask) < 0.85:
        why.append(f"{name} 모양이 들쭉날쭉하거나 가려짐")
    return why
