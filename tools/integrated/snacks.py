"""물건을 모두 과자도 아는 모델(pick.yaml snack_rfdetr, objects-rfdetr v4) 하나로 찾고, 과자는 따로 둔다. 과자를 손이나 다른 물건으로 세지 않게 (2026-12-31 사용자).
전에는 병, 컵, 휴지 갑, 충전기를 v2로 찾았다. v2가 앞에 있는 병을 놓쳐 물을 거절했다 (실물 2026-12-31 15:56). v4를 못 켜면 전처럼 v2로 찾는다.
접시는 세지 않는다: 과자 윤곽에 접시가 들어 있어도 책상에서 솟은 점(과자)만 잰다. 로봇에 명령하지 않는다."""
from __future__ import annotations

import math

import cv2
import numpy as np
import spot as sp
from bedside_core.safety import body
from eyes import open_eyes

from .settings import C

SEE = C["see"]["snack"]


class WithSnack:
    """eyes.find와 같다. 접시째 과자를 충전기나 휴지 갑으로 본 것은 빼고, 과자 윤곽은 masks에 둔다 (마지막에 본 사진의 것)."""

    def __init__(self, eyes, snack):
        self.eyes, self.snack, self.masks = eyes, snack, []

    def __getattr__(self, name):
        return getattr(self.eyes, name)

    def find(self, img, whole: bool = False) -> list:
        if self.eyes is self.snack:
            every = self.eyes.find(img, whole=whole)
            self.masks = [np.asarray(s.mask, bool) for s in every if s.label == "snack"]
            return self._right([f for f in every if f.label != "snack"])
        found, self.masks = self.eyes.find(img, whole=whole), []
        if self.snack is None:
            return found
        try:
            self.masks = [np.asarray(s.mask, bool) for s in self.snack.find(img, whole=whole) if s.label == "snack"]
        except RuntimeError as e:                                 # 전처럼 과자를 모르는 것으로 센다 (출발하지 않는 쪽)
            print(f"과자를 아는 모델이 멈춰 과자를 모르는 물건으로 봅니다: {e}", flush=True)
            self.snack = None
        return self._right(found)

    def _right(self, found: list) -> list:
        wrong = lambda f: f.label in ("charger", "tissue_box") and any((np.asarray(f.mask, bool) & m).sum() > 0.5 * m.sum() for m in self.masks)  # noqa: E731
        return [f for f in found if not wrong(f)]

    def close(self) -> None:
        for e in {id(e): e for e in (self.eyes, self.snack) if e is not None}.values():
            e.close()


def with_snack(c: dict):
    """c: pick.yaml eyes. 과자를 아는 모델로 모두 찾는다. 못 켜면 알리고 평소 눈(rfdetr)만 쓴다."""
    try:
        snack = open_eyes({**c, "rfdetr": c["snack_rfdetr"]})
    except Exception as e:
        print(f"과자를 아는 모델을 켜지 못해 평소 모델로 찾고 과자는 모르는 물건으로 봅니다: {e}", flush=True)
        snack = None
    if snack is not None and "snack" not in snack.knows:
        snack.close()
        snack = None
    return WithSnack(open_eyes(c) if snack is None else snack, snack)


def posts(masks, depth_m, k, t) -> list:
    """과자 윤곽들 → 선 과자만 덮은 [body.Post]. 책상에서 SEE["up"]보다 낮은 점(접시)은 뺀다."""
    out = []
    for m in masks:
        p = sp._points(depth_m, cv2.erode(np.asarray(m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, k, t)
        p = p[p[:, 2] > C["see"]["table_z"] + SEE["up"]]
        if len(p) < SEE["points"]:
            continue
        p = p[np.hypot(*(p[:, :2] - np.median(p[:, :2], axis=0)).T) < SEE["reach"]]      # 가장자리에서 뒤로 번진 깊이
        if len(p) < SEE["points"]:
            continue
        (x, y), (w, h), turn = cv2.minAreaRect((p[:, :2] * 1000).astype(np.float32))
        out.append(body.Post("과자", x / 1000, y / 1000, max(w / 2000, 0.005), math.radians(turn), float(np.percentile(p[:, 2], 98)), max(h / 2000, 0.005)))
    return out
