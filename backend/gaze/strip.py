"""책상 사진에서 고정해 둔 흰 멀티탭을 색과 모양으로 찾는다. 눈으로 멀티탭을 보면 충전기 꽂기를 시작하려고 쓴다. 로봇을 움직이지 않는다.

학습한 모델은 멀티탭을 배우지 않았다. 꽂는 자리는 이것으로 정하지 않는다 (로봇은 따로 재 둔 자리를 쓴다).
2026-12-30: 실제 책상 카메라 64장 중 62장 (한 자리), 책상 사진 41장 중 37장. 못 찾은 사진 4장은 접시와 손이 멀티탭을 가린 것. 찾은 자리는 모두 멀티탭.
"""
from __future__ import annotations

import cv2
import numpy as np

NAME = "power_strip"
WIDTH, LENGTH, FILL = (25, 48), (100, 175), 0.68      # 640x480 화소. 온전히 보이면 31~40 x 143~150, 채운 비율 0.71~0.91


def find(frame):
    """멀티탭의 마스크. 없거나 둘 이상이면 None (어느 것인지 모르면 고르지 못하게 한다)."""
    light, a, b = [c.astype(int) for c in cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))]
    wood = np.median(b[100:420, 200:460])
    m = ((b < wood - 5) & (b > 116) & (light > 118) & (abs(a - 128) < 7)).astype(np.uint8)      # 나무보다 덜 노랗고 밝은 흰색
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5))), cv2.MORPH_OPEN, np.ones((9, 9)))
    out = []                                          # 로봇 받침대도 희고 길쭉하다: 기준을 이보다 엄하게(-6~-10) 하면 받침대가 갈라져 멀티탭처럼 보였다 (실시간 32장 중 13장만 찾음)
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        w, n = sorted(cv2.minAreaRect(c)[1])
        if WIDTH[0] <= w <= WIDTH[1] and LENGTH[0] <= n <= LENGTH[1] and cv2.contourArea(c) >= FILL * w * n:
            out.append(c)
    return cv2.drawContours(np.zeros(m.shape, np.uint8), out, 0, 1, -1) if len(out) == 1 else None


def added(seg):
    """seg(사진) → [Obj]에 멀티탭을 더한다. 모델이 멀티탭을 다른 물건(휴지 갑)으로 본 것은 뺀다."""
    from desk_seg import box_iou, from_mask

    def run(frame) -> list:
        mask = find(frame)
        strip = None if mask is None else from_mask(NAME, 1.0, mask)
        found = seg(frame)
        return found if strip is None else [o for o in found if box_iou(o.box, strip.box) < 0.5] + [strip]
    return run
