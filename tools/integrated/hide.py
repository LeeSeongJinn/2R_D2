"""모델에 주는 사진에서 시키지 않은 물건을 지운다. 부딪힘 검사와는 상관없다."""
from __future__ import annotations

import cv2
import numpy as np

import spot as sp
from bedside_core.safety import body

from .settings import C

SEE, HAND = C["see"], C["hand"]


class Alone:
    """모델에 주는 사진에서 시키지 않은 물건만 지운다. 모델은 물건을 하나씩 놓고 배워서, 여럿이 보이면 다른 것으로 간다 (2026-12-29: 휴지를 시켰는데 컵 쪽으로).
    지우는 것은 모델이 보는 사진뿐이다. 부딪힘 검사(guard)는 그 물건들을 그대로 피한다."""

    def __init__(self, policy, st, hide, mine):
        """st: 카메라 자세를 아는 Station. hide(), mine(): 지울 것과 남길 것 [body.Post], 홈에서 잰 자리."""
        self.policy, self.st, self.hide, self.mine = policy, st, hide, mine

    def __getattr__(self, name):
        """step(단계): 단계마다 글이 다른 모델이면 그 단계로 묻되, 사진은 똑같이 지운다 (vla_whole.py). 단계를 모르는 모델이면 없는 것."""
        if name in ("place", "tip", "tissue_z"):
            return getattr(self.__dict__.get("policy"), name)
        if name != "step" or not hasattr(self.__dict__.get("policy"), "step"):
            raise AttributeError(name)
        return lambda step, **at: Alone(self.policy.step(step, **at), self.st, self.hide, self.mine)

    def ask(self, img, now, width):
        if width > HAND["open"]:                                          # 쥔 뒤에는 든 물건이 화면에서 움직이므로 지우지 않는다
            img = self.clean(img, now)
        return self.policy.ask(img, now, width)

    def clean(self, img, now):
        pose, size = sp.camera_pose(now, self.st.links, self.st.hand, self.st.tcp), img.shape[:2]
        gone, kept = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
        for o in self.hide():
            gone |= self._where(o, pose, size, SEE["erase"])
        for o in self.mine():                                     # 앞뒤로 겹쳐 보이면 시킨 물건을 남긴다
            kept |= self._where(o, pose, size, SEE["keep"])
        gone[kept > 0] = 0
        if not gone.any():
            return img
        small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)       # 작게 줄여 둘레의 탁자색으로 메운다 (빠르고, 모델도 작은 사진을 본다)
        hole = cv2.dilate((cv2.resize(gone | kept, small.shape[1::-1], interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        fill = cv2.resize(cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA), img.shape[1::-1])      # kept도 메워 두어야 남길 물건의 색이 번지지 않는다
        return np.where(gone[..., None] > 0, fill, img)

    def _where(self, o, pose, size, more: int):
        """그 물건이 화면에서 차지하는 자리 (H, W) 0/1. more: 둘레로 넓히는 픽셀."""
        out, p = np.zeros(size, np.uint8), body.shell(o, SEE["table_z"])
        p = p[(p - pose[:3, 3]) @ pose[:3, 2] > 0.03]             # 카메라 뒤에 있는 점은 화면에 없다
        if len(p) >= 3:
            u = np.clip(sp.pixels(p, self.st.k, pose), -3000, 3000)
            cv2.fillConvexPoly(out, cv2.convexHull(np.round(u).astype(np.int32)), 1)
            out = cv2.dilate(out, np.ones((2 * more + 1, 2 * more + 1), np.uint8)) if more else out
        return out
