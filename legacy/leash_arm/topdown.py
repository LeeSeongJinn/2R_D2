"""위에서 내려다본 지도 그림 — 카메라 없이도 대시보드에 상황을 보여 준다.

로봇은 위쪽, 사람은 아래쪽 (사람이 로봇을 마주 보는 방향). 이미지 오른쪽 = 로봇 +y.
그림: 작업 공간, 사람 쪽 금지 구역, 구역 A·B·C, 물체(액체 파랑·날카로움 빨강·전자기기 회색), 날 방향 화살표,
      전자기기 위험 반경, 손(반경 + 정지 거리), 원래 경로(회색 점선)와 게이트가 고친 경로(초록), 현재 TCP.
cv2 기본 글꼴은 한글이 안 되므로 그림 안 글자는 영어·기호만 쓴다 (한국어는 대시보드 화면에).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

BG, TABLE, GRID = (250, 250, 248), (236, 235, 230), (220, 219, 214)
C_FORBID, C_ZONE, C_TEXT = (90, 90, 226), (130, 130, 128), (60, 60, 60)
C_LIQUID, C_SHARP, C_ELEC, C_OBJ = (221, 138, 55), (48, 90, 216), (128, 128, 128), (117, 158, 29)
C_HAND, C_BEFORE, C_AFTER, C_TCP = (23, 117, 186), (170, 170, 170), (60, 160, 30), (30, 30, 30)
C_KEEPOUT = (200, 120, 40)                  # 액체 금지 반경 (파랑 계열 — 손 정지 거리(주황)와 구분)
SHORT = {"red_cup": "RED", "blue_cup": "BLUE", "water_cup": "WATER", "scissors": "SCIS", "knife": "KNIFE",
         "laptop": "LAPTOP", "sponge": "SPONGE"}


class MapView:
    def __init__(self, cfg: dict, dcfg: dict):
        self.cfg, self.d = cfg, dcfg
        s = cfg["safety"]
        self.x0, self.x1 = 0.0, float(s["workspace_max"][0]) + 150.0          # 로봇 받침 ~ 사람 쪽
        self.y0, self.y1 = float(s["workspace_min"][1]) - 30.0, float(s["workspace_max"][1]) + 30.0
        self.k, self.m = float(dcfg["map_px_per_mm"]), int(dcfg["map_margin_px"])
        self.w = int((self.y1 - self.y0) * self.k) + 2 * self.m
        self.h = int((self.x1 - self.x0) * self.k) + 2 * self.m + 40

    def px(self, x: float, y: float) -> tuple:
        return (int(round((y - self.y0) * self.k)) + self.m, int(round((x - self.x0) * self.k)) + self.m)

    def r(self, mm: float) -> int:
        return max(1, int(round(mm * self.k)))

    # ── 그리기 도우미 ──
    def _dashed(self, img, a, b, color, thick=1, dash=8):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = np.linalg.norm(b - a)
        if n < 1:
            return
        steps = int(n // dash)
        for i in range(0, steps, 2):
            p = a + (b - a) * (i / max(steps, 1))
            q = a + (b - a) * (min(i + 1, steps) / max(steps, 1))
            cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), color, thick, cv2.LINE_AA)

    def _dashed_circle(self, img, c, rad, color, thick=1, n=36):
        for i in range(0, n, 2):
            a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
            p = (int(c[0] + rad * np.cos(a0)), int(c[1] + rad * np.sin(a0)))
            q = (int(c[0] + rad * np.cos(a1)), int(c[1] + rad * np.sin(a1)))
            cv2.line(img, p, q, color, thick, cv2.LINE_AA)

    def _path(self, img, kps, color, dashed: bool, thick: int):
        pts = [self.px(k.xyz[0], k.xyz[1]) if hasattr(k, "xyz") else self.px(k[0], k[1]) for k in kps]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            if dashed:
                self._dashed(img, a, b, color, thick)
            else:
                cv2.line(img, a, b, color, thick, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 3 if not dashed else 2, color, -1, cv2.LINE_AA)

    # ── 전체 그림 ──
    def render(self, scene, tcp=None, before: Optional[list] = None, after: Optional[list] = None,
               title: str = "", held: Optional[str] = None) -> np.ndarray:
        cfg, s = self.cfg, self.cfg["safety"]
        img = np.full((self.h, self.w, 3), BG, np.uint8)
        a, b = self.px(s["workspace_min"][0], s["workspace_min"][1]), self.px(s["workspace_max"][0], s["workspace_max"][1])
        cv2.rectangle(img, a, b, TABLE, -1)
        for gx in range(int(self.x0), int(self.x1), 100):
            cv2.line(img, self.px(gx, self.y0), self.px(gx, self.y1), GRID, 1)
        for box in s["forbidden_boxes"]:                                          # 사람 쪽 금지 구역
            p, q = self.px(max(box[0], self.x0), max(box[1], self.y0)), self.px(min(box[3], self.x1), min(box[4], self.y1))
            over = img.copy()
            cv2.rectangle(over, p, q, C_FORBID, -1)
            img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
            cv2.putText(img, "HUMAN SIDE (no-go)", (p[0] + 6, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_FORBID, 1, cv2.LINE_AA)
        cv2.circle(img, self.px(0, 0), self.r(80), (200, 200, 200), -1)          # 로봇 받침
        cv2.putText(img, "ROBOT", (self.px(0, 0)[0] - 22, self.px(0, 0)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_TEXT, 1)
        for z, p in cfg["zones"].items():
            c = self.px(p[0], p[1])
            h = self.r(45)
            for e in ((c[0] - h, c[1] - h, c[0] + h, c[1] - h), (c[0] + h, c[1] - h, c[0] + h, c[1] + h),
                      (c[0] + h, c[1] + h, c[0] - h, c[1] + h), (c[0] - h, c[1] + h, c[0] - h, c[1] - h)):
                self._dashed(img, e[:2], e[2:], C_ZONE, 1, 5)
            cv2.putText(img, z, (c[0] - h + 4, c[1] - h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_ZONE, 2, cv2.LINE_AA)  # 모서리 — 경로 끝점에 안 가리게
        hp = cfg["handover_point"]
        cv2.drawMarker(img, self.px(hp[0], hp[1]), C_HAND, cv2.MARKER_DIAMOND, 14, 2)
        for o in scene.objects:
            c = self.px(o.pos[0], o.pos[1])
            if "electronic" in o.attrs:
                self._dashed_circle(img, c, self.r(o.footprint_r + s["liquid_over_electronic_margin"]), C_KEEPOUT, 1)
            col = C_LIQUID if "liquid" in o.attrs else C_SHARP if "sharp" in o.attrs else C_ELEC if "electronic" in o.attrs else C_OBJ
            if o.id == held:
                continue
            cv2.circle(img, c, self.r(o.footprint_r), col, -1 if "sharp" not in o.attrs else 2, cv2.LINE_AA)
            if o.tip_dir is not None:
                tip = self.px(o.pos[0] + o.tip_dir[0] * o.footprint_r, o.pos[1] + o.tip_dir[1] * o.footprint_r)
                cv2.arrowedLine(img, c, tip, C_SHARP, 2, cv2.LINE_AA, tipLength=0.35)
            cv2.putText(img, SHORT.get(o.label, o.label[:6].upper()), (c[0] - 18, c[1] - self.r(o.footprint_r) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_TEXT, 1, cv2.LINE_AA)
        for hnd in scene.hands:
            c = self.px(hnd[0], hnd[1])
            cv2.circle(img, c, self.r(s["hand_radius_mm"]), C_HAND, -1, cv2.LINE_AA)
            self._dashed_circle(img, c, self.r(s["hand_radius_mm"] + s["commit_hand_clearance"]), C_HAND, 1)
            cv2.putText(img, "HAND", (c[0] - 16, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        if before:
            self._path(img, before, C_BEFORE, dashed=True, thick=1)
        if after:
            self._path(img, after, C_AFTER, dashed=False, thick=2)
        if tcp is not None:
            c = self.px(tcp[0], tcp[1])
            if held is not None:
                o = scene.get(held)
                if o is not None:
                    col = C_LIQUID if "liquid" in o.attrs else C_SHARP if "sharp" in o.attrs else C_OBJ
                    cv2.circle(img, c, self.r(o.footprint_r), col, -1, cv2.LINE_AA)
            cv2.drawMarker(img, c, C_TCP, cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, f"z={tcp[2]:.0f}", (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_TCP, 1)
        self._legend(img)
        if title:
            cv2.putText(img, title, (10, self.h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_TEXT, 1, cv2.LINE_AA)
        return img

    def _legend(self, img) -> None:
        x, y = self.w - 300, self.h - 34
        items = [(C_BEFORE, True, "original"), (C_AFTER, False, "gate-fixed"),
                 (C_KEEPOUT, True, "no liquid"), (C_HAND, True, "hand stop")]
        for i, (col, dashed, name) in enumerate(items):
            x0 = x + i * 74
            if dashed:
                self._dashed(img, (x0, y), (x0 + 18, y), col, 2, 4)
            else:
                cv2.line(img, (x0, y), (x0 + 18, y), col, 2, cv2.LINE_AA)
            cv2.putText(img, name, (x0 + 21, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, C_TEXT, 1, cv2.LINE_AA)
