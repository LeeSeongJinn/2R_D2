"""손목 카메라의 컬러와 깊이로 입이 어디 있는지 잰다 (먹여주기). 로봇에 명령하지 않고 영상을 저장하지 않는다.

얼굴 점 478개는 MediaPipe Face Landmarker가 찾고(시선 추적과 같은 방식), 거리는 깊이 카메라 값을 쓴다.
사람이 움직이거나 애매하면 재지 않고 NotSeen(이유)을 낸다. ROS는 import하지 않고, MediaPipe는 Faces를 만들 때만 읽는다.
길이 m, T는 base_T_camera(4x4). 설계: docs/superpowers/specs/2026-12-25-stick-snack-design.md
못 하는 것: 손이나 마스크로 가린 입은 가린 줄 모른다 (가린 것의 겉을 입으로 재므로 실제보다 앞에서 멈춘다).
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .locate import cloud

MODEL = "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
# MediaPipe 얼굴 점 번호. 입술은 바깥 테두리와 안쪽 테두리 사이만 쓴다: 벌린 입 안은 더 멀게 재진다
OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
EYES, CHIN = (33, 263), 200      # 사람의 오른쪽·왼쪽 눈꼬리, 턱 앞쪽 가운데


class NotSeen(RuntimeError):
    """입을 재지 못한 이유 (사람에게 그대로 말한다)."""


@dataclass(frozen=True)
class Mouth:
    point: np.ndarray            # 입술 한가운데
    facing: np.ndarray           # 얼굴이 보는 방향 (길이 1)
    eyes: float                  # 두 눈꼬리 사이. 거리값이 맞는지 보는 자


class Faces:
    """그림(BGR) → 얼굴마다 점 478개의 화면 자리 [(478, 2)]. 모델이 없으면 처음 한 번 받는다."""

    def __init__(self, folder: Path):
        import urllib.request

        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        folder.mkdir(parents=True, exist_ok=True)
        at = folder / MODEL.rsplit("/", 1)[1]
        if not at.is_file():
            part = at.with_suffix(".part")
            urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/" + MODEL, part)
            part.replace(at)
        self.mp = mp
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(at)), running_mode=vision.RunningMode.IMAGE, num_faces=2))

    def __call__(self, bgr: np.ndarray) -> list:
        h, w = bgr.shape[:2]
        im = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return [np.array([(p.x * w, p.y * h) for p in f], float) for f in self.lm.detect(im).face_landmarks]

    def close(self) -> None:
        self.lm.close()


def lips(px: np.ndarray, shape) -> np.ndarray:
    """입술만 1인 그림."""
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [px[OUTER].round().astype(np.int32)], 1)
    cv2.fillPoly(m, [px[INNER].round().astype(np.int32)], 0)
    return m


def _at(px, depth, K, T, r: int) -> np.ndarray:
    """얼굴 점 하나의 자리. 둘레 거리값의 중앙값을 쓴다."""
    x, y = (int(round(v)) for v in px)
    near = depth[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
    near = near[near > 0]
    if not near.size:
        raise NotSeen("얼굴의 거리값이 없어요")
    z = float(np.median(near))
    return T[:3, :3] @ [(px[0] - K[0, 2]) * z / K[0, 0], (px[1] - K[1, 2]) * z / K[1, 1], z] + T[:3, 3]


def measure(faces: list, depth: np.ndarray, K: np.ndarray, T: np.ndarray, c: dict) -> Mouth:
    """한 장에서 입을 잰다. faces: Faces의 결과, depth: 컬러에 맞춘 깊이(m, 0은 값 없음), c: perception.yaml mouth."""
    if len(faces) != 1:
        raise NotSeen("얼굴이 안 보여요" if not faces else "얼굴이 여러 개 보여요")
    px, (h, w), e = np.asarray(faces[0], float), depth.shape, c["edge_px"]
    used = px[[*OUTER, *EYES, CHIN]]
    if not np.isfinite(used).all() or (used < e).any() or (used > [w - 1 - e, h - 1 - e]).any():
        raise NotSeen("얼굴이 화면 끝에 걸려 있어요")
    m = lips(px, depth.shape)
    z = depth[(m > 0) & (depth > 0)]
    if z.size < max(c["min_valid"] * m.sum(), c["min_px"]):
        raise NotSeen(f"입의 거리값이 부족해요 ({z.size}/{int(m.sum())})")
    lo, mid, hi = np.percentile(z, [10, 50, 90])
    if not c["range_m"][0] <= mid <= c["range_m"][1]:
        raise NotSeen(f"입까지의 거리가 {mid * 100:.0f}cm예요. {c['range_m'][0] * 100:.0f}~{c['range_m'][1] * 100:.0f}cm에서만 재요")
    if hi - lo > c["spread_m"]:
        raise NotSeen(f"입 주변의 거리가 고르지 않아요 ({(hi - lo) * 100:.1f}cm). 무언가 앞을 가린 것 같아요")
    point = np.median(cloud(np.where((m > 0) & (np.abs(depth - mid) <= c["spread_m"]), depth, 0), K, T), axis=0)
    right, left, chin = (_at(px[i], depth, K, T, c["patch_px"]) for i in (*EYES, CHIN))
    eyes = float(np.linalg.norm(left - right))
    if not c["eyes_m"][0] <= eyes <= c["eyes_m"][1]:
        raise NotSeen(f"얼굴 크기가 맞지 않아요 (눈꼬리 사이 {eyes * 100:.1f}cm). 거리값이 틀렸을 수 있어요")
    out = np.cross(left - right, (left + right) / 2 - chin)
    size = float(np.linalg.norm(out))
    if size < 1e-6:
        raise NotSeen("얼굴 방향을 알 수 없어요")
    facing, to_cam = out / size, T[:3, 3] - point
    turn = math.degrees(math.acos(float(np.clip(facing @ to_cam / np.linalg.norm(to_cam), -1, 1))))
    if turn > c["max_turn_deg"]:
        raise NotSeen(f"얼굴이 카메라에서 {turn:.0f}도 돌아가 있어요")
    return Mouth(point, facing, eyes)


def spread(mouths) -> float:
    """서로 가장 멀리 떨어진 두 입 자리의 거리."""
    p = np.array([m.point for m in mouths])
    return float(np.linalg.norm(p[:, None] - p[None], axis=2).max())


def settled(mouths, c: dict) -> Mouth:
    """잇달아 잰 여러 장 → 하나. 그 사이 머리가 움직였으면 NotSeen."""
    far = spread(mouths)
    if far > c["still_m"]:
        raise NotSeen(f"머리가 움직이고 있어요 ({far * 100:.1f}cm)")
    f = np.mean([m.facing for m in mouths], axis=0)
    return Mouth(np.median([m.point for m in mouths], axis=0), f / np.linalg.norm(f), float(np.median([m.eyes for m in mouths])))


def find(shot, c: dict, seen=lambda got: None) -> Mouth:
    """frames장을 잇달아 재서 서로 still_m 안이면 돌려준다. 한 장이라도 못 재면 처음부터 다시 센다. timeout_s를 넘으면 NotSeen.

    shot() → measure의 결과이거나 NotSeen을 낸다. 같은 사진을 두 번 주면 안 된다. seen: 한 장마다 결과(Mouth 또는 이유)를 받는다."""
    got, end, why = deque(maxlen=c["frames"]), time.monotonic() + c["timeout_s"], "얼굴이 안 보여요"
    while time.monotonic() < end:
        try:
            got.append(shot())
            seen(got[-1])
        except NotSeen as e:
            got.clear()
            why = str(e)
            seen(e)
            continue
        if len(got) == c["frames"]:
            try:
                return settled(got, c)
            except NotSeen as e:
                why = str(e)
    raise NotSeen(why)
