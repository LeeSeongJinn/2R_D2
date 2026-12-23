"""RGB-D 장면의 저장, 불러오기, 점군 변환. 카메라와 로봇에 연결하지 않는다.

한 장면 = <root>/<세션>/<장면 id>/<번호 2자리>/
  color.png        컬러 (BGR 8bit)
  depth.png        정렬된 깊이 원본 단위(uint16) 프레임 중앙값. 0 = 값 없음
  frames.npz       정렬된 깊이 원본 프레임 전부 (N, H, W) uint16
  depth_view.jpg   눈으로 보기용 색 입힌 깊이
  meta.json        K, 왜곡 계수, depth_scale_m, 자세, hand-eye, 물체 목록, 품질
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

FORMAT = 1
POSTURES = ("standing", "lying")


# ---------------------------------------------------------------- 장면 목록
def parse_object(spec: str, catalog: dict) -> dict:
    """"bottle:lying" → {"name": "bottle", "posture": "lying"}. 목록에 없는 이름은 거부."""
    name, _, posture = spec.partition(":")
    if name not in catalog:
        raise ValueError(f"capture.objects에 없는 물체: {name}")
    if posture and posture not in POSTURES:
        raise ValueError(f"자세는 {POSTURES} 중 하나: {spec}")
    return {"name": name, "posture": posture or None}


def scene_specs(cap: dict) -> dict:
    """설정의 scenes를 id → 항목으로. id 중복, 잘못된 물체를 미리 거부한다."""
    out = {}
    for s in cap["scenes"]:
        sid = s["id"]
        if sid in out:
            raise ValueError(f"장면 id 중복: {sid}")
        if not sid or "/" in sid or sid.startswith("."):
            raise ValueError(f"장면 id는 폴더 이름으로 쓸 수 있어야 함: {sid!r}")
        if int(s["shots"]) < 1:
            raise ValueError(f"{sid}: shots는 1 이상")
        objs = [parse_object(o, cap["objects"]) for o in s.get("objects", [])]
        out[sid] = {**s, "objects": objs}
    return out


def shot_dirs(root: Path, session: str, scene: str) -> list:
    """완성된(meta.json이 있는) 촬영 폴더만 번호순으로."""
    d = Path(root) / session / scene
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and p.name.isdigit() and (p / "meta.json").is_file())


def next_shot_dir(root: Path, session: str, scene: str) -> Path:
    """비어 있는 다음 번호. 중간에 지운 번호는 다시 쓰지 않는다 (가장 큰 번호 + 1)."""
    d = Path(root) / session / scene
    used = [int(p.name) for p in d.iterdir() if p.is_dir() and p.name.isdigit()] if d.is_dir() else []
    return d / f"{max(used, default=0) + 1:02d}"


def progress(root: Path, session: str, specs: dict) -> list:
    """[(장면 id, 찍은 수, 목표 수, 설명)]"""
    return [(sid, len(shot_dirs(root, session, sid)), int(s["shots"]), s.get("desc", ""))
            for sid, s in specs.items()]


# ---------------------------------------------------------------- 깊이
def median_depth(frames: np.ndarray) -> np.ndarray:
    """(N, H, W) uint16 → (H, W) uint16. 0(값 없음)은 빼고 중앙값. 모든 프레임이 0이면 0."""
    f = np.asarray(frames)
    if f.ndim == 2:
        f = f[None]
    if f.ndim != 3 or f.shape[0] == 0:
        raise ValueError("깊이 프레임은 (N, H, W)")
    d = f.astype(np.float32)
    d[d == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(d, axis=0)
    return np.rint(np.nan_to_num(m, nan=0.0)).astype(np.uint16)


def valid_ratio(depth: np.ndarray) -> float:
    return float(np.count_nonzero(depth)) / depth.size


def depth_view(depth_mm: np.ndarray, near: float = 150.0, far: float = 900.0) -> np.ndarray:
    """확인용 그림. 값 없는 곳은 검정."""
    x = np.clip((depth_mm.astype(np.float32) - near) / (far - near), 0, 1)
    img = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_JET)
    img[depth_mm == 0] = 0
    return img


# ---------------------------------------------------------------- 좌표
def zyz_to_R(abc) -> np.ndarray:
    """두산 posx (A, B, C) ZYZ 오일러각(도) → R = Rz(A)·Ry(B)·Rz(C). leash_arm.geom.zyz_to_R과 같은 정의."""
    a, b, c = (math.radians(float(v)) for v in abc)

    def rz(t):
        return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])

    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return rz(a) @ ry @ rz(c)


def pose_to_T(posx) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = zyz_to_R(posx[3:6]), np.asarray(posx[:3], float)
    return T


def pose_moved(p0, p1) -> tuple:
    """두 posx 사이 (이동 mm, 회전 도)."""
    T0, T1 = pose_to_T(p0), pose_to_T(p1)
    dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    c = (np.trace(T0[:3, :3].T @ T1[:3, :3]) - 1) / 2
    return dist, math.degrees(math.acos(min(1.0, max(-1.0, c))))


def deproject(depth_mm: np.ndarray, K: np.ndarray, mask: Optional[np.ndarray] = None, step: int = 1) -> np.ndarray:
    """깊이(mm) → 카메라 좌표 점 (N, 3) mm. mask가 있으면 그 안만, 값 없는 점은 뺀다."""
    h, w = depth_mm.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth_mm[::step, ::step].astype(np.float64)
    keep = z > 0
    if mask is not None:
        keep &= np.asarray(mask)[::step, ::step] > 0
    z, u, v = z[keep], u[keep], v[keep]
    return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]


def table_z(pts: np.ndarray, area) -> Optional[float]:
    """베이스 좌표 점에서 작업 구역 안의 가장 넓은 수평면 높이 (4mm 칸의 최빈값 근처 중앙값). 점이 적으면 None."""
    x0, y0, x1, y1 = area
    z = pts[(pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1), 2]
    if z.size < 500:
        return None
    k, n = np.unique(np.floor(z / 4.0), return_counts=True)
    c = k[np.argmax(n)] * 4.0 + 2.0
    return float(np.median(z[np.abs(z - c) <= 6.0]))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 저장과 불러오기
@dataclass
class Capture:
    path: Path
    color: np.ndarray            # (H, W, 3) BGR uint8
    depth_raw: np.ndarray        # (H, W) uint16, 원본 단위
    meta: dict

    @property
    def K(self) -> np.ndarray:
        return np.asarray(self.meta["camera"]["K"], float)

    @property
    def depth_mm(self) -> np.ndarray:
        return self.depth_raw.astype(np.float32) * (float(self.meta["camera"]["depth_scale_m"]) * 1000.0)

    def frames(self) -> np.ndarray:
        with np.load(self.path / "frames.npz") as z:
            return z["depth"]

    def T_base_cam(self) -> Optional[np.ndarray]:
        """베이스 → 컬러 카메라 4x4 (mm). 플랜지 자세나 hand-eye가 없으면 None."""
        pose, he = self.meta.get("pose") or {}, self.meta.get("hand_eye") or {}
        if not pose.get("flange_posx") or he.get("T") is None:
            return None
        return pose_to_T(pose["flange_posx"]) @ np.asarray(he["T"], float)

    def points(self, mask=None, step: int = 1, frame: str = "camera") -> np.ndarray:
        p = deproject(self.depth_mm, self.K, mask, step)
        if frame == "camera":
            return p
        if frame != "base":
            raise ValueError("frame은 camera 또는 base")
        T = self.T_base_cam()
        if T is None:
            raise ValueError(f"{self.path}: 플랜지 자세나 hand-eye가 없어 베이스 좌표를 만들 수 없음")
        return p @ T[:3, :3].T + T[:3, 3]


def save_capture(out: Path, color: np.ndarray, frames: np.ndarray, camera: dict, meta: dict) -> Path:
    """한 장면을 저장한다. 이미 있는 폴더에는 쓰지 않는다. meta.json을 마지막에 써서 중간에 끊긴 폴더를 구분한다."""
    out = Path(out)
    frames = np.asarray(frames)
    if frames.ndim == 2:
        frames = frames[None]
    if frames.dtype != np.uint16:
        raise ValueError("깊이 프레임은 원본 uint16으로 저장한다")
    if color.dtype != np.uint8 or color.ndim != 3 or color.shape[:2] != frames.shape[1:]:
        raise ValueError(f"컬러 {color.shape}와 깊이 {frames.shape[1:]}의 크기가 다르다 (정렬된 깊이여야 함)")
    K = np.asarray(camera["K"], float)
    if K.shape != (3, 3) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K는 3x3, 초점거리 양수")
    scale = float(camera["depth_scale_m"])
    if not 0 < scale < 0.1:
        raise ValueError(f"depth_scale_m가 이상함: {scale}")
    out.mkdir(parents=True, exist_ok=False)
    depth = median_depth(frames)
    cv2.imwrite(str(out / "color.png"), color)
    cv2.imwrite(str(out / "depth.png"), depth)
    np.savez_compressed(out / "frames.npz", depth=frames)
    cv2.imwrite(str(out / "depth_view.jpg"), depth_view(depth.astype(np.float32) * scale * 1000.0))
    h, w = depth.shape
    full = {
        "format": FORMAT,
        **meta,
        "camera": {**camera, "K": K.tolist(), "width": w, "height": h},
        "quality": {"frames": int(frames.shape[0]), "valid_depth": round(valid_ratio(depth), 4)},
    }
    (out / "meta.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_capture(path: Path) -> Capture:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: 모르는 형식 {meta.get('format')}")
    color = cv2.imread(str(path / "color.png"), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(path / "depth.png"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or depth.dtype != np.uint16:
        raise ValueError(f"{path}: color.png 또는 16bit depth.png를 읽을 수 없음")
    return Capture(path, color, depth, meta)


def iter_captures(root: Path, session: Optional[str] = None, scene: Optional[str] = None):
    """저장된 장면을 세션/장면/번호 순서로."""
    root = Path(root)
    sessions = [root / session] if session else sorted(p for p in root.iterdir() if p.is_dir())
    for s in sessions:
        scenes = [s / scene] if scene else sorted(p for p in s.iterdir() if p.is_dir()) if s.is_dir() else []
        for sc in scenes:
            for d in shot_dirs(root, s.name, sc.name):
                yield load_capture(d)
