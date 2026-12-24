"""카메라 → 로봇 좌표 캘리브레이션 (eye-to-hand, 점 대응 + Kabsch).

절차 (tools/calibrate.py)
 1) 테이블에 ArUco 마커 6~8개를 흩어 놓는다 (높이·위치가 고르게).
 2) 마커마다 카메라로 중심 3D 좌표를 frames_per_point 프레임 재서 중앙값을 쓴다.
 3) 작업자가 직접교시로 포인터 끝을 마커 중심에 대고 Enter → 로봇 TCP 좌표를 기록한다.
 4) rigid_transform으로 4x4 변환을 구하고 점별 오차를 본다: 평균 ≤ pass_mm 통과, ≤ warn_mm 경고, 그 위 실패.
 5) --verify: 마커를 다시 찾아 그 위 verify_height_mm로 천천히 가서 눈으로 확인한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..config import workspace_box
from ..geom import in_box, zyz_to_R
from ..perception import apply_T, calib_errors, median_depth, rigid_transform
from .io import yes


# ───────── 마커 관측 ─────────
class RealMarkerSource:
    """RealSense + ArUco: 한 프레임에서 보이는 마커들의 카메라 좌표(mm)."""

    def __init__(self, cfg: dict):
        import cv2
        from ..perception import RealSenseCamera
        self.cv2 = cv2
        self.cam = RealSenseCamera(cfg)
        d = getattr(cv2.aruco, cfg["perception"]["aruco_dict"])
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(d), cv2.aruco.DetectorParameters())
        self.r = cfg["camera"]["depth_median_radius_px"]

    def observe(self) -> dict:
        color, depth = self.cam.read()
        corners, ids, _ = self.det.detectMarkers(color)
        out = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten(), strict=True):
                u, v = c[0].mean(0)
                z = median_depth(depth, u, v, self.r)
                if z > 0:
                    out[int(i)] = self.cam.deproject(u, v, z)
        return out


class SyntheticMarkerSource:
    """--dry-run·테스트용: 알려진 참 변환으로 마커를 '보는' 가짜 카메라 (노이즈·가끔 놓침 포함)."""

    def __init__(self, T_cam_to_base: np.ndarray, markers_base: dict, noise_mm: float = 0.7,
                 drop_ratio: float = 0.1, seed: int = 0):
        self.T = np.asarray(T_cam_to_base, float)
        self.Tinv = np.linalg.inv(self.T)
        self.markers = {k: np.asarray(v, float) for k, v in markers_base.items()}
        self.noise, self.drop = noise_mm, drop_ratio
        self.rng = np.random.default_rng(seed)

    def observe(self) -> dict:
        out = {}
        for k, p in self.markers.items():
            if self.rng.random() < self.drop:
                continue
            out[k] = apply_T(self.Tinv, p) + self.rng.normal(0, self.noise, 3)
        return out


def default_synthetic(cfg: dict, seed: int = 0) -> SyntheticMarkerSource:
    """테이블 위 1m 높이에서 내려다보는 카메라 + 작업 공간에 흩어진 마커 8개."""
    a = np.deg2rad(5.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R = Rz @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])          # 아래를 보는 카메라
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [450, 0, 1000]
    pts = [[250, -300, 0], [450, -300, 20], [650, -300, 0], [250, 0, 40], [650, 0, 10],
           [250, 300, 0], [450, 300, 30], [650, 300, 0]]
    ids = cfg["calibration"]["marker_ids"]
    return SyntheticMarkerSource(T, {ids[i]: pts[i] for i in range(min(len(ids), len(pts)))}, seed=seed)


def measure_marker(source, marker_id: int, frames: int, min_ratio: float) -> Optional[np.ndarray]:
    """여러 프레임의 중앙값. 보인 비율이 min_ratio 미만이면 None."""
    seen = [obs[marker_id] for obs in (source.observe() for _ in range(frames)) if marker_id in obs]
    if len(seen) < max(1, int(np.ceil(frames * min_ratio))):
        return None
    return np.median(np.asarray(seen), axis=0)


# ───────── 계산·판정 ─────────
@dataclass
class CalibSession:
    cfg: dict
    points: list = field(default_factory=list)     # [(marker_id, cam_xyz, base_xyz)]

    def add(self, mid: int, cam, base) -> None:
        self.points = [p for p in self.points if p[0] != mid] + [(mid, np.asarray(cam, float), np.asarray(base, float))]

    def compute(self) -> dict:
        n_min = self.cfg["calibration"]["min_points"]
        if len(self.points) < n_min:
            raise ValueError(f"점이 {len(self.points)}개뿐입니다. {n_min}개 이상 필요합니다")
        cam = np.array([p[1] for p in self.points])
        base = np.array([p[2] for p in self.points])
        spread = np.ptp(base[:, :2], axis=0)
        T = rigid_transform(cam, base)
        errs = calib_errors(T, cam, base)
        mean = float(errs.mean())
        c = self.cfg["calibration"]
        verdict = "통과" if mean <= c["pass_mm"] else ("경고" if mean <= c["warn_mm"] else "실패")
        worst = int(np.argmax(errs))
        return {"T": T, "errors": {self.points[i][0]: round(float(e), 2) for i, e in enumerate(errs)},
                "mean_mm": round(mean, 2), "max_mm": round(float(errs.max()), 2), "verdict": verdict,
                "worst_marker": self.points[worst][0], "spread_mm": spread.round(0).tolist()}


def pointer_to_base(cfg: dict, tcp_xyz, tcp_abc) -> np.ndarray:
    """로봇 TCP → 포인터 끝. 툴 좌표계의 오프셋을 현재 자세(ZYZ)로 돌려서 더한다 (손목이 돌아가 있어도 맞음)."""
    off = np.asarray(cfg["calibration"]["pointer_offset_mm"], float)
    return np.asarray(tcp_xyz, float) + zyz_to_R(tcp_abc) @ off


def run_calibration(cfg: dict, robot, source, io, out_path: str,
                    teach: Optional[Callable[[int], None]] = None) -> dict:
    """대화형 캘리브레이션. teach(marker_id)는 dry-run에서 로봇을 마커로 옮기는 대역 (실제는 사람이 직접교시)."""
    c = cfg["calibration"]
    ses = CalibSession(cfg)
    io.say(f"마커 {len(c['marker_ids'])}개 중 {c['min_points']}개 이상을 잽니다. 마커는 테이블 전체에 고르게 두세요.")
    io.ask("1단계: 로봇 팔을 카메라 시야 밖으로 치운 뒤 Enter (팔이 마커를 가리지 않게)")
    measured = {}
    for mid in c["marker_ids"]:                       # 먼저 전부 잰다 — 짚는 동안 팔이 다른 마커를 가리지 않게
        cam = measure_marker(source, mid, c["frames_per_point"], c["min_seen_ratio"])
        if cam is None:
            io.say(f"  마커 {mid}: 카메라에 안 보임 → 건너뜀")
            continue
        measured[mid] = cam
        io.say(f"  마커 {mid}: 카메라 좌표 {np.round(cam, 1).tolist()}")
    io.say("2단계: 포인터로 마커를 하나씩 짚습니다.")
    for mid, cam in measured.items():
        if teach:
            teach(mid)
        ans = io.ask(f"  포인터 끝을 마커 {mid} 중심에 대고 Enter (s: 건너뛰기, q: 그만 재기)")
        if ans.lower() == "q":
            break
        if ans.lower() == "s":
            continue
        base = pointer_to_base(cfg, robot.current_xyz(), robot.current_abc())
        ses.add(mid, cam, base)
        io.say(f"    로봇 좌표 {np.round(base, 1).tolist()} 기록 ({len(ses.points)}점)")
    try:
        res = ses.compute()
    except ValueError as e:
        io.say(f"캘리브레이션 실패: {e}")
        return {"ok": False, "verdict": "실패", "reason": str(e)}
    for mid, err in res["errors"].items():
        io.say(f"  마커 {mid}: 오차 {err:.2f}mm")
    io.say(f"평균 {res['mean_mm']}mm, 최대 {res['max_mm']}mm (마커 {res['worst_marker']}) → {res['verdict']}")
    if min(res["spread_mm"]) < 200:
        io.say(f"  ⚠ 마커가 한쪽에 몰려 있어요 (퍼짐 {res['spread_mm']}mm). 작업 공간 전체에 고르게 두면 정확해집니다")
    if res["verdict"] == "실패":
        io.say(f"  마커 {res['worst_marker']}를 다시 재거나, 깊이가 흔들리는 마커(반사·가장자리)를 바꾸세요. 저장하지 않습니다.")
        return {"ok": False, **res}
    np.save(out_path, res["T"])
    io.say(f"저장: {out_path}")
    return {"ok": True, **res}


def verify(cfg: dict, robot, source, T: np.ndarray, io) -> dict:
    """마커를 다시 찾아 그 위로 천천히 가서 사람이 눈으로 확인 (y/n)."""
    c = cfg["calibration"]
    abc = cfg["robot"]["tool_down_abc"]
    results = {}
    for mid in c["marker_ids"]:
        cam = measure_marker(source, mid, c["frames_per_point"], c["min_seen_ratio"])
        if cam is None:
            continue
        base = apply_T(T, cam)
        above = base + np.array([0, 0, c["verify_height_mm"]])
        ws = workspace_box(cfg)
        if (not in_box(above, ws) or above[2] < cfg["safety"]["min_z"]
                or any(in_box(above, b) for b in cfg["safety"]["forbidden_boxes"])):
            io.say(f"  마커 {mid}: 계산된 위치 {np.round(above).tolist()}가 작업 공간 밖·금지 구역 → 움직이지 않음 "
                   "(변환이 크게 틀렸을 수 있어요)")
            results[mid] = False
            continue
        if not yes(io.ask(f"  마커 {mid} 위 {c['verify_height_mm']}mm로 이동할까요? (y/n)")):
            continue
        robot.movel(above, abc, c["verify_vel"], cfg["robot"]["acc_default"])
        results[mid] = yes(io.ask(f"  포인터가 마커 {mid} 바로 위인가요? (y/n)"))
    ok = bool(results) and all(results.values())
    io.say("확인 " + ("통과 ✅" if ok else "실패 ❌ — 다시 캘리브레이션하세요"))
    return {"ok": ok, "markers": results}
