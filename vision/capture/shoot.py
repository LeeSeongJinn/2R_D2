"""한 장면 찍기: 프레임 모으기 → 정지 확인 → 저장. 로봇을 움직이지 않는다.
source는 read()·camera(), pose는 read()만 있으면 된다 (단위 테스트는 가짜를 넣는다)."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from vision.dataset.scene_io import file_sha256, next_shot_dir, pose_moved, save_capture, valid_ratio, median_depth


class ShotError(RuntimeError):
    pass


def hand_eye(path: Optional[Path]) -> Optional[dict]:
    """팀 보정 파일을 읽어 내용과 해시를 같이 남긴다 (파일이 나중에 바뀌어도 이 장면은 재현된다)."""
    if path is None or not Path(path).is_file():
        return None
    T = np.load(path)
    if T.shape != (4, 4):
        raise ShotError(f"hand-eye가 4x4가 아님: {path} {T.shape}")
    return {"file": str(path), "sha256": file_sha256(path), "T": T.tolist(), "frame": "flange->color_camera, mm"}


def take_shot(source, cap: dict, spec: dict, root: Path, session: str, *, pose=None, manual_posx=None,
              he: Optional[dict] = None, note: str = "", clock=time.time) -> tuple:
    """(저장 폴더, 경고 목록). 찍는 동안 플랜지가 움직였으면 저장하지 않고 ShotError."""
    warnings = []
    p0 = pose.read() if pose is not None else None
    if hasattr(source, "burst"):
        shots = source.burst(int(cap["discard"]), int(cap["frames"]))
    else:
        for _ in range(int(cap["discard"])):
            source.read()
        shots = [source.read() for _ in range(int(cap["frames"]))]
    p1 = pose.read() if pose is not None else None
    if p0 is not None:
        mm, deg = pose_moved(p0["flange_posx"], p1["flange_posx"])
        if mm > float(cap["still_mm"]) or deg > float(cap["still_deg"]):
            raise ShotError(f"찍는 동안 로봇이 움직였음 ({mm:.2f}mm, {deg:.2f}도). 저장 안 함")
    shapes = {s[1].shape for s in shots} | {s[0].shape[:2] for s in shots}
    if len(shapes) != 1:
        raise ShotError(f"프레임 크기가 섞였음: {shapes}")
    frames = np.stack([s[1] for s in shots]).astype(np.uint16, copy=False)
    vr = valid_ratio(median_depth(frames))
    if vr < float(cap["min_valid_depth"]):
        warnings.append(f"유효 깊이 {vr:.0%} < 기준 {float(cap['min_valid_depth']):.0%} (반사, 너무 가까움, 렌즈 확인)")
    if he is None:
        warnings.append("hand-eye 없음: 카메라 좌표만 쓸 수 있음")
    if p1 is None and manual_posx is None:
        warnings.append("로봇 자세 없음: 베이스 좌표를 만들 수 없음")

    if p1 is not None:
        pose_meta = {"source": "dsr", **p1, "moved_mm": round(mm, 3), "moved_deg": round(deg, 3)}
    elif manual_posx is not None:
        pose_meta = {"flange_posx": list(manual_posx), "tcp_posx": None, "source": "manual", "unit": "mm, deg (ZYZ)"}
    else:
        pose_meta = None
    out = next_shot_dir(root, session, spec["id"])
    meta = {
        "session": session,
        "scene": spec["id"],
        "shot": out.name,
        "desc": spec.get("desc", ""),
        "taken_at": datetime.fromtimestamp(clock()).isoformat(timespec="seconds"),
        "objects": [{**o, **cap["objects"][o["name"]], "position_note": None} for o in spec["objects"]],
        "note": note,
        "pose": pose_meta,
        "hand_eye": he,
        "warnings": warnings,
    }
    color = shots[-1][0]
    return save_capture(out, color, frames, source.camera(), meta), warnings
