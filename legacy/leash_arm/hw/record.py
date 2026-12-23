"""VLA 학습용 녹화: 잡기 한 번 = 폴더 하나. 로봇을 움직이지 않고, 움직이는 동안의 값을 받아 적기만 한다.

data/vla/<시각>/frames/000000.jpg …   손목 카메라 컬러
               /frames.jsonl          {"t", "i"}                      그림 번호와 시각
               /states.jsonl          {"t", "tcp"[6], "joint"[6]|null, "force"[6], "grip_cmd",
                                       "joint_torque"[6]|null, "ext_torque"[6]|null}  관절 토크와 외력 토크 (Nm). 15:56 이전 녹화에는 없음
               /events.jsonl          {"t", "name", ...}              그리퍼 여닫기와 폭
               /meta.json             말, 물체, 결과, 개수
시각은 모두 같은 단조 시계(초). 행동(action)은 저장하지 않는다: 학습 형식으로 바꿀 때 다음 순간의 tcp와의 차이로 만든다.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional


def _dump(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class Recorder:
    def __init__(self, root, read: Callable[[], tuple], fps: float, clock: Callable[[], float] = time.monotonic):
        self.root, self.read, self.dt, self.clock = Path(root), read, 1.0 / fps, clock
        self.dir: Optional[Path] = None                    # 녹화 중인 폴더
        self.last: Optional[Path] = None                   # 마지막으로 끝난 폴더
        self.grip = "open"

    def begin(self, **meta) -> None:
        d = self.root / time.strftime("%Y%m%d_%H%M%S")
        while d.exists():
            d = d.with_name(d.name + "_")
        (d / "frames").mkdir(parents=True)
        self.dir, self.meta = d, {"started": time.strftime("%F %T"), **meta}
        self.frames, self.states, self.events, self.error = [], [], [], None
        self.grip = "open"
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._grab, daemon=True)
        self._th.start()

    def _grab(self) -> None:
        import cv2
        nxt = self.clock()
        try:
            while not self._stop.is_set():
                color = self.read()[0]
                t = self.clock()
                if t < nxt:
                    continue
                nxt = max(nxt + self.dt, t - self.dt)
                i = len(self.frames)
                if not cv2.imwrite(str(self.dir / "frames" / f"{i:06d}.jpg"), color):
                    raise OSError("그림을 저장하지 못했습니다")
                self.frames.append({"t": round(t, 4), "i": i})
        except Exception as e:                             # 녹화가 실패해도 로봇 동작은 건드리지 않는다
            self.error = f"{type(e).__name__}: {e}"

    def state(self, robot, force) -> None:
        if self.dir is None:
            return
        try:
            dr = getattr(robot, "dr", None)
            tq = {k: [round(float(v), 3) for v in f()] for k, f in (
                ("joint_torque", getattr(dr, "get_joint_torque", None)), ("ext_torque", getattr(dr, "get_external_torque", None))) if f}
            if dr is not None:
                tcp, joint = [float(v) for v in dr.get_current_posx()[0]], [float(v) for v in dr.get_current_posj()]
            else:
                tcp, joint = [*map(float, robot.current_xyz()), *robot.current_abc()], None
        except (TypeError, ValueError, IndexError) as e:   # 값을 한 번 못 읽은 것
            self.error = self.error or f"상태 읽기 실패: {e}"
            return
        self.states.append({"t": round(self.clock(), 4), "tcp": [round(v, 3) for v in tcp],
                            "joint": joint and [round(v, 3) for v in joint],
                            "force": [round(float(v), 3) for v in force], "grip_cmd": self.grip, **tq})

    def event(self, name: str, **kw) -> None:
        if self.dir is not None:
            self.events.append({"t": round(self.clock(), 4), "name": name, **kw})

    def end(self, result: str) -> None:
        if self.dir is None:
            return
        self._stop.set()
        self._th.join(5.0)
        d, self.dir = self.dir, None
        if self._th.is_alive():
            self.error = self.error or "카메라가 멈추지 않습니다"
        _dump(d / "frames.jsonl", self.frames)
        _dump(d / "states.jsonl", self.states)
        _dump(d / "events.jsonl", self.events)
        self.meta.update(result=result, labeled_by="auto", frames=len(self.frames), states=len(self.states), error=self.error)
        self._save(d)
        self.last = d

    def _save(self, d: Path) -> None:
        (d / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")

    def mark(self, result: str) -> bool:
        """사람이 마지막 녹화의 결과를 바로잡는다."""
        if self.last is None or self.dir is not None:
            return False
        self.meta.update(result=result, labeled_by="human")
        self._save(self.last)
        return True


def check_episode(d, max_gap_s: float = 0.4) -> list:
    """녹화 하나의 문제 목록 (비었으면 학습에 쓸 수 있음)."""
    d = Path(d)
    if not (d / "meta.json").exists():
        return ["중간에 끊긴 녹화"]
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    fr, st, ev = ([json.loads(x) for x in (d / n).read_text(encoding="utf-8").splitlines()]
                  for n in ("frames.jsonl", "states.jsonl", "events.jsonl"))
    bad = [f"녹화 오류: {m['error']}"] if m.get("error") else []
    if len(fr) < 20 or len(st) < 20:
        return bad + [f"너무 짧음 (그림 {len(fr)}, 상태 {len(st)})"]
    if len(list((d / "frames").glob("*.jpg"))) != len(fr):
        bad.append("그림 파일 수가 기록과 다름")
    gap = max(b["t"] - a["t"] for a, b in zip(fr, fr[1:]))
    if gap > max_gap_s:
        bad.append(f"영상이 {gap:.1f}초 끊김")
    if fr[0]["t"] - st[0]["t"] > max_gap_s or st[-1]["t"] - fr[-1]["t"] > max_gap_s:
        bad.append("영상과 상태의 시간이 겹치지 않음")
    if not any(e["name"] == "close_done" for e in ev):
        bad.append("그리퍼를 닫은 기록이 없음")
    return bad
