"""VLA 학습용 녹화: 잡기 한 번 = 폴더 하나. 로봇을 움직이지 않고, 움직이는 동안의 값을 받아 적기만 한다.

data/vla/<시각>/synced.jsonl          ★ 학습에 쓰는 파일. 그림 한 장 = 한 줄, 그 그림이 찍힌 순간의 로봇 값
                                      {"i", "t", "joint"[6]도, "tcp"[6], "force"[6], "joint_torque"[6], "ext_torque"[6], "grip_cmd", "width"}
               /frames/000000.jpg …   손목 카메라 컬러
               /depth/000000.png …    같은 순간의 깊이 (16비트, 1 = 1mm, 0 = 못 잼, 컬러에 맞춰 정렬)
               /frames.jsonl          {"t", "i"}                      그림 번호와 찍힌 시각
               /states.jsonl          {"t", "joint"}                  관절 원본 100Hz
               /forces.jsonl          {"t", "force", "joint_torque", "ext_torque"}   힘과 토크 원본 약 30Hz
               /events.jsonl          {"t", "name", ...}              그리퍼 여닫기와 폭
               /meta.json             말, 물체, 결과와 판정 근거, 카메라 K, 개수
시각은 모두 같은 단조 시계(초). 행동(action)은 저장하지 않는다: 학습 형식으로 바꿀 때 다음 줄과의 차이로 만든다.
2026-12-23 18시 이전 녹화는 synced.jsonl과 깊이가 없고 로봇 값이 비는 곳이 있다 (그림의 약 23%) → 학습에서 뺀다.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional


def _dump(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sync_rows(frames: list, joints: list, forces: list, events: list, fk: Optional[Callable] = None,
              joint_gap_s: float = 0.05, force_gap_s: float = 0.15) -> list:
    """그림마다 찍힌 순간의 로봇 값. 가까운 값이 없으면 지어내지 않고 None으로 둔다."""
    import numpy as np

    from .stream import at
    jt, jv = np.array([r[0] for r in joints]), np.array([r[1] for r in joints])
    ft = np.array([r[0] for r in forces])
    fv = {k: np.array([r[1][k] for r in forces]) for k in ("force", "joint_torque", "ext_torque")}
    wt, wv = [], []                                        # 폭: 명령을 보내기 전까지는 그대로, 그 뒤는 잰 값 사이
    for e in events:
        if "width" in e:
            wt.append(e["t"])
            wv.append(e["width"])
        elif wv:
            wt.append(e["t"])
            wv.append(wv[-1])
    out = []
    for f in frames:
        t, q = f["t"], at(f["t"], jt, jv, joint_gap_s)
        cmd = [e["name"] for e in events if e["name"] in ("open", "close") and e["t"] <= t]
        row = {"i": f["i"], "t": t, "joint": None if q is None else [round(float(v), 4) for v in q],
               "tcp": None if q is None or fk is None else [round(float(v), 3) for v in fk([float(v) for v in q])]}
        for k, v in fv.items():
            x = at(t, ft, v, force_gap_s)
            row[k] = None if x is None else [round(float(n), 3) for n in x]
        row.update(grip_cmd=cmd[-1] if cmd else "open", width=round(float(np.interp(t, wt, wv)), 1) if wt else None)
        out.append(row)
    return out


class Recorder:
    def __init__(self, root, read: Callable[[], tuple], fps: float, clock: Callable[[], float] = time.monotonic,
                 stream=None, fk: Optional[Callable] = None, info: Optional[dict] = None):
        """read(): (컬러, 깊이mm 또는 None[, 찍힌 시각]). stream: RobotStream, fk: 관절 → TCP, info: meta에 같이 적을 것."""
        self.stream, self.fk, self.info = stream, fk, info or {}
        self.root, self.read, self.dt, self.clock = Path(root), read, 1.0 / fps, clock
        self.dir: Optional[Path] = None                    # 녹화 중인 폴더
        self.last: Optional[Path] = None                   # 마지막으로 끝난 폴더
        self.grip = "open"

    def begin(self, **meta) -> None:
        d = self.root / time.strftime("%Y%m%d_%H%M%S")
        while d.exists():
            d = d.with_name(d.name + "_")
        (d / "frames").mkdir(parents=True)
        self.dir, self.meta = d, {"started": time.strftime("%F %T"), **self.info, **meta}
        self.n_depth, self.t0 = 0, self.clock()
        self.frames, self.states, self.events, self.error = [], [], [], None
        self.grip = "open"
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._grab, daemon=True)
        self._th.start()

    def _grab(self) -> None:
        import cv2
        import numpy as np
        nxt = self.clock()
        try:
            while not self._stop.is_set():
                color, depth, *stamp = self.read()
                t = stamp[0] if stamp else self.clock()
                if t < nxt - 0.01:                         # 카메라 한 칸(33ms)보다 작은 흔들림으로 건너뛰지 않게
                    continue
                nxt = max(nxt + self.dt, t - self.dt)
                i = len(self.frames)
                if not cv2.imwrite(str(self.dir / "frames" / f"{i:06d}.jpg"), color):
                    raise OSError("그림을 저장하지 못했습니다")
                if depth is not None:
                    (self.dir / "depth").mkdir(exist_ok=True)
                    mm = np.clip(np.rint(depth), 0, 65535).astype(np.uint16)
                    if not cv2.imwrite(str(self.dir / "depth" / f"{i:06d}.png"), mm, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError("깊이를 저장하지 못했습니다")
                    self.n_depth += 1
                self.frames.append({"t": round(t, 4), "i": i})
        except Exception as e:                             # 녹화가 실패해도 로봇 동작은 건드리지 않는다
            self.error = f"{type(e).__name__}: {e}"

    def width(self, mm: float) -> None:
        """그리퍼가 움직이는 동안 잰 폭."""
        self.event("width", width=round(float(mm), 1))

    def state(self, robot, force) -> None:
        """stream이 없을 때만 쓰는 기록 (이동 감시 루프가 부른다)."""
        if self.dir is None or self.stream is not None:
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
        if self.stream is not None:
            self._sync(d)
        _dump(d / "frames.jsonl", self.frames)
        _dump(d / "states.jsonl", self.states)
        _dump(d / "events.jsonl", self.events)
        self.meta.update(result=result, labeled_by="auto", frames=len(self.frames), depth=self.n_depth,
                         states=len(self.states), error=self.error)
        self._save(d)
        self.last = d

    def _sync(self, d: Path) -> None:
        """그림마다 찍힌 순간의 로봇 값을 붙인다. 실패해도 원본은 남고, 로봇 동작은 건드리지 않는다."""
        try:
            joints, forces = self.stream.between(self.t0, self.frames[-1]["t"] if self.frames else self.clock())
            self.states = [{"t": round(t, 4), "joint": [round(v, 4) for v in q]} for t, q in joints]
            _dump(d / "forces.jsonl", [{"t": round(t, 4), **{k: [round(x, 3) for x in v] for k, v in f.items()}} for t, f in forces])
            if joints and forces:
                _dump(d / "synced.jsonl", sync_rows(self.frames, joints, forces, self.events, self.fk))
            else:
                self.error = self.error or "로봇 값이 오지 않았습니다"
        except Exception as e:
            self.error = self.error or f"시간 맞추기 실패: {type(e).__name__}: {e}"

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
    if not (d / "synced.jsonl").exists():
        return bad + ["시간 맞춘 기록이 없음 (18시 이전 옛 녹화)"]
    sy = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["i"] for r in sy] != [f["i"] for f in fr]:
        bad.append("그림과 로봇 값의 수가 다름")
    empty = sum(any(r[k] is None for k in ("joint", "tcp", "force", "joint_torque", "ext_torque", "width")) for r in sy)
    if empty:
        bad.append(f"로봇 값이 빈 그림 {empty}장")
    if m.get("camera_clock") != "capture":
        bad.append("그림에 찍힌 시각이 없음 (받은 시각만 있음)")
    if len(list((d / "depth").glob("*.png"))) != len(fr):
        bad.append("깊이 수가 그림 수와 다름")
    gap = max(b["t"] - a["t"] for a, b in zip(fr, fr[1:]))
    if gap > max_gap_s:
        bad.append(f"영상이 {gap:.1f}초 끊김")
    if st[-1]["t"] - fr[-1]["t"] > max_gap_s:
        bad.append("영상과 상태의 시간이 겹치지 않음")
    if not any(e["name"] == "close_done" for e in ev):
        bad.append("그리퍼를 닫은 기록이 없음")
    return bad


def usable(root) -> list:
    """학습에 쓸 수 있는 녹화 폴더: 성공이고 문제가 없는 것."""
    out = []
    for d in sorted(p for p in Path(root).glob("*") if (p / "meta.json").exists()):
        if json.loads((d / "meta.json").read_text(encoding="utf-8")).get("result") == "success" and not check_episode(d):
            out.append(d)
    return out
