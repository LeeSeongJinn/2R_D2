"""녹화 폴더 점검: 학습에 쓸 수 있는 것 고르기. 이 스크립트는 로봇을 움직이지 않는다.

녹화 프로그램이 새 구조로 옮겨질 때까지 같은 검사가 이전 녹화 코드에도 있다. 기준을 바꾸면 두 곳을 같이 바꾼다.
"""
import json
from pathlib import Path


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
