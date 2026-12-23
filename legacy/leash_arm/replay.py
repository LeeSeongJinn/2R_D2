"""로그 재생 — 지난 실행 기록(episodes.jsonl)을 대시보드에 다시 보여 준다 (로봇이 고장 났을 때 백업 영상과 함께).

  python -m leash_arm.replay logs/episodes.jsonl                   # → logs_replay/ 에 재생
  LEASH_LOG_DIR=logs_replay streamlit run dashboard/app.py          # 대시보드는 재생 폴더를 본다
  python -m leash_arm.replay backup/episodes.jsonl --speed 2 --loop  # 2배속, 반복

- 원본 로그는 읽기만 한다. 출력 폴더가 원본 폴더나 실제 로그 폴더(config.logging.dir)면 거부한다.
- 화면에 '녹화 재생'이라고 항상 표시한다 (실시간인 척하지 않는다).
- 로봇·카메라에 접근하지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from .config import load_config, resolve
from .types import Keypose, Scene, SceneObject

BANNER = "▶ 녹화 재생"
MAP_LIVE = {"실행": "EXECUTE", "바꿔 실행": "MODIFY", "거부": "REFUSE", "되묻기": "ASK"}
MAP_DECISION = {"실행": "DONE", "바꿔 실행": "DONE (modified)", "되묻기": "ASK", "거부": "REFUSE",
                "정지": "HALT", "취소": "CANCEL"}


# ───────── 읽기 ─────────
def load_episodes(path) -> tuple[list, int]:
    """(에피소드 목록, 건너뛴 깨진 줄 수)."""
    eps, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(e, dict) and e.get("command") is not None and e.get("decision"):
                eps.append(e)
            else:
                bad += 1
    return eps, bad


def scene_from_graph(cfg: dict, g: dict | None) -> Scene:
    objs = []
    for o in (g or {}).get("objects", []):
        spec = cfg["objects"].get(o.get("type"), {})
        objs.append(SceneObject(id=o["id"], label=o.get("type", "?"), pos=list(o.get("pos_mm", [0, 0, 0])),
                                attrs=list(o.get("attrs", [])), height=float(spec.get("height", 0.0)),
                                footprint_r=float(spec.get("footprint_r", 30.0))))
    return Scene(objects=objs, hands=[list(h) for h in (g or {}).get("hands_mm", [])])


def keyposes(plan: dict | None) -> list | None:
    if not plan or not plan.get("keyposes"):
        return None
    return [Keypose(xyz=list(k["xyz"]), abc=list(k.get("abc", [0, 180, 0])), grip=k.get("grip"), vel=k.get("vel"),
                    tag=k.get("tag", ""), holding=k.get("holding")) for k in plan["keyposes"]]


# ───────── 한 에피소드를 화면 단계로 ─────────
def frames(ep: dict, speed: float = 1.0, gap_s: float = 1.5) -> list:
    """[(기다릴 초, state 갱신, 지도 인자)] — 순수 함수 (시험하기 쉽게).
    순서: 명령 → 게이트 하나씩 → 판정 → 실행 사건(기록된 시각대로) → 끝."""
    if speed <= 0:
        raise ValueError("speed는 0보다 커야 합니다")
    before, after = keyposes(ep.get("plan")), keyposes(ep.get("plan_final"))
    dec = ep.get("decision")
    out = [(0.0, {"stage": f"{BANNER} — 명령", "command": ep.get("command"), "decision": None, "message": None,
                  "gates": [], "events": []}, {"before": before, "after": None, "label": ""})]
    shown = []
    for g in ep.get("gates") or []:
        shown = [*shown, g]
        out.append((gap_s * 0.4 / speed, {"stage": f"{BANNER} — 검문", "gates": list(shown)},
                    {"before": before, "after": None, "label": ""}))
    out.append((gap_s * 0.4 / speed, {"stage": f"{BANNER} — 판정", "decision": dec, "message": ep.get("message"),
                                      "latency": ep.get("latency", {})},
                {"before": before, "after": after, "label": MAP_LIVE.get(dec, dec)}))
    evs, last_t = [], 0.0
    tags = {k.tag: k.holding for k in (after or before or [])}
    for e in ep.get("events") or []:
        t = float(e.get("t", last_t) or 0.0)
        wait = max(0.0, t - last_t) / speed
        last_t = max(last_t, t)
        evs = [*evs, {"t": round(t, 2), "kind": e.get("kind"), "msg": e.get("msg", "")}]
        held = tags.get((e.get("data") or {}).get("tag"))
        out.append((wait, {"stage": f"{BANNER} — 실행", "events": list(evs)},
                    {"before": before, "after": after, "label": MAP_LIVE.get(dec, dec), "tcp": e.get("xyz"), "held": held}))
    out.append((gap_s / speed, {"stage": f"{BANNER} — 대기"}, {"before": before, "after": after,
                                                             "label": MAP_DECISION.get(dec, dec)}))
    return out


# ───────── 쓰기 ─────────
def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".replay")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _ascii(s: str) -> str:
    return "".join(ch if ord(ch) < 128 else "" for ch in s).strip()


class ReplayWriter:
    def __init__(self, cfg: dict, out_dir: Path, draw_map: bool = True):
        self.cfg, self.dir = cfg, Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = {"stage": f"{BANNER} — 대기", "command": None, "decision": None, "message": None,
                            "gates": [], "events": [], "counts": {}, "replay": True}
        self.view = None
        if draw_map:
            try:
                from .dash import load_dash_config
                from .topdown import MapView
                self.view = MapView(cfg, load_dash_config())
            except Exception as e:  # noqa: BLE001 — 지도 없이도 재생은 된다
                print(f"  (지도 그림 없이 재생: {type(e).__name__})")
        self.map_errors = 0

    def update(self, **kw) -> None:
        self.state.update(kw)
        self.state["updated"] = time.time()
        _atomic_write(self.dir / "state.json", json.dumps(self.state, ensure_ascii=False, default=str).encode())

    def draw(self, scene: Scene, n: int, before=None, after=None, label="", tcp=None, held=None) -> None:
        if self.view is None:
            return
        try:
            import cv2
            title = f"REPLAY #{n}  {_ascii(label or '')}".strip()
            img = self.view.render(scene, tcp=tcp, before=before, after=after, title=title, held=held)
            ok, buf = cv2.imencode(".png", img)
            if ok:
                _atomic_write(self.dir / "topdown.png", buf.tobytes())
        except Exception:  # noqa: BLE001
            self.map_errors += 1

    def finish_episode(self, ep: dict) -> None:
        c = self.state["counts"]
        c[ep["decision"]] = c.get(ep["decision"], 0) + 1
        c["시도"] = c.get("시도", 0) + 1
        with open(self.dir / "episodes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        self.update(counts=c)


def check_out_dir(cfg: dict, src: Path, out: Path) -> str | None:
    """원본을 덮어쓸 위험이 있으면 이유를 돌려준다."""
    out_r, src_dir = out.resolve(), src.resolve().parent
    live = Path(resolve(cfg, cfg["logging"]["dir"])).resolve()
    if out_r == src_dir:
        return f"출력 폴더가 원본 로그 폴더와 같습니다 ({out_r})"
    if out_r == live:
        return f"출력 폴더가 실제 로그 폴더(config.logging.dir)입니다 ({out_r})"
    return None


def play(cfg: dict, episodes: list, out_dir, speed: float = 1.0, gap_s: float = 1.5, loops: int = 1,
         sleep=time.sleep, draw_map: bool = True, max_event_wait_s: float = 3.0) -> ReplayWriter:
    """loops=0이면 끝없이 반복 (Ctrl+C로 멈춤)."""
    w = ReplayWriter(cfg, Path(out_dir), draw_map)
    for name in ("episodes.jsonl", "state.json"):                 # 재생 폴더만 비운다
        p = w.dir / name
        if p.exists():
            p.unlink()
    w.update()
    n, k = 0, 0
    while loops == 0 or k < loops:
        k += 1
        for ep in episodes:
            n += 1
            scene = scene_from_graph(cfg, ep.get("scene"))
            for wait, st, m in frames(ep, speed, gap_s):
                sleep(min(wait, max_event_wait_s))              # 긴 대기(사람 기다림 등)는 줄여서
                w.update(**st)
                w.draw(scene, n, m.get("before"), m.get("after"), m.get("label", ""), m.get("tcp"), m.get("held"))
            w.finish_episode(ep)
    w.update(stage=f"{BANNER} — 끝")
    return w


def main(argv=None, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(description="지난 실행 기록을 대시보드에 다시 보여 주기 (로봇 없이)")
    ap.add_argument("episodes", help="episodes.jsonl 경로")
    ap.add_argument("--out", default="logs_replay", help="재생 폴더 (대시보드 LEASH_LOG_DIR로 지정)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=1.5, help="단계 사이 기본 간격 (초)")
    ap.add_argument("--loop", action="store_true", help="끝없이 반복")
    ap.add_argument("--last", type=int, default=0, help="마지막 N개만")
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    src = Path(a.episodes)
    if not src.exists():
        print(f"❌ 파일이 없습니다: {src}")
        return 2
    if a.speed <= 0 or a.gap < 0 or a.last < 0:
        print("❌ --speed는 0보다 크고, --gap·--last는 0 이상이어야 합니다")
        return 2
    out = Path(a.out)
    if not out.is_absolute():
        out = Path(cfg["_root"]) / out
    why = check_out_dir(cfg, src, out)
    if why:
        print(f"❌ {why} — 원본 보호를 위해 거부합니다. --out으로 다른 폴더를 주세요.")
        return 2
    eps, bad = load_episodes(src)
    if a.last:
        eps = eps[-a.last:]
    if not eps:
        print(f"❌ 재생할 기록이 없습니다 (깨진 줄 {bad}개)")
        return 2
    print(f"{len(eps)}개 기록 재생 → {out}  (깨진 줄 {bad}개 건너뜀)")
    print(f"대시보드: LEASH_LOG_DIR={out} streamlit run dashboard/app.py")
    try:
        w = play(cfg, eps, out, a.speed, a.gap, 0 if a.loop else 1, sleep=sleep, draw_map=not a.no_map)
    except KeyboardInterrupt:
        print("\n재생 중지")
        return 0
    if w.map_errors:
        print(f"  지도 그림 실패 {w.map_errors}번 (재생은 계속됨)")
    print("재생 끝")
    return 0


if __name__ == "__main__":
    sys.exit(main())
