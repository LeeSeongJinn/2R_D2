"""병 방향을 옆면(body)으로 잰 것과 윗면(top, 어깨)으로 잰 것을 물리 시뮬의 참값과 비교한다. 팔은 홈에서 움직이지 않는다 (로봇 없음).

seed마다 병 자리·각도를 바꿔 홈에서 손목 카메라(시뮬)로 재고, 사진마다 두 방법의 각도 오차(네모라 90도마다 같음)를 모은다.

    venvs/sim/bin/python tools/sim/yaw_compare.py --n 60 --workers 3
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as sim  # noqa: E402


def once(seed: int) -> dict:
    rng = np.random.default_rng(20_000 + seed)
    x, y, yaw = float(rng.uniform(0.50, 0.70)), float(rng.uniform(-0.17, 0.20)), float(rng.uniform(0, math.pi / 2))
    c = sim.load_config(sim.ROOT / "tools/config/sim.yaml")
    cfg = sim.srv.thing_config("bottle", moves=False)
    cfg["record"]["yaw_from"] = "both"
    cam = c["camera"]
    dice = {"mass": 0.05, "mu": 0.5, "round": 0.0, "pad": 1.0, "table": 0.4, "advance": 0.0, "spike": 0.0,
            "yaw_error": float(rng.normal(0, cam["yaw"] / 2)), "eye": [float(rng.uniform(-cam["xy"], cam["xy"])) for _ in range(2)] + [float(rng.uniform(-cam["z"], cam["z"]))],
            "force": 30, "by_point": 0}
    b = sim.fe.MAKE["bottle"](x, y, yaw)
    links, parts = cfg["limits"]["links"], cfg["body"]
    arm = sim.w.SimArm(np.asarray(cfg["start_joints"], float), links, parts, [b], c, dice, None)
    look = sim.ft.rp.eye_of(links)

    def pose(q):
        t = look(q).copy()
        t[:3, 3] += dice["eye"]
        return t
    sp, frames = sim.ft.rp.sp, []
    real = sp.look

    def keep(*a, **k):
        try:
            return real(*a, **k)
        finally:
            if sp.LAST:
                frames.append({k2: (None if v is None or k2 == "points" else [math.degrees(v[0]), v[1] * 1000]) for k2, v in sp.LAST.items() if k2 != "points"})
    sp.look = keep
    out = {"seed": seed, "xy": [round(x, 3), round(y, 3)], "true_deg": round(math.degrees(yaw % (math.pi / 2)), 1)}
    with sim.w.Clock(arm.advance), tempfile.TemporaryDirectory() as tmp:
        arm.advance(0.3)
        camera, eyes = sim.w.SimCamera(arm, pose, cam["depth"], rng), sim.fs.FakeEyes(arm, pose, arm.scene)
        st = sim.ft.rp.Station(arm, camera, eyes, cfg, "bottle", None, Path(tmp), "fetch")
        try:
            s = st.look()
            out["used_err"] = round(math.degrees(sp.turn_gap(s.yaw, yaw)), 2)
        except sp.NotYet as e:
            out["why"] = str(e)
    sp.look = real
    for k in ("body", "top"):
        errs = [math.degrees(sp.turn_gap(math.radians(f[k][0]), yaw)) for f in frames if f.get(k)]
        out[k] = {"frames": len(errs), "err_deg": [round(e, 2) for e in errs], "miss_mm": [round(f[k][1], 1) for f in frames if f.get(k)]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(once, range(a.n)))
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for k in ("body", "top"):
        e = np.array([v for r in rows for v in r[k]["err_deg"]])
        if len(e):
            print(f"{k}: 사진 {len(e)}장, 오차 평균 {e.mean():.2f}도, 가운데 {np.median(e):.2f}, 90% {np.percentile(e, 90):.2f}, 최대 {e.max():.2f}, 5도 넘음 {(e > 5).sum()}")
        else:
            print(f"{k}: 못 잼")
    near45 = [r for r in rows if abs(r["true_deg"] - 45) < 10]
    for k in ("body", "top"):
        e = np.array([v for r in near45 for v in r[k]["err_deg"]])
        if len(e):
            print(f"  대각선 근처(35~55도) {k}: 오차 평균 {e.mean():.2f}도, 최대 {e.max():.2f}")
    used = [r["used_err"] for r in rows if "used_err" in r]
    print(f"both로 쓴 각도: {len(used)}/{len(rows)}번 잼, 오차 평균 {np.mean(used):.2f}도, 최대 {max(used):.2f}" if used else "both: 못 잼")
    for r in rows:
        if "why" in r:
            print("  못 잼:", r["seed"], r["true_deg"], r["why"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
