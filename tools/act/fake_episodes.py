"""합성 녹화: 규칙으로 만든 길을 따라가며 그린 사진을 실제 녹화와 같은 모양으로 저장한다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/bedside/bin/python tools/act/fake_episodes.py --out <빈 폴더> --thing bottle --count 12

합치기, 학습, 채점, 모델 서버가 끊기지 않고 이어지는지 보는 시험용이다. 이것으로 배운 모델은 로봇에 쓰지 않고 MLflow에도 올리지 않는다:
그림이 실물과 다르다. 그래서 meta에 synthetic: true를 적고, convert.py는 이것이 섞이면 거부한다 (--allow-synthetic으로만 받는다).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_scene as fs  # noqa: E402
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

MAKE = {"bottle": fs.bottle, "bottle_lying": fs.bottle_lying, "cup": fs.cup, "cup_lying": fs.cup_lying, "charger": fs.charger, "airpods": fs.airpods, "tissue_box": fs.tissue_box}


def config(label: str) -> dict:
    return rp.top_pick.setup(*(rp.load_config(rp.config_path(rp.ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")), label, moves=False)


def places(cfg: dict, label: str, rng, count: int):
    """놓을 수 있는 곳 안의 (물건, 자리, 길). 길이 없는 자리는 건너뛴다."""
    a, th = cfg["side"]["area"], cfg["things"][label]
    kind = rp.top_pick if rp.top_pick.from_top(th) else rp.side_pick
    made = tries = 0
    while made < count and tries < 20 * count:
        tries += 1
        r, y = rng.uniform(*a["r"]), rng.uniform(-a["y"], a["y"])
        b = MAKE[label](math.sqrt(r * r - y * y), y, rng.uniform(0, math.pi))
        top = fs.TABLE + b.height
        z = rp.top_pick.grasp_z(fs.TABLE, top, th) if kind is rp.top_pick else rp.side_pick.grip_z(fs.TABLE, top, th)
        s = sp.Spot(b.x, b.y, z, 0.0 if th.get("round") else b.yaw % (math.pi if kind is rp.top_pick else math.pi / 2), top, fs.TABLE)
        try:
            p = kind.plan(s, th, cfg)
        except rp.side_pick.NoWay:
            continue
        made += 1
        yield b, s, p


def timed(plan, cfg: dict, fps: float) -> tuple:
    """길 → fps마다의 관절각들과, 그리퍼를 닫는 줄 번호."""
    out, shut = [], 0
    for n in rp.side_pick.LEGS:
        if n == "up":
            shut = len(out)
            out += [out[-1]] * 8                                       # 닫는 동안 서 있다
        leg = plan.legs[n]
        pts = joint_path.even(leg[0], leg[1:], cfg["limits"], cfg["speed"], most=2000)
        q = joint_path.split(leg[0], pts, 0.004)
        at = np.linspace(0, len(q) - 1, max(2, round(joint_path.duration(leg[0], pts, cfg["limits"], cfg["speed"]) * fps)))
        out += [np.array([np.interp(i, range(len(q)), q[:, k]) for k in range(6)]) for i in at]
    return np.array(out), shut


def write(root: Path, name: str, label: str, body, spot, plan, cfg: dict, size, fps: float) -> Path:
    import cv2
    links, th = cfg["limits"]["links"], cfg["things"][label]
    hand = np.load(rp.ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy")
    tcp = rp.load_config(rp.config_path(rp.ROOT, "real.yaml"))["arm"]["tcp_length"]
    d, (q, shut) = root / label / name, timed(plan, cfg, fps)
    for x in ("frames", "depth"):
        (d / x).mkdir(parents=True)
    held, rows = 2 * th["half"] * 1000 if not rp.top_pick.from_top(th) else 2 * body.parts[0][2] * 1000, []
    p0, r0 = joint_path.frame(q[shut], links)
    at = r0.T @ (np.array([body.x, body.y, 0.0]) - p0)
    for i, a in enumerate(q):
        if i >= shut + 6:                                               # 들려 간다
            p, r = joint_path.frame(a, links)
            body.x, body.y, body.up = (p + r @ at).tolist()
        img, z, _ = fs.render(sp.camera_pose(a, links, hand, tcp), [body], size)
        cv2.imwrite(str(d / "frames" / f"{i:06d}.jpg"), img)
        cv2.imwrite(str(d / "depth" / f"{i:06d}.png"), np.rint(np.where(z < 10, z, 0) * 1000).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        w = 100.0 if i < shut else max(held, 100.0 - (100.0 - held) * (i - shut) / 5)
        rows.append({"i": i, "t": i / fps, "joint": np.degrees(a).round(4).tolist(), "tcp": [round(float(v), 3) for v in rp.tcp_of(np.degrees(a), links)],
                     "force": None, "joint_torque": None, "ext_torque": None, "grip_cmd": "close" if i >= shut else "open", "width": round(w, 1)})
    lines = {"synced": rows, "frames": [{"t": r["t"], "i": r["i"]} for r in rows], "states": [{"t": r["t"], "joint": r["joint"]} for r in rows],
             "events": [{"t": shut / fps, "name": "close"}, {"t": (shut + 6) / fps, "name": "close_done", "width": held}]}
    for k, v in lines.items():
        (d / f"{k}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in v), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"synthetic": True, "result": "success", "camera_clock": "capture", "task": th["task"], "object": label, "frames": len(rows), "error": None,
        "xy": [round(spot.x * 1000, 1), round(spot.y * 1000, 1)], "top_z": round(spot.top * 1000, 1), "angle": round(math.degrees(spot.yaw), 1)}), encoding="utf-8")
    return d


def make(out: Path, label: str, count: int, size=(424, 240), seed: int = 0, fps: float = 10) -> list:
    cfg = config(label)
    return [write(out, f"fake_{seed}_{i:04d}", label, b, s, p, cfg, size, fps) for i, (b, s, p) in enumerate(places(cfg, label, np.random.default_rng(seed), count))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thing", required=True, choices=sorted(MAKE))
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(f"합성 녹화 {len(make(a.out, a.thing, a.count, seed=a.seed))}회: {a.out / a.thing}")
