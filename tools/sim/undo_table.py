"""저장한 자리로 되돌리기(tools/integrated/memory.py)를 이 탁자에서 통째로 해 본다. 실제 로봇에 연결하지 않는다.

venvs/sim/bin/python tools/sim/undo_table.py --n 14 --out logs/sim/undo.jsonl
멀티탭, 고정대, 충전선은 config.yaml의 자리에 두고 컵, 병, 휴지 갑을 그 옆 빈 곳에 놓는다. 짝수 번은 서로 5~30mm까지 붙인다. 휴지 갑은 옮기지 않는다.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/sim")]
from run import fe, fs, ft, load_config, srv, w  # noqa: E402
import pour_trial as pt  # noqa: E402
from bedside_core.safety import body  # noqa: E402
from integrated import memory, stations, table as desk  # noqa: E402

LABELS = ("bottle", "cup", "tissue_box")
S = load_config(ROOT / "tools/config/undo_sim.yaml")
MAKE = {"bottle": fs.bottle_open, "cup": fs.cup, "tissue_box": fs.tissue_box}


def _cull(hit):
    """가짜 카메라가 물건마다 모든 광선을 계산하던 것을, 물건을 감싼 공을 지나는 것만 하게. 그림은 똑같고 빠르다. 이 시뮬에서만 바꿔 낀다."""
    def near(o, d, part):
        lo, hi = np.array([-part[1], -part[2], part[3]]), np.array([part[1], part[2], part[4]])
        if part[0] == "cup":                                   # 입구가 적힌 폭보다 넓다
            wide = max(part[1], S["size"]["cup"][0])
            lo[:2], hi[:2] = -wide, wide
        elif part[0] != "box":                                 # 기둥의 반지름은 part[1]
            lo[1], hi[1] = -part[1], part[1]
        to, r = (lo + hi) / 2 - o, float(np.linalg.norm(hi - lo)) / 2 + 1e-3
        room, out = float(to @ to) - r * r, np.full(len(d), np.inf)
        if room <= 0:
            return hit(o, d, part)
        along = d @ to
        m = (along > 0) & (along * along >= (d * d).sum(1) * room)
        out[m] = hit(o, d[m], part)
        return out
    return near


fs._box, fs._round, fs._open_cup = _cull(fs._box), _cull(fs._round), _cull(fs._open_cup)


def post(label: str, p) -> body.Post:
    half, top = S["size"][label]
    return body.Post(label, p[0], p[1], half, p[2], top, round=label == "cup")


def gap(a, b) -> float:
    return float(min(body.distance(body.shell(a, fs.TABLE), b).min(), body.distance(body.shell(b, fs.TABLE), a).min()))


def layout(seed: int) -> tuple:
    """({저장할 때의 자리}, {지금 자리}). 자리는 (x, y, yaw)."""
    u, fixed, p0 = np.random.default_rng([seed, 5]).uniform, desk.desk(), S["place"]
    at, b = p0["thing"], p0["tissue_box"]
    while True:
        box, out = (u(*b["x"]), u(*b["y"]), u(*b["yaw"])), []
        for _ in range(p0["tries"]):
            d = {"bottle": (u(*at["x"]), u(*at["y"]), u(*p0["yaw"])), "cup": (u(*at["x"]), u(*at["y"]), 0.0), "tissue_box": box}
            p = {k: post(k, v) for k, v in d.items()}
            near = min(gap(p[a], p[b]) for a, b in (("bottle", "cup"), ("bottle", "tissue_box"), ("cup", "tissue_box")))
            if near > p0["gap"] and (seed % 2 or near < p0["close"]) and min(gap(p[k], f) for k in LABELS for f in fixed) > p0["fixed"]:
                if not out or all(math.hypot(d[k][0] - out[0][k][0], d[k][1] - out[0][k][1]) > p0["moved"] for k in ("bottle", "cup")):
                    out.append(d)
            if len(out) == 2:
                return out[0], out[1]


def once(seed: int, change: dict | None = None, where: tuple | None = None) -> dict:
    """change: config.yaml memory의 값과 drop(병을 놓는 높이), 틀림(eye: 카메라가 어긋난 거리)을 바꿔 본다."""
    change, t0 = change or {}, time.time()
    memory.C["memory"].update({k: v for k, v in change.items() if k in memory.C["memory"]})
    c, rng = load_config(ROOT / "tools/config/sim.yaml"), np.random.default_rng([seed, 9])
    was, now = where or layout(seed)
    files = [ft.rp.load_config(ft.rp.config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    cfgs = {"cup": ft.rp.top_pick.setup(*copy.deepcopy(files), "cup", moves=False), "bottle_open": pt.config("mock", None, True)}
    for v in cfgs.values():
        v["side"]["space"] = memory.C["paths"]["space"]
    cfgs["bottle_open"]["side"]["back"] = change.get("back", S["bottle"]["back"])
    cfgs["bottle_open"]["things"]["bottle_open"]["shape"]["away"] = S["bottle"]["away"]
    cfgs["bottle_open"]["side"]["drop"] = change.get("drop", cfgs["bottle_open"]["side"]["drop"])
    links, parts, pick = cfgs["cup"]["limits"]["links"], cfgs["cup"]["body"], lambda v: float(rng.uniform(*v))
    e = c["camera"]["xy"]
    start, paper = S["world"], S["paper"]
    dice = {"mass": start["mass"], "mu": start["friction"], "round": 0.0, "pad": pick(c["gripper"]["pad_friction"]), "table": start["table_friction"], "advance": pick(c["gripper"]["advance"]), "spike": pick(c["robot"]["spike_n"]),
            "yaw_error": 0.0, "eye": [pick((-e, e)), pick((-e, e)), pick((-c["camera"]["z"], c["camera"]["z"]))], "force": start["force_n"], "by_point": seed % 2}
    weigh = {k: (pick(c["things"][k]["mass"]), pick(c["things"][k]["friction"])) for k in LABELS}
    plain = w.thing_xml
    w.thing_xml = lambda b, rnd, mass, mu: plain(b, rnd, *weigh[b.label])
    walls = [{"min": [o.x - o.half, o.y - (o.half2 or o.half), fs.TABLE], "max": [o.x + o.half, o.y + (o.half2 or o.half), o.top]} for o in desk.desk()[:2]]
    try:
        arm = w.SimArm(np.asarray(cfgs["cup"]["start_joints"], float), links, parts, [MAKE[k](*was[k]) for k in LABELS], c, dice, walls=walls)
    finally:
        w.thing_xml = plain
    real = arm.scene

    def scene() -> list:
        """갑 위로 나온 휴지는 사진에만 있다 (물리에는 없고, 길은 이것도 피해 간다)."""
        b = real()
        return [*b, fs.Body("", b[2].x, b[2].y, b[2].yaw + paper["yaw"], [("box", *paper["size"][:2], 0.0, paper["size"][2], (255, 255, 255))], up=paper["up"])]
    arm.scene = scene
    look = ft.rp.eye_of(links)

    def pose(q):
        t = look(q).copy()
        t[:3, 3] += dice["eye"]
        return t

    def put(where: dict) -> None:
        for i, k in enumerate(LABELS):
            a = arm.m.jnt_qposadr[arm.m.body(f"o{i}").jntadr[0]]
            x, y, yaw = where[k]
            arm.d.qpos[a:a + 7] = [x, y, fs.TABLE + 0.0005, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            arm.d.qvel[arm.m.jnt_dofadr[arm.m.body(f"o{i}").jntadr[0]]:][:6] = 0
    said, out, path = [], {"seed": seed, "close": seed % 2 == 0, "change": change}, []
    at = lambda i: arm.d.body(f"o{i}").xpos[:2].copy()  # noqa: E731
    with w.Clock(arm.advance), tempfile.TemporaryDirectory() as tmp:
        arm.advance(0.3)
        cam, eyes = w.SimCamera(arm, pose, c["camera"]["depth"], rng), fs.FakeEyes(arm, pose, scene)
        st = {k: stations.Station(arm, cam, eyes, v, k, None, Path(tmp), "fetch", None) for k, v in cfgs.items()}
        for s in st.values():
            s.watch, s.fixed = lambda: "", desk.fixtures()
        t = desk.Table(st["bottle_open"], st["cup"])
        goals = memory.remember(t, said.append)
        put(now)
        arm.advance(0.3)
        arm.log.clear()
        box = at(2)

        def use(s) -> None:
            arm.dice["force"] = s.thing["force_n"]
        arm.frame, arm.every = lambda a: path.append([round(float(v), 4) for v in (*a.joints(), *at(0), *at(1), *at(2), np.linalg.norm(a.f))]), S["frame_s"]
        fine = memory.undo(t, goals, use, said.append)
        time.sleep(0.5)
        off = {k: round(float(np.hypot(*(at(i) - was[k][:2]))), 4) for i, k in enumerate(LABELS[:2])}
        up = {k: round(float(arm.d.body(f"o{i}").xmat[8]), 3) for i, k in enumerate(LABELS)}
        out.update(remembered=sorted(goals), fine=fine, off=off, box=round(float(np.hypot(*(at(2) - box))), 4), fallen=[k for k, v in up.items() if v < S["fallen"]],
                   ok=sum(v < S["done"] for v in off.values()), seconds=round(arm.d.time), cpu=round(time.time() - t0), was=was, now=now,
                   touch=sorted(([*k, *v] for k, v in arm.log.items() if k[0] != "판" or k[1].startswith(("벽", "테이블"))), key=lambda v: -v[2])[:8],
                   press=max([v[0] for k, v in arm.log.items() if k[0] == "판" and not k[1].startswith(("벽", "테이블"))], default=0.0), said=said, path=path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--set", nargs="*", default=[], help="예: space=0.005 roomy=0.02 drop=0.0")
    a = ap.parse_args()
    change, rows = {k: float(v) for k, v in (s.split("=") for s in a.set)}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(once, a.seed + i, change) for i in range(a.n)]):
            r = f.result()
            rows.append(r)
            if a.out:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                with a.out.open("a", encoding="utf-8") as g:
                    g.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(r["seed"], f"{r['ok']}/2", "멈춤" if not r["fine"] else "", r["off"], "갑", r["box"], "넘어짐" if r["fallen"] else "", r["touch"][:3], f"{r['cpu']}s", flush=True)
    for close in (True, False):
        r = [x for x in rows if x["close"] == close]
        if r:
            print(f"{'붙음' if close else '떨어짐'}: 제자리 {sum(x['ok'] for x in r)}/{2 * len(r)}, 로봇이 섬 {sum(not x['fine'] for x in r)}, 넘어짐 {sum(bool(x['fallen']) for x in r)}, 갑이 5mm 넘게 밀림 {sum(x['box'] > 0.005 for x in r)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
