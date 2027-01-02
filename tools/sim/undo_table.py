"""저장(Ctrl S)한 컵과 병을 옮겨 놓고 되돌리기(Ctrl Z)를 시켜 본다 (물리 시뮬). 실제 로봇에 연결하지 않는다.

  env -u PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 venvs/sim/bin/python tools/sim/undo_table.py --n 12
  ... --seed 3 --video logs/sim/undo.mp4          (한 번만 하고 영상으로)
  ... --map cup --out logs/sim/undo_map.jsonl     (다른 것은 sim.yaml undo.photo 자리에 두고, 컵만 자리마다 옮겨 놓고. bottle도 된다)

책상은 2026-12-31 사용자 사진 그대로다: 멀티탭·고정대·세워 둔 충전기는 늘 그 자리(tools/integrated/config.yaml), 휴지 갑·컵·병은 그 옆 빈 곳 아무 데나.
되돌리는 코드(tools/integrated/memory.py undo)와 집고 놓는 코드는 고치지 않고 그대로 태운다. 가짜인 것은 팔, 그리퍼, 카메라뿐이다.
홈에서 잰 자리에는 실물에서 본 만큼의 오차를 넣는다 (sim.yaml undo). 여기서 되는 것은 실물에서 된다는 증거가 아니다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as sim  # noqa: E402  (경로와 시뮬 도구를 그대로 쓴다)

import mujoco  # noqa: E402
import pour_trial as pt  # noqa: E402
from bedside_core.safety import body  # noqa: E402
from integrated import memory, stations, table as desk  # noqa: E402
from integrated.settings import C  # noqa: E402

ft, fs, w, rp = sim.ft, sim.fs, sim.w, sim.ft.rp
T = fs.TABLE
KEYS = {"cup": "cup", "bottle": "bottle_open"}
MAKE = {"cup": fs.cup, "bottle": fs.bottle_open}
SIZE = {"cup": dict(half=0.039, top=T + 0.095, round=True), "bottle": dict(half=0.030, top=T + 0.190)}
FIXED = [*desk.fixtures(), *desk.Table.stood(None, [])]


def remembered(draw, most: int = 6):
    """같은 자세에서 같은 것을 볼 때는 다시 그리지 않는다 (홈에서 여러 장 본다. 그리는 데 시간의 3/4이 든다)."""
    kept: dict = {}

    def render(t, bodies, *a, **kw):
        key = (np.round(t, 4).tobytes(), tuple((round(b.x, 5), round(b.y, 5), round(b.yaw, 4), round(b.up, 5), b.label) for b in bodies), a, tuple(kw.items()))
        if key not in kept:
            kept[key] = draw(t, bodies, *a, **kw)
            for old in list(kept)[:-most]:
                del kept[old]
        img, d, who = kept[key]
        return img.copy(), d, who
    return render


fs.render = remembered(fs.render)


def settings() -> dict:
    """통합 프로그램(run.py configs)과 같은 컵, 병 설정."""
    files = [rp.load_config(rp.config_path(rp.ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")]
    cfgs = {"cup": sim.srv.zones(rp.top_pick.setup(*files, "cup", moves=False), "real"), "bottle": pt.config("check", None, True)}
    for c in cfgs.values():
        c["side"]["space"] = C["paths"]["space"]
    return cfgs


def gap(a, b) -> float:
    """두 물건(body.Post) 겉면 사이 (m). 겹치면 음수."""
    return min(float(body.distance(body.shell(a, T, 0.005), b).min()), float(body.distance(body.shell(b, T, 0.005), a).min()))


def post(key: str, at) -> body.Post:
    x, y, yaw = at
    return body.Post(key, x, y, yaw=yaw, **SIZE[key])


def layout(seed: int, c: dict, sees) -> dict:
    """휴지 갑 자리, 저장할 때와 옮긴 뒤의 컵·병 자리 {"box_at", "was", "now"}. 겉면이 서로 apart보다는 떨어져 있다. sees(Post): 홈 화면에 다 보이는지."""
    rng, u = np.random.default_rng([7, seed]), c["undo"]
    pick = lambda r: float(rng.uniform(*r))  # noqa: E731
    for _ in range(2000):
        box = pick(u["box"]["x"]), pick(u["box"]["y"]), pick(u["box"]["yaw"])
        still = [*FIXED, body.Post("휴지 갑", *box[:2], 0.060, box[2], T + 0.118, 0.0585)]
        if min(gap(still[-1], f) for f in FIXED) < u["apart"]:
            continue
        out = {"box_at": [*box, pick(u["paper"])]}
        for when in ("was", "now"):
            put, got = {}, [*still]
            for key in KEYS:
                for _ in range(200):
                    at = pick(u["x"]), pick(u["y"]), pick([0, math.pi / 2])
                    p = post(key, at)
                    if when == "now" and math.hypot(at[0] - out["was"][key][0], at[1] - out["was"][key][1]) < u["moved"]:
                        continue
                    if sees(p) and min(gap(p, o) for o in got) >= u["apart"]:
                        put[key] = at
                        got.append(p)
                        break
            out[when] = put
            if len(put) < 2:
                break
        if len(out["was"]) == 2 == len(out.get("now", ())):
            return out
    raise RuntimeError("놓을 자리를 못 찾음")


class DeskArm(w.SimArm):
    """물건 여러 개를 차례로 집는 팔. 물건끼리 닿은 힘(든 물건이 옆 물건을 친 것)도 남긴다."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.bump: dict = {}
        self.body_of = self.m.geom_bodyid

    def _feel(self) -> None:
        super()._feel()
        f = np.zeros(6)
        for i in range(self.d.ncon):
            g = self.d.contact[i]
            if self.robot[g.geom1] or self.robot[g.geom2] or self.desk in (g.geom1, g.geom2):
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f)
            key, n = tuple(sorted((self.name[g.geom1], self.name[g.geom2]))), float(np.linalg.norm(f[:3]))
            if n > self.bump.get(key, (0,))[0]:
                self.bump[key] = round(n, 1), round(self.d.time, 1)

    def spot(self, k: int) -> np.ndarray:
        """물건 k의 [x, y, yaw, 기운 각도, 바닥 높이]."""
        o = self.d.body(f"o{k}")
        r = o.xmat.reshape(3, 3)
        return np.array([*o.xpos[:2], math.atan2(r[1, 0], r[0, 0]), math.acos(float(np.clip(r[2, 2], -1, 1))), o.xpos[2] - T])

    def put(self, k: int, at) -> None:
        """사람이 물건 k를 옮겨 놓는다."""
        a, v = self.m.jnt_qposadr[self.m.body(f"o{k}").jntadr[0]], self.m.jnt_dofadr[self.m.body(f"o{k}").jntadr[0]]
        self.d.qpos[a:a + 7] = [at[0], at[1], T + 0.0005, math.cos(at[2] / 2), 0, 0, math.sin(at[2] / 2)]
        self.d.qvel[v:v + 6] = 0


class Seen:
    """카메라에 보이는 책상. 물건마다 홈에서는 크게, 가까이에서는 작게 어긋나 보인다. 놓인 자리가 바뀌면 새로 뽑는다."""

    def __init__(self, arm, names, err: dict, rng):
        self.arm, self.names, self.e, self.rng, self.at = arm, names, err, rng, {}
        self.still = [fs.Body("", o.x, o.y, o.yaw, [("box", o.half, o.half2, 0.0, o.top - T, (60, 60, 60))]) for o in FIXED]

    def _off(self, key: str, x: float, y: float) -> tuple:
        was = self.at.get(key)
        if was is None or math.hypot(was[0] - x, was[1] - y) > 0.02:
            e = self.e.get(key, self.e["other"])
            r, t, a = self.rng.normal(*e["far"]), self.rng.normal(0, e["side"]), math.atan2(y, x)
            home = np.array([r * math.cos(a) - t * math.sin(a), r * math.sin(a) + t * math.cos(a)])
            self.at[key] = was = x, y, home, self.rng.normal(0, self.e["close"], 2)
        return was[2:]

    def __call__(self) -> list:
        home = self.arm.at()[2][2] > self.e["home_z"]
        out = []
        for key, b in zip(self.names, self.arm.scene()):
            d = self._off("box" if key == "paper" else key, b.x, b.y)[0 if home else 1]
            b.x, b.y = b.x + d[0], b.y + d[1]
            out.append(b)
        box = out[self.names.index("box")]
        paper = fs.Body("", box.x, box.y, box.yaw + math.pi / 2, [("box", 0.035, 0.006, 0.0, self.paper, (255, 255, 255))], up=0.118)
        return [*out, paper, *self.still]


def visible():
    """(홈 화면에 다 보이는지 묻는 함수(Post), 카메라 자리, 홈 관절, 설정)."""
    cfgs = settings()
    home = np.asarray(cfgs["cup"]["start_joints"], float)
    look = rp.eye_of(cfgs["cup"]["limits"]["links"])
    keep = rp.sp.inside((480, 848), rp.settings()["eyes"]["keep_px"], cfgs["cup"]["record"]["edge_px"])

    def sees(p) -> bool:                                          # 안 보이는 곳에 둔 것은 저장부터 안 된다. 잰 자리가 틀려도 보이게 조금 넉넉히
        v = np.round(rp.sp.pixels(body.shell(replace(p, half=p.half + 0.012, top=p.top + 0.012), T, 0.02), fs.K, look(home))).astype(int)
        return bool(((v >= 0) & (v < (848, 480))).all() and keep[v[:, 1], v[:, 0]].all())
    return sees, look, home, cfgs


def spots(key: str, c: dict) -> list:
    """sim.yaml undo.photo의 배치에서 key만 옮겨 볼 자리들 [layout과 같은 모양]. 안 보이거나 다른 물건과 겹치는 자리는 뺀다."""
    u, sees = c["undo"], visible()[0]
    f, out = u["photo"], []
    other = next(k for k in KEYS if k != key)
    still = [*FIXED, body.Post("휴지 갑", *f["box"][:2], 0.060, f["box"][2], T + 0.118, 0.0585), post(other, f[other])]
    for i, x in enumerate(np.arange(*f["x"])):
        for j, y in enumerate(np.arange(*f["y"])):
            at = float(round(x, 3)), float(round(y, 3)), float(np.random.default_rng([17, i, j]).uniform(0, math.pi / 2))
            p = post(key, at)
            if sees(p) and min(gap(p, o) for o in still) >= u["apart"] and math.hypot(at[0] - f[key][0], at[1] - f[key][1]) >= u["moved"]:
                out.append({"box_at": [*f["box"], u["paper"][0]], "was": {k: tuple(f[k]) for k in KEYS}, "now": {key: at, other: tuple(f[other])}})
    return out


def once(seed: int, change: dict | None = None, video: str = "", say=lambda s: None, lay: dict | None = None) -> dict:
    """한 번: 놓는다 → 저장 → 사람이 컵과 병을 옮긴다 → 되돌리기. change: {"drop": 0} 같은 바꿔 볼 값 (config.yaml의 memory). lay: 정한 배치 (없으면 seed로 뽑는다)."""
    c = sim.load_config(sim.ROOT / "tools/config/sim.yaml")
    for k, v in (change or {}).items():
        C["memory"][k] = v
    (sees, look, home, cfgs), rng = visible(), np.random.default_rng([13, seed])
    links, parts = cfgs["cup"]["limits"]["links"], cfgs["cup"]["body"]
    lay = lay or layout(seed, c, sees)
    u, names = c["undo"], [*KEYS, "box"]
    things = [*(MAKE[k](*lay["was"][k]) for k in KEYS), fs.tissue_box(*lay["box_at"][:3])]
    pick = lambda r: float(rng.uniform(*r))  # noqa: E731
    dice = {"masses": [pick(u["mass"][k]) for k in names], "mass": 0.1, "mu": pick([0.4, 0.7]), "round": 0.0, "pad": pick(c["gripper"]["pad_friction"]), "table": 0.4, "advance": pick(c["gripper"]["advance"]),
            "spike": pick(c["robot"]["spike_n"]), "yaw_error": 0.0, "force": 20, "by_point": seed % 2}
    walls = [{"min": [o.x - a, o.y - b, T], "max": [o.x + a, o.y + b, o.top]} for o in FIXED for a, b in [(o.half, o.half2) if abs(math.sin(o.yaw)) < 0.5 else (o.half2, o.half)]]
    film = sim.Film(video) if video else None
    arm = DeskArm(home, links, parts, things, c, dice, film, every=1 / 12, walls=walls)
    out = {"seed": seed, **{k: {a: np.round(v, 3).tolist() for a, v in lay[k].items()} if isinstance(lay[k], dict) else np.round(lay[k], 3).tolist() for k in lay}, "said": []}

    def tell(text: str) -> None:
        out["said"].append(text)
        say(text)
    t0 = time.time()
    with w.Clock(arm.advance), tempfile.TemporaryDirectory() as tmp:
        arm.advance(0.3)
        scene = Seen(arm, names, u["error"], rng)
        scene.paper = lay["box_at"][3]
        cam, eyes = w.SimCamera(arm, look, c["camera"]["depth"], rng), fs.FakeEyes(arm, look, scene)
        cam.scene = scene
        st = {k: stations.Station(arm, cam, eyes, cfgs[k], KEYS[k], None, Path(tmp), "fetch") for k in KEYS}
        watch = Watch()
        for s in st.values():
            s.watch, s.fixed = watch, [*s.fixed, *desk.fixtures()]
        table = desk.Table(st["bottle"], st["cup"])
        force = {st["cup"]: cfgs["cup"]["things"]["cup"]["force_n"], st["bottle"]: cfgs["bottle"]["side"]["pour"]["force_n"]}

        def use(s) -> None:
            arm.dice["force"] = force[s]
        goals = memory.unpack(memory.pack(memory.remember(table, tell)))
        start = [arm.spot(k) for k in range(3)]
        for k, key in enumerate(KEYS):
            arm.put(k, lay["now"][key])
        time.sleep(1.0)
        left = [arm.spot(k) for k in range(3)]
        if len(goals) == 2:
            out["went"] = memory.undo(table, goals, use, tell)
        time.sleep(0.5)
    judge(out, arm, start, left, {k: g for k, g in goals.items()})
    out["seconds"], out["real_s"] = round(arm.d.time), round(time.time() - t0)
    if film:
        film.close()
    return out


class Watch:
    """정지가 없는 감시."""
    why = ""

    def __call__(self) -> str:
        return self.why

    __enter__ = lambda self: self  # noqa: E731
    __exit__ = lambda self, *a: None  # noqa: E731


def judge(out: dict, arm, start, left, goals) -> None:
    """물건마다 제자리인지(back), 건드리지 않았는지(kept), 그리고 잘못된 것(bad)."""
    end, out["bad"] = [arm.spot(k) for k in range(3)], []
    for k, name in enumerate(("cup", "bottle", "box")):
        off, went = float(np.hypot(*(end[k] - start[k])[:2])), float(np.hypot(*(end[k] - left[k])[:2]))
        out[name] = {"off_mm": round(off * 1000, 1), "went_mm": round(went * 1000, 1), "lean": round(math.degrees(end[k][3]), 1)}
        if end[k][3] > 0.2 or end[k][4] < -0.05:
            out["bad"].append(f"{name} 넘어짐")
    kinds = {"cup": "컵", "bottle": "병"}
    done = {k: any(t.startswith(f"[{n}] 됨") for t in out["said"]) for k, n in kinds.items()}
    out["back"] = {k: done[k] and out[k]["off_mm"] <= 30 for k in kinds}
    if not out.get("went", True):
        out["bad"].append("로봇이 멈춰 섬")
    if out["box"]["went_mm"] > 5:
        out["bad"].append(f"휴지 갑이 {out['box']['went_mm']:.0f}mm 밀림")
    for k in kinds:
        if not done[k] and out[k]["went_mm"] > 5 and out[k]["off_mm"] > 5:
            out["bad"].append(f"{kinds[k]}을 못 옮겼는데 {out[k]['went_mm']:.0f}mm 움직임")
        if done[k] and out[k]["off_mm"] > 30:
            out["bad"].append(f"{kinds[k]}이 제자리에서 {out[k]['off_mm']:.0f}mm")
    hit = {}
    mine = {f"물건{arm.first + i}": n for i, n in enumerate(("컵", "병", "휴지 갑"))}
    for (a, b), (n, t, _) in arm.log.items():
        what = mine.get(b, b)
        if b.startswith("벽") or what == "휴지 갑" or (b == "테이블" and n > 0.5) or a not in ("판", "손가락", "손가락 마디"):
            hit[f"{a}-{what}"] = [n, t]
    out["touch"] = dict(sorted(hit.items(), key=lambda v: -v[1][0])[:5])
    out["bump"] = {"-".join(mine.get(x, x) for x in k): v for k, v in arm.bump.items()}


def print_nothing(text: str) -> None:
    pass


def table_of(rows: list) -> str:
    n = len(rows)
    both = sum(all(r["back"].values()) for r in rows)
    one = {k: sum(r["back"][k] for r in rows) for k in ("cup", "bottle")}
    bad = sum(bool(r["bad"]) for r in rows)
    return f"| {n} | {both} ({both / n:.0%}) | {one['cup']} ({one['cup'] / n:.0%}) | {one['bottle']} ({one['bottle'] / n:.0%}) | {bad} |"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--video", default="", help="한 번만 하고 영상으로 (mp4)")
    ap.add_argument("--map", choices=list(KEYS), help="정한 배치에서 이것만 자리마다 옮겨 놓고 되돌려 본다")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("i", "n"), help="--map의 자리를 n으로 나눈 것 가운데 i번째만")
    ap.add_argument("--set", nargs="*", default=[], help="바꿔 볼 memory 값 (config.yaml). 예: drop=0")
    ap.add_argument("--out", type=Path, help="시도마다의 값을 이어 적을 jsonl")
    a = ap.parse_args()
    change = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    if a.video:
        print(json.dumps(once(a.seed, change, a.video, say=lambda s: print("  " + s, flush=True)), ensure_ascii=False, indent=1))
        return 0
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
    rows, lays = [], [None] * a.n
    if a.map:
        lays = spots(a.map, sim.load_config(sim.ROOT / "tools/config/sim.yaml"))[a.part[0]::a.part[1]]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(once, range(a.seed, a.seed + len(lays)), [change] * len(lays), [""] * len(lays), [print_nothing] * len(lays), lays):
            rows.append(r)
            print(f"{r['seed']}: {r['now'][a.map] if a.map else ''} 컵 {'됨' if r['back']['cup'] else '안 됨'}, 병 {'됨' if r['back']['bottle'] else '안 됨'} ({r['seconds']}초){' / 잘못됨: ' + ', '.join(r['bad']) if r['bad'] else ''}", flush=True)
            if a.out:
                with a.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("| 배치 | 둘 다 되돌림 | 컵 | 병 | 잘못됨 |\n|---|---|---|---|---|\n" + table_of(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
