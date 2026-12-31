"""녹화를 LeRobot 형식으로 바꾼다. 이 스크립트는 로봇을 움직이지 않는다. 원본은 고치지 않는다.
  venvs/smolvla/bin/python tools/act/convert.py          티슈 녹화만
  venvs/smolvla/bin/python tools/act/convert.py --many   여러 물건의 녹화를 하나로 합친다 (SmolVLA용. act.yaml many). 한 회마다 할 일 글이 다르다
입력: 손목 컬러 그림, 관절 6개(도)와 그리퍼 폭(0~1).  답: 다음 장의 관절 6개(도)와 그리퍼 명령(1 = 열기, 0 = 닫기).
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from episodes import usable  # noqa: E402

NAMES = [f"joint{i}" for i in range(1, 7)]


def settings() -> dict:
    """tools/config/act.yaml. ACT_CONFIG에 다른 파일을 적으면 그것 (시험용)."""
    import yaml
    return yaml.safe_load(Path(os.environ.get("ACT_CONFIG") or ROOT / "tools/config/act.yaml").read_text(encoding="utf-8"))


def until_level(rows: list, events: list, deg: float = 1.0) -> list:
    """붓기 녹화에서 병을 다시 세운 데까지 (2026-12-28 사용자: 제자리에 놓고 홈으로 가는 것은 배우지 않는다). 붓는 동안 병은 6번 관절만으로 기운다."""
    t = {e["name"]: e["t"] for e in events}
    if not {"pour_tilt", "pour_upright"} <= set(t):
        raise SystemExit("붓기 시각이 없는 녹화입니다")
    q6 = min(rows, key=lambda r: abs(r["t"] - t["pour_tilt"]))["joint"][5]
    for i, r in enumerate(rows):
        if r["t"] > t["pour_upright"] and abs(r["joint"][5] - q6) < deg:
            return rows[:i + 1]
    raise SystemExit("병을 다시 세운 순간을 찾지 못했습니다")


def parts(rows: list, events: list, near: float = 0.275, over: float = 0.03, above: float = 0.36) -> dict:
    """녹화 한 회를 하는 일로 나눈다. 로봇이 모델에 묻는 단계와 같아야 한다 (vla_whole.py, vla_pour.py).
    reach: 손끝이 물건에서 near(m, side.yaml look)에 들 때까지, close: 다가가 닫을 때까지, lift: 들어 올릴 때까지 (2026-12-30 사용자: 더 세분화)
    close는 near보다 over만큼 먼저 시작해 reach와 조금 겹친다. 로봇이 near 바로 앞에 서도 다음 글을 배운 자리에 있게.
    붓기는 이어서 carry: 든 병을 컵 옆까지, tilt: 기울여 붓기, upright: 다시 세우기.
    grasp(앞의 셋)와 pour(뒤의 셋)는 합친 것이다. cup-pour-smolvla v1이 그렇게 배웠다."""
    t = {e["name"]: e["t"] for e in events}
    if "strayed" in t:                                 # 일부러 벗어난 녹화 (stray.py): 벗어나는 움직임은 빼고 돌아오는 것부터
        rows = [r for r in rows if r["t"] >= t["strayed"]]
    if "lift_done" not in t and "look" not in t and "close_done" in t:      # 휴지. reach: 손끝이 above(m) 아래, 곧 갑 위에 설 때까지. close, lift는 같다 (로봇: act_run.py)
        z = [r["tcp"][2] / 1000 for r in rows]
        there, soon = (next((i for i, v in enumerate(z) if v < h), None) for h in (above, above + over))
        if there is None:
            raise SystemExit("갑 위까지 내려온 적이 없는 녹화입니다")
        return {"reach": rows[:there + 1], "close": [r for r in rows[soon:] if r["t"] <= t["close_done"]], "lift": [r for r in rows if r["t"] > t["close_done"]]}
    if "lift_done" not in t:
        raise SystemExit("물건을 들어 올린 시각이 없는 녹화입니다")
    pours = "pour_tilt" in t
    rows, up = until_level(rows, events) if pours else rows, t["lift_done"]
    got = {"grasp": [r for r in rows if r["t"] <= up]}
    if "close" in t and "close_done" in t:
        at = np.array(min(rows, key=lambda r: abs(r["t"] - t["close"]))["tcp"][:3])
        far = [float(np.linalg.norm(np.array(r["tcp"][:3]) - at)) / 1000 for r in got["grasp"]]
        first = lambda d: next(i for i, v in enumerate(far) if v < d)  # noqa: E731
        got.update(reach=got["grasp"][:first(near) + 1], close=[r for r in got["grasp"][first(near + over):] if r["t"] <= t["close_done"]],
                   lift=[r for r in got["grasp"] if r["t"] > t["close_done"]])
    if pours:
        held, tilt, back = [r for r in rows if r["t"] > up], t["pour_tilt"], t["pour_upright"]
        got.update(pour=held, carry=[r for r in held if r["t"] <= tilt], tilt=[r for r in held if tilt < r["t"] <= back], upright=[r for r in held if r["t"] > back])
    return got


def split_up(eps: list, val: list, c: dict) -> tuple:
    """([(물건, 폴더, 글, 구간 이름)], 확인용 번호들). 구간이 있는 물건은 한 회가 여러 개가 된다. 한 회의 구간들은 배우기와 확인하기로 갈라지지 않는다."""
    out, held = [], []
    for i, (thing, d, task) in enumerate(eps):
        for name, said in (c["many"]["things"].get(thing, {}).get("parts") or {"": task}).items():
            held += [len(out)] if i in val else []
            out.append((thing, d, said, name))
    return out, held


def steps(c: dict) -> int:
    """단계마다의 글과 사진 범위를 표로 (many.step_list). 사진은 묶지 않아 가볍다. 학습용으로 바꿀 때도 같은 parts()로 나눈다. 녹화가 늘면 다시 부르면 된다."""
    out, n = ROOT / c["many"]["step_list"], Counter()
    lines = []
    for thing, one in c["many"]["things"].items():
        if not one.get("parts"):
            continue
        for d in episodes(one, thing):
            rows, events = ([json.loads(x) for x in (d / f).read_text(encoding="utf-8").splitlines()] for f in ("synced.jsonl", "events.jsonl"))
            for name, got in ((k, v) for k, v in parts(rows, events).items() if k in one["parts"]):
                lines.append({"episode": d.name, "thing": thing, "step": name, "task": one["parts"][name], "from": got[0]["i"], "to": got[-1]["i"],
                              "seconds": round(got[-1]["t"] - got[0]["t"], 1)})
                n[one["parts"][name]] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    print(f"{out}\n" + "\n".join(f"  {t}: {k}회" for t, k in n.items()))
    return 0


def moving_rows(rows: list, c: dict) -> list:
    """멈춘 구간을 idle_keep장으로 줄인 뒤 남는 줄. 마지막 줄은 항상 남긴다."""
    keep, idle = [], 0
    for a, b in zip(rows, rows[1:]):
        still = (np.abs(np.subtract(b["joint"], a["joint"])).max() < c["idle_deg"] and abs(b["width"] - a["width"]) < c["idle_width_mm"]
                 and a["grip_cmd"] == b["grip_cmd"])
        idle = idle + 1 if still else 0
        if idle <= c["idle_keep"]:
            keep.append(a)
    return keep + [rows[-1]]


def vectors(rows: list, c: dict) -> tuple:
    """(상태, 답). 답은 다음 줄의 관절과 그리퍼 명령이고, 마지막 줄의 답은 그 자리에 있기."""
    s = np.array([[*r["joint"], min(r["width"] / c["width_max_mm"], 1.0)] for r in rows], np.float32)
    nxt = rows[1:] + rows[-1:]
    return s, np.array([[*r["joint"], float(r["grip_cmd"] != "close")] for r in nxt], np.float32)


def place_of(meta: dict, step: str, c: dict) -> list:
    """그 단계에서 갈 물건의 자리 [x, y, 윗면 높이] (m). 로봇에서처럼 홈에서 잰 것을 쓴다. 붓기의 뒤 단계는 컵 자리다. 휴지는 갑 가운데와 정해 둔 높이."""
    cup = step in ("carry", "tilt", "upright", "pour")
    xy, top = (meta["cup_xy"], meta["cup_top_z"]) if cup else (meta.get("home_xy") or meta["xy"], meta.get("top_z") or c["many"]["tissue_z"] * 1000)
    return [xy[0] / 1000, xy[1] / 1000, top / 1000]


def with_place(state, at) -> np.ndarray:
    """상태 7개 뒤에 손끝에서 물건까지 (x, y, z) [m]를 붙인다. at: 자리 하나 또는 줄마다 하나."""
    from bedside_core.safety.joint_path import toward
    return np.array([[*s, *toward(np.radians(s[:6]), a, _links())] for s, a in zip(state, np.broadcast_to(at, (len(state), 3)))], np.float32)


def tissue_at(d: Path, tissue_z: float, use: bool = True) -> dict:
    """휴지 녹화 한 회: {사진 번호: 그때 로봇이 알고 있을 자리 [x, y, z]}. 갑 위에서 휴지 끝을 재기 전에는 갑 가운데, 잰 뒤에는 마지막으로 잰 휴지 끝 (act_run.py와 같다).
    닫은 뒤에는 다시 재지 않는다. use가 거짓이면 늘 갑 가운데."""
    import cv2
    for p in (ROOT / "ros2_ws/src/bedside_robot", ROOT / "tools/act"):
        sys.path.insert(0, str(p)) if str(p) not in sys.path else None
    from bedside_core.config import config_path, load_config
    from bedside_robot import tissue
    from real_trial import measure_box
    cfg, m = load_config(config_path(ROOT, "act.yaml")), _meta(d)
    hand, tcp = np.load(ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy"), load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    rows, files = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()], sorted((d / "depth").glob("*.png"))
    k = m["camera_K"]
    k, unit = (k[0][0], k[1][1], k[0][2], k[1][2]), m.get("depth_unit_mm", 1) / 1000
    look = lambda r: (cv2.imread(str(files[r["i"]]), -1) * unit, k, np.radians(r["joint"]), hand, tcp, cfg)  # noqa: E731
    if m.get("others") is not None:
        mid = np.array(m["xy"]) / 1000
    else:                                                  # 2026-12-23 녹화의 xy는 갑 가운데가 아니라 집은 자리다. 홈 사진으로 갑을 잰다
        mid = next((got[0].mean(0) for r in rows[:30] if (got := measure_box(*look(r)))), None)
        if mid is None:
            raise SystemExit(f"{d}: 홈 사진에서 갑을 재지 못했습니다")
    at, out, shut = [float(mid[0]), float(mid[1]), tissue_z], {}, False
    for r in rows:
        shut = shut or r["grip_cmd"] == "close"
        at = (None if shut or not use else tissue.tip(*look(r), mid)) or at
        out[r["i"]] = [round(float(v), 4) for v in at]
    return out


def tips(c: dict) -> int:
    """휴지 녹화마다 tissue_at을 미리 재서 many.tips에 적는다. scipy가 있는 환경에서 한 번 돌리고, 학습용으로 바꿀 때(--many)는 읽기만 한다."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    m = c["many"]
    ds = [d for thing, one in m["things"].items() if thing.startswith("tissue") for d in episodes(one, thing)]
    with ProcessPoolExecutor(4) as ex:
        got = dict(zip(map(str, ds), ex.map(partial(tissue_at, tissue_z=m["tissue_z"], use=m.get("tip", False)), ds)))
    (ROOT / m["tips"]).write_text(json.dumps(got), encoding="utf-8")
    print(f"{ROOT / m['tips']}: {len(got)}회")
    return 0


def _frame(q):
    from bedside_core.safety.joint_path import frame
    return frame(q, _links())


def _links():
    global _LINKS
    if _LINKS is None:
        from bedside_core.config import config_path, load_config
        _LINKS = load_config(config_path(ROOT, "act.yaml"))["limits"]["links"]
    return _LINKS


_LINKS = None
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))


def episodes(c: dict, thing: str = "") -> list:
    """쓸 수 있는 녹화 폴더들. thing을 주면 meta에 다른 물건이라고 적힌 회는 뺀다."""
    eps = [d for d in usable(ROOT / c["raw"]) if d.name >= c["since"]]
    want = c.get("object", thing)                      # 폴더 이름과 녹화에 적힌 이름이 다를 때 (pour_many에는 pour라고 적혀 있다)
    return [d for d in eps if _meta(d).get("object", want) == want] if thing else eps


def _meta(d: Path) -> dict:
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def gather(c: dict, synthetic: bool = False) -> tuple:
    """many.things의 녹화를 모은다: ([(물건, 폴더, 할 일 글)], 확인용 번호들, 뺀 물건과 이유). 확인용은 물건마다 따로 고르게 뽑는다."""
    out, val, skipped = [], [], []
    for thing, one in c["many"]["things"].items():
        eps = episodes(one, thing) if (ROOT / one["raw"]).is_dir() else []
        if len(eps) < c["many"]["least"]:
            skipped.append(f"{thing}: 쓸 수 있는 녹화 {len(eps)}회 (적어도 {c['many']['least']}회)")
            continue
        for d in eps:
            if _meta(d).get("synthetic") and not synthetic:
                raise SystemExit(f"{d}: 만들어 낸 그림입니다 (fake_episodes.py). 로봇에 쓸 모델에 섞지 않습니다")
            said = _meta(d).get("task")
            if said and said != one["task"]:
                raise SystemExit(f"{d}: 녹화에 적힌 할 일 글이 설정과 다릅니다 ({said!r} / {one['task']!r})")
        val += [len(out) + i for i in held_out(eps, c)]
        out += [(thing, d, one["task"]) for d in eps]
    return out, val, skipped


def held_out(eps: list, c: dict) -> list:
    """확인용으로 남길 회 번호. 로봇에서 가까운 순으로 세워 고르게 뽑는다."""
    xy = [json.loads((d / "meta.json").read_text(encoding="utf-8"))["xy"] for d in eps]
    order = sorted(range(len(eps)), key=lambda i: float(np.hypot(*xy[i])))
    return sorted(order[c["val_every"] // 2::c["val_every"]])


def main(many: bool = False, synthetic: bool = False) -> int:
    import cv2
    from lerobot.datasets import LeRobotDataset
    c, out = settings(), None
    out = ROOT / (c["many"]["out"] if many else c["out"])
    if out.exists():
        print(f"이미 있습니다: {out}\n다시 만들려면 이 폴더를 다른 이름으로 옮기세요")
        return 1
    if many:
        eps, val, skipped = gather(c, synthetic)
        print("\n".join(["뺀 물건 " + x for x in skipped] or ["뺀 물건 없음"]), flush=True)
        if not eps:
            print("쓸 수 있는 녹화가 없습니다")
            return 1
    else:
        eps = [("", d, c["task"]) for d in episodes(c)]
        val = held_out([d for _, d, _ in eps], c)
    eps, val = split_up(eps, val, c)
    w, h = c["image_wh"]
    vec, place = {"dtype": "float32", "shape": (7,)}, many and c["many"].get("place", False)
    spots = ROOT / c["many"]["spots"] if many and c["many"].get("spots") else None      # RF-DETR 표시 사진 (spotlight.py)
    ds = LeRobotDataset.create(repo_id="local/many" if many else "local/tissue", root=out, fps=c["fps"], robot_type="m0609_rg2", use_videos=False, image_writer_threads=4, features={
        "observation.images.wrist": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        **({"observation.images.spot": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"]}} if spots else {}),
        "observation.state": {"dtype": "float32", "shape": (10 if place else 7,), "names": [*NAMES, "width", *(["to_x", "to_y", "to_z"] if place else [])]},
        "action": {**vec, "names": [*NAMES, "open"]}})
    src, n0 = [], 0
    tip = json.loads((ROOT / c["many"]["tips"]).read_text(encoding="utf-8")) if place else {}      # 먼저 convert.py --tips
    for thing, d, task, part in eps:
        rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
        files, n0 = sorted((d / "frames").glob("*.jpg")), n0 + len(rows)
        img = {r["i"]: f for r, f in zip(rows, files)}
        if part:
            rows = parts(rows, [json.loads(x) for x in (d / "events.jsonl").read_text(encoding="utf-8").splitlines()])[part]
        rows = moving_rows(rows, c)
        state, act = vectors(rows, c)
        at = place_of(_meta(d), part, c) if place else None
        if place and thing.startswith("tissue"):
            at = [tip[str(d)][str(r["i"])] for r in rows]
        state = with_place(state, at) if place else state
        for r, s, a in zip(rows, state, act):
            im = cv2.cvtColor(cv2.resize(cv2.imread(str(img[r["i"]])), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            two = {"observation.images.spot": cv2.cvtColor(cv2.imread(str(spots / thing / d.name / f"{r['i']:06d}.png"), 0), cv2.COLOR_GRAY2RGB)} if spots else {}
            ds.add_frame({"observation.images.wrist": im, **two, "observation.state": s, "action": a, "task": task})
        ds.save_episode()
        src.append({"name": d.name, "frames": [r["i"] for r in rows], **({"thing": thing, "raw": os.path.relpath(d.parent, ROOT), "task": task} if many else {}), **({"at": at} if place else {})})
        print(f"{len(src)}/{len(eps)} {thing} {d.name} {len(rows)}장", flush=True)
    ds.finalize()
    (out / "split.json").write_text(json.dumps({"train": [i for i in range(len(eps)) if i not in val], "val": val, "source": src}), encoding="utf-8")
    print(f"끝: {len(eps)}회, 그림 {n0} → {ds.num_frames}장, 확인용 {val}")
    if many:
        n = {t: sum(len(x["frames"]) for x in src if x["thing"] == t) for t in dict.fromkeys(x["thing"] for x in src)}
        print("물건마다 배울 그림: " + ", ".join(f"{t} {k}장" for t, k in n.items()))
        if max(n.values()) > 3 * min(n.values()):
            print("주의: 물건끼리 그림 수가 3배 넘게 다릅니다. 적은 물건을 덜 배웁니다")
    return 0


if __name__ == "__main__":
    if "--tips" in sys.argv:
        sys.exit(tips(settings()))
    if "--steps" in sys.argv:
        sys.exit(steps(settings()))
    sys.exit(main("--many" in sys.argv, "--allow-synthetic" in sys.argv))
