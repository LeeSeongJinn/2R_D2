"""배운 SmolVLA를 물건마다 채점한다: 배우지 않은 회의 사진을 보여 주고 답을 잰다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/smolvla/bin/python tools/act/score_things.py --out logs/many_v1.json <pretrained_model 폴더>

모델이 맡는 것은 물건 가까이 가는 길까지라 (vla_side.py), 그 구간만 본다. 실제 성공률이 아니다. 확인용이 몇 회뿐이라 작은 차이는 뜻이 없다.
  길      로봇이 실제로 받아들일 길의 비율 (관절 범위, 높이, 튐. 그 물건의 한계값으로)
  보임    길이 끝난 자리에서 물건이 카메라 안에 있는 비율. 안 보이면 다시 재지 못해 잡지 않는다
  벗어남  길이 끝난 자리가 시연의 길에서 떨어진 거리 mm
  1초·5초 관절 오차 도      일찍닫음  멀리서 닫으려 한 비율
  붓기는 병 집기(pour:grasp)와 든 병을 컵 옆으로 옮기기(pour:pour, vla_pour.carry)로 나눠 잰다. 옮기기의 보임은 없고, 벗어남은 기울이기 시작한 자리까지의 길에서 잰다
  끝자리  모델이 기울이기 시작하려 한 자리가 시연에서 기울이기 시작한 자리와 떨어진 거리 mm (pour:pour만)
  다른말  다른 물건의 할 일 글을 주면 2초 뒤 손끝이 달라지는 거리 mm. 0에 가까우면 글을 안 보고 사진만 본다
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_perception"))
import compare  # noqa: E402
from compare import episode, mm, tips  # noqa: E402
from convert import ROOT, settings  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path as jp  # noqa: E402
from bedside_robot import side_pick, top_pick  # noqa: E402
from bedside_robot.act_run import Halt  # noqa: E402
from bedside_robot.pour import lean  # noqa: E402
from bedside_robot.vla_pour import carry  # noqa: E402
from bedside_robot.vla_side import approach  # noqa: E402

K, EDGE = (603.0, 603.0, 423.0, 247.0), 40          # 848x480 컬러의 (fx, fy, cx, cy). 가운데점이 가장자리에서 이만큼 안에 있어야 다시 잴 수 있다고 본다


def spot_of(meta: dict, thing: dict) -> side_pick.Spot:
    x, y, top = meta["xy"][0] / 1000, meta["xy"][1] / 1000, meta["top_z"] / 1000
    table = top - thing["height"] if "height" in thing else -0.005
    z = top_pick.grasp_z(table, top, thing) if top_pick.from_top(thing) else side_pick.grip_z(table, top, thing)
    return side_pick.Spot(x, y, z, np.radians(meta["angle"]), top, table)


def seen(q, spot, links, hand, tcp) -> bool:
    t = sp.camera_pose(q, links, hand, tcp)
    p = t[:3, :3].T @ (np.array([spot.x, spot.y, (spot.top + spot.table) / 2]) - t[:3, 3])
    if p[2] <= 0:
        return False
    u, v = K[0] * p[0] / p[2] + K[2], K[1] * p[1] / p[2] + K[3]
    return EDGE <= u <= 848 - EDGE and EDGE <= v <= 480 - EDGE


def score(net, c: dict, sp_: dict, which: list, cfg: dict, thing: dict, others: list, every: int = 8) -> dict:
    """net(그림, 상태, 할 일 글) → [50, 7] (도, 1 = 열기)."""
    links, limits = cfg["limits"]["links"], cfg["limits"]
    hand = np.load(ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy")
    tcp = load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    r, n, ok, early, looks, why = {k: [] for k in ("off", "j1", "j5", "word")}, 0, 0, 0, [], {}
    for e in which:
        d, state, act, photo = episode(c, sp_, e)
        spot, true = spot_of(json.loads((d / "meta.json").read_text(encoding="utf-8")), thing), tips(act)
        near = np.flatnonzero((true[:, 2] < cfg["side"]["split_z"]) | (np.linalg.norm(true - [spot.x, spot.y, spot.z], axis=1) < cfg["side"]["look"]))
        end = int(near[0]) if len(near) else len(act)
        for i in range(0, max(1, end - 3), every):
            im, q = photo(i), np.radians(state[i][:6]).astype(float)
            a = net(im, state[i], thing["task"])
            m = min(len(a), len(act) - i)
            err = np.abs(a[:m, :6] - act[i:i + m, :6]).max(1)
            r["j1"].append(err[min(9, m - 1)])
            r["j5"].append(err[-1])
            for o in others:
                r["word"].append(np.linalg.norm(tips(net(im, state[i], o)[19:20]) - tips(a[19:20])) * 1000)
            n += 1
            try:
                pts, there = approach(np.radians(a[:, :6]), a[:, 6], q, spot, cfg)
            except side_pick.Miss:
                early += 1
                continue
            if not pts:
                if there and end - i <= 10:                            # 시연도 1초 안에 여기서 끝났다
                    ok += 1
                else:
                    why["너무 일찍 멈춤"] = why.get("너무 일찍 멈춤", 0) + 1
                continue
            bad = jp.check(q, pts, limits) or jp.check(q, jp.even(q, pts, limits, cfg["speed"]), limits)
            ok += not bad
            if bad:
                key = bad.split(" (")[0]
                why[key] = why.get(key, 0) + 1
                continue
            last = tips(np.degrees([pts[-1]]))[0]
            r["off"].append(np.linalg.norm(true[i:] - last, axis=1).min() * 1000)
            looks.append(seen(pts[-1], spot, links, hand, tcp))
    share = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {"scenes": n, "path_ok": share(ok, n), "seen": share(sum(looks), len(looks)), "early_close": share(early, n), **{k: mm(v) for k, v in r.items()}, "why": why}


def tilt_from(act, axis, links) -> int:
    """시연에서 병을 기울이기 시작한 장면. 2도 넘게 기운 첫 장면의 바로 앞."""
    a = np.array([lean(np.radians(q[:6]), axis, links) for q in act])
    tips_at = np.flatnonzero(a > a[0] + np.radians(2.0))
    return max(1, int(tips_at[0]) - 1) if len(tips_at) else len(act) - 1      # carry 단계는 기울이기 바로 앞에서 끝난다


def score_carry(net, c: dict, sp_: dict, which: list, cfg: dict, task: str, others: list, every: int = 8) -> dict:
    """든 병을 컵 옆까지 옮기는 구간. 병의 위쪽은 들어 올린 장면에서 곧게 서 있다고 보고 정한다."""
    from types import SimpleNamespace
    limits, links = cfg["limits"], cfg["limits"]["links"]
    r, n, ok, opened, why = {k: [] for k in ("off", "end", "j1", "j5", "word")}, 0, 0, 0, {}
    for e in which:
        d, state, act, photo = episode(c, sp_, e)
        axis = jp.frame(np.radians(state[0][:6]).astype(float), links)[1].T @ np.array([0.0, 0.0, 1.0])
        end = tilt_from(act, axis, links)
        true, p = tips(act), SimpleNamespace(tilt=[np.radians(act[end][:6]).astype(float)])
        for i in range(0, end, every):
            im, q = photo(i), np.radians(state[i][:6]).astype(float)
            a = net(im, state[i], task)
            m = min(len(a), len(act) - i)
            err = np.abs(a[:m, :6] - act[i:i + m, :6]).max(1)
            r["j1"].append(err[min(9, m - 1)])
            r["j5"].append(err[-1])
            for o in others:
                r["word"].append(np.linalg.norm(tips(net(im, state[i], o)[19:20]) - tips(a[19:20])) * 1000)
            n += 1
            try:
                pts, there = carry(np.radians(a[:, :6]), a[:, 6], q, p, axis, cfg)
            except Halt:
                opened += 1
                continue
            bad = (jp.check(q, pts, limits) or jp.check(q, jp.even(q, pts, limits, cfg["speed"]), limits)) if pts else ("" if there else "움직이지 않으려 함")
            ok += not bad
            if bad:
                key = bad.split(" (")[0]
                why[key] = why.get(key, 0) + 1
                continue
            last = tips(np.degrees([pts[-1] if pts else q]))[0]
            r["off"].append(np.linalg.norm(true[i:end + 1] - last, axis=1).min() * 1000)
            if there:
                r["end"].append(np.linalg.norm(true[end] - last) * 1000)
    share = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {"scenes": n, "path_ok": share(ok, n), "seen": None, "early_close": share(opened, n), **{k: mm(v) for k, v in r.items()}, "why": why}


def table(out: dict) -> str:
    t = ["물건       장면  길%    보임%  벗어남mm(가운데/95%)  1초    5초    일찍닫음%  다른말mm"]
    g = lambda d, k: d[k].get("mid", "-")  # noqa: E731
    for name, d in out.items():
        t.append(f"{name:10s} {d['scenes']:4d}  {d['path_ok']}  {d['seen']}  {g(d, 'off')}/{d['off'].get('p95', '-')}  {g(d, 'j1')}  {g(d, 'j5')}  {d['early_close']}  {g(d, 'word')}"
                 + (f"  끝자리 {g(d, 'end')}/최대 {d['end'].get('max', '-')} ({d['end']['n']}번)" if "end" in d else "")
                 + (f"  막힌 이유: {d['why']}" if d["why"] else ""))
    return "\n".join(t)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--every", type=int, default=8)
    a = ap.parse_args()
    from policies import Net
    c = settings()
    sp_ = json.loads((ROOT / c["many"]["out"] / "split.json").read_text(encoding="utf-8"))
    net = Net(a.path, zero=True)                                       # 로봇의 모델 서버와 같이 0에서 시작
    files, tasks, out = [load_config(config_path(ROOT, f)) for f in ("act.yaml", "side.yaml", "top.yaml")], c["many"]["things"], {}
    done = list(dict.fromkeys(s["thing"] for s in sp_["source"]))
    for t in done:
        which = [i for i in sp_["val"] if sp_["source"][i]["thing"] == t]
        if t == "tissue":                                              # 티슈는 예전 자와 같은 자로 재어, 이어 배운 뒤 나빠졌는지 본다
            one = compare.Asked(net, tasks[t]["task"])
            one.way = (1, 0, True)
            out[t] = compare.quality(one, c, sp_, which, files[0])
            continue
        if "parts" in tasks[t]:                                        # 붓기: 뚜껑 연 병 집기와 옮기기
            cfg = top_pick.setup(*files, "bottle_open", moves=False)
            for part, said in tasks[t]["parts"].items():
                mine = [i for i in which if sp_["source"][i]["task"] == said]
                rest = [tasks[o]["task"] for o in done if o != t] + [x for x in tasks[t]["parts"].values() if x != said]
                if part not in ("grasp", "pour", "carry"):
                    print(f"{t}:{part}: 채점하는 자가 아직 없습니다. 건너뜁니다")
                    continue
                if part in ("pour", "carry"):
                    out[f"{t}:{part}"] = score_carry(net, c, sp_, mine, cfg, said, rest, a.every)
                else:
                    out[f"{t}:{part}"] = score(net, c, sp_, mine, cfg, {**cfg["things"]["bottle_open"], "task": said}, rest, a.every)
            continue
        cfg = top_pick.setup(*files, t, moves=False)
        out[t] = score(net, c, sp_, which, cfg, cfg["things"][t], [tasks[o]["task"] for o in done if o != t], a.every)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": str(a.path), "things": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(table({k: v for k, v in out.items() if k != "tissue"}))
    if "tissue" in out:
        print("tissue(예전 자):", json.dumps(out["tissue"], ensure_ascii=False))
    print(f"저장: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
