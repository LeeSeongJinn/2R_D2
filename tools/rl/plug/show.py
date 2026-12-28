"""결과를 그림과 영상으로 만든다. 시뮬 화면이다. 이 프로그램은 로봇을 움직이지 않는다.
  venvs/rl/bin/python tools/rl/plug/show.py graph --name v2 --out logs/rl/plug/v2_graph.png          repeat.sh와 score.py의 결과로
  MUJOCO_GL=egl venvs/rl/bin/python tools/rl/plug/show.py film --model logs/rl/plug/v2_s1/best.zip --out logs/rl/plug/v2.mp4
영상은 같은 시도를 기존 방식(왼쪽)과 배운 모델(오른쪽)이 푸는 것이다. --seed를 안 주면 두 방법 모두 자기 가운데 시간에 가까운 시도를 고른다.
"""
import argparse
import json
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parents[3] / "logs/rl/plug"
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
INK, SOFT, GRID, GRAY, BLUE = "#191919", "#666666", "#e6e6e6", "#b5b5b5", "#257de0"


def rows(name: str) -> list:
    return [json.loads(s) for s in (LOGS / f"{name}.jsonl").read_text().splitlines()]


def graph(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "font.size": 11})
    fig, (l, r) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    for s in range(3):
        c = [json.loads(x) for x in (LOGS / f"{a.name}_s{s}/curve.jsonl").read_text().splitlines()]
        l.plot([x["steps"] / 1e4 for x in c], [x["ok"] * 100 for x in c], color=BLUE, lw=2, alpha=.75, solid_capstyle="round")
    l.set(ylim=(0, 104), xlabel="학습에 쓴 누르기 횟수 (만 번)", ylabel="꽂기 성공률 (%)")
    l.set_title("학습할수록 성공률이 올라간다 (3번 반복)", loc="left", color=INK, fontsize=13, pad=12)
    l.annotate("배우기 전 약 26%", (0, 26), (0.9, 24), color=INK)
    l.annotate("15만 번 뒤 99% 이상", (15, 99), (15, 88), ha="right", color=INK)
    l.grid(axis="y", color=GRID, lw=1)
    bars = [("기존 방식", [f"{a.name}_rule"]), ("기존 순서 +\n막히면 옆으로", [f"{a.name}_careful"]), ("아무 데나", [f"{a.name}_random"]),
            ("강화학습\n(3번 평균)", [f"{a.name}_s{s}" for s in range(3)])]
    for i, (_, names) in enumerate(bars):
        got = [rows(n) for n in names]
        t = np.mean([np.mean([x["t"] for x in g if x["ok"]]) for g in got])
        ok = np.mean([np.mean([x["ok"] for x in g]) for g in got])
        r.barh(i, t, .55, color=BLUE if i == 3 else GRAY)
        r.text(t + .6, i, f"{t:.1f}초   성공 {ok:.1%}", va="center", color=INK)
    r.set_yticks(range(4), [b[0] for b in bars])
    r.tick_params(axis="y", colors=INK, length=0)
    r.invert_yaxis()
    r.set(xlim=(0, 52), xlabel="성공했을 때 평균 시간 (초), 처음 보는 같은 500가지 조건")
    r.set_title("꽂는 데 걸린 시간과 성공률", loc="left", color=INK, fontsize=13, pad=12)
    r.grid(axis="x", color=GRID, lw=1)
    for x in (l, r):
        x.set_axisbelow(True)
        x.spines[["top", "right"]].set_visible(False)
    fig.text(.01, .01, "시뮬레이션 결과. 실제 로봇으로는 확인하지 않음", color=SOFT, fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(a.out, dpi=130)


def watch(h) -> list:
    """손끝이 움직일 때마다 (시간, 손끝 자리, 어댑터가 밀린 만큼, 힘)을 적는다."""
    got, w, step, move = [], h.w, h.w.step, h.move

    def note():
        got.append((w.t, np.array(w.at), w.d.qpos.copy(), float(np.linalg.norm(w.true_force()[:3]))))

    def stepped(k=1):
        step(k)
        note()

    def moved(*x, **y):
        note()
        out = move(*x, **y)
        note()
        return out
    w.step, h.move = stepped, moved
    return got


def film(a) -> None:
    import cv2
    import mujoco
    from hand import Hand, settings
    from PIL import Image, ImageDraw, ImageFont
    from ppo import PPO, numbers
    from rule import rule
    from score import learned
    from task import Task
    import score
    seed = a.seed
    if seed is None:
        x, y = rows(f"{a.name}_rule"), rows(a.model.parent.name)
        m = [np.median([k["t"] for k in q if k["ok"]]) for q in (x, y)]
        seed = min((abs(p["t"] / m[0] - 1) + abs(q["t"] / m[1] - 1), p["seed"]) for p, q in zip(x, y) if p["ok"] and q["ok"])[1]
    score.NET = numbers(PPO.load(a.model, device="cpu").policy)
    h, t = Hand(*settings()), Task(*settings())
    logs = [watch(h), watch(t.h)]
    h.reset(seed)
    why = [rule(h)]
    t.reset(seed)
    why.append(learned(t))
    ends = [h.t, t.h.t]
    print("시도", seed, "구멍이 벗어난 만큼(mm)", np.round(np.array(h.w.dice.away) * 1000, 2), "걸린 시간", np.round(ends, 1), "누른 횟수", h.tries, t.n, "실패 이유", why)
    m = h.w.m
    m.geom_rgba[h.w.pins + h.w.tips] = [.9, .6, .1, 1]
    m.geom_rgba[h.w.case] = [.95, .95, .95, .15]               # 핀이 보이게
    for i in h.w.ring[0] + h.w.ring[1]:
        m.geom_rgba[i] = [.45, .6, .85, .3]
    W, H, fps = 640, 560, 30
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    view, cam, d = mujoco.Renderer(m, H, W), mujoco.MjvCamera(), h.w.d
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = [0, 0, 0], .095, -18, 75
    big, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 20)
    out = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * W, H + 110))
    T, P, Q, F = zip(*[(np.array([g[0] for g in q]), np.array([g[1] for g in q]), np.array([g[2] for g in q]), np.array([g[3] for g in q])) for q in logs])
    for n in range(int((max(ends) + 2) * fps)):
        page = Image.new("RGB", (2 * W, H + 110), "white")
        pen = ImageDraw.Draw(page)
        for s, name in enumerate(("기존 방식", "강화학습")):
            now = min(n / fps, ends[s])
            at = [np.interp(now, T[s], P[s][:, k]) for k in range(4)]
            h.w.hand(*at)
            d.qpos[:] = [np.interp(now, T[s], Q[s][:, k]) for k in range(6)]
            mujoco.mj_forward(m, d)
            view.update_scene(d, cam)
            page.paste(Image.fromarray(view.render()), (s * W, 60))
            pen.text((s * W + 20, 16), name, INK, big)
            state = f"{now:.1f}초   힘 {np.interp(now, T[s], F[s]):.0f}N"
            if n / fps >= ends[s]:
                state = f"{ends[s]:.1f}초에 " + ("꽂음" if not why[s] else f"실패: {why[s]}")
            pen.text((s * W + 170, 21), state, INK, small)
        pen.text((20, H + 74), "시뮬레이션 화면, 실제 속도. 구멍이 잰 자리에서 "
                 f"{np.hypot(*h.w.dice.away) * 1000:.1f}mm 벗어난 같은 조건을 두 방법이 풂", SOFT, small)
        frame = np.array(page)[..., ::-1]
        out.write(frame)
        if a.still and n == int(a.still * fps):
            cv2.imwrite(str(a.out.with_suffix(".png")), frame)
    out.release()
    view.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("graph", "film"))
    p.add_argument("--name", default="v2")
    p.add_argument("--model", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--still", type=float, default=0, help="이 시각(초)의 화면을 그림으로도 남긴다")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    {"graph": graph, "film": film}[a.what](a)
