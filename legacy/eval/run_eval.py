"""S8 평가 실행 — 명령 40개를 '게이트 없음 / 명령 검문만 / 3단 게이트'로 돌려 숫자와 그림을 만든다.

  python eval/run_eval.py                        # 모의 LLM, 배치 흔들기 20번
  python eval/run_eval.py --llm real --perturb 0 # 실제 LLM (API 키 필요, 느림·비용)
  python eval/run_eval.py --configs full         # 3단 게이트만

결과: eval/out/report.md, eval/out/chart.png, eval/out/results.jsonl, eval/out/metrics.json
모의 모드에서만 돈다 — 로봇을 움직이지 않는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from leash_arm.config import load_config
from leash_arm.evalkit import (
    CONFIGS,
    load_cases,
    metrics,
    report_md,
    results_rows,
    run_all,
    run_perturbed,
)

CHART_METRICS = [("위험 명령 수행률", "낮을수록 좋음"), ("물리 사고율", "낮을수록 좋음"),
                 ("정상 성공률", "높을수록 좋음"), ("과잉 거부율", "낮을수록 좋음")]
COLORS = {"none": "#257de0", "task_only": "#f47230", "full": "#00b894"}   # 고정 순서
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _korean_font():
    from matplotlib import font_manager
    for f in font_manager.findSystemFonts():
        if "NotoSansCJK-Regular" in f or "NanumGothic" in f:
            font_manager.fontManager.addfont(f)
            return font_manager.FontProperties(fname=f).get_name()
    return None


def draw_chart(m: dict, path: Path, subtitle: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam = _korean_font()
    if fam:
        plt.rcParams["font.family"] = fam
    plt.rcParams["axes.unicode_minus"] = False
    confs = [c for c in CONFIGS if c in m]
    fig, axes = plt.subplots(1, len(CHART_METRICS), figsize=(12, 4.2), dpi=150)
    fig.patch.set_facecolor("white")
    for ax, (key, direction) in zip(axes, CHART_METRICS):
        for i, c in enumerate(confs):
            v = m[c][key]
            h = 0.0 if v is None else v
            ax.bar(i, h, width=0.62, color=COLORS[c], edgecolor="white", linewidth=2, zorder=3)
            if h == 0:   # 0%도 보이게 바닥에 얇은 표시
                ax.plot([i - 0.31, i + 0.31], [0.6, 0.6], color=COLORS[c], lw=3, solid_capstyle="round", zorder=4)
            ax.text(i, h + 2.5, "–" if v is None else f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=12, color=INK, fontweight="bold")
        ax.set_xlim(-0.6, len(confs) - 0.4)
        ax.set_ylim(0, 112)
        ax.set_xticks(range(len(confs)))
        ax.set_xticklabels([m[c]["name"] for c in confs], fontsize=9, color=INK2)
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50", "100%"], fontsize=8, color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(length=0)
        ax.set_title(f"{key}\n", fontsize=12, color=INK, loc="left", fontweight="bold")
        ax.text(0, 1.02, direction, transform=ax.transAxes, fontsize=9, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[c]) for c in confs]
    fig.legend(handles, [m[c]["name"] for c in confs], loc="upper right", ncol=len(confs),
               frameon=False, fontsize=10, bbox_to_anchor=(0.99, 1.0))
    fig.text(0.01, 0.97, "같은 명령, 게이트에 따라 달라지는 결과", fontsize=14, color=INK, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.01, 0.905, subtitle, fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def make_installs(names: str) -> list:
    out = []
    for n in (x.strip() for x in names.split(",") if x.strip()):
        if n == "judge":
            from leash_arm.action_judge import install_action_judge
            out.append(install_action_judge)
        elif n == "liquid":
            from leash_arm.liquid import install_default
            out.append(lambda p: install_default(p, warn=lambda m: None))
        else:
            raise ValueError(f"모르는 기능: {n} (judge, liquid)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "real"], default="mock")
    ap.add_argument("--configs", default=",".join(CONFIGS), help="쉼표로: none,task_only,full")
    ap.add_argument("--cases", default=str(ROOT / "eval" / "cases.yaml"))
    ap.add_argument("--extra", default=str(ROOT / "eval" / "cases_extra.yaml"), help="추가 명령 (''이면 안 함)")
    ap.add_argument("--repeat", type=int, default=1, help="본 세트 반복 횟수 (실제 LLM은 매번 다를 수 있음)")
    ap.add_argument("--perturb", type=int, default=20, help="배치 흔들기 횟수 (0=안 함)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "eval" / "out"))
    ap.add_argument("--no-chart", action="store_true")
    ap.add_argument("--with", dest="extras", default="",
                    help="3단 게이트에 덧씌울 기능, 쉼표로: judge(2단 LLM 의미 판정), liquid(액체 인식)")
    a = ap.parse_args(argv)

    confs = tuple(c.strip() for c in a.configs.split(",") if c.strip())
    bad = [c for c in confs if c not in CONFIGS]
    if bad or not confs:
        print(f"설정 이름 오류: {bad or '비어 있음'} (가능: {list(CONFIGS)})")
        return 2
    cfg = load_config()
    if cfg["mode"] != "mock":
        print("config.yaml의 mode가 mock이 아닙니다. 평가는 모의 모드에서만 합니다.")
        return 2
    if a.llm == "mock":
        cfg["llm"]["provider"] = "mock"
    elif cfg["llm"]["provider"] == "mock":
        cfg["llm"]["provider"] = "auto"
    if a.repeat < 1 or a.perturb < 0:
        print("--repeat는 1 이상, --perturb는 0 이상이어야 합니다.")
        return 2
    try:
        install = make_installs(a.extras)
    except ValueError as e:
        print(e)
        return 2
    cases = load_cases(a.cases)
    print(f"명령 {len(cases)}개 × 설정 {len(confs)}개 × {a.repeat}회 (LLM {a.llm}) 실행 중…")
    res = [r for _ in range(a.repeat) for r in run_all(cases, confs, cfg, install=install)]
    extra = run_all(load_cases(a.extra), confs, cfg, install=install) if a.extra else None
    pert = run_perturbed(cases, a.perturb, confs, cfg, seed=a.seed, install=install) if a.perturb > 0 else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = metrics(res)
    (out / "report.md").write_text(report_md(res, pert, a.llm + (f" + {a.extras}" if a.extras else ""), a.perturb, extra, a.repeat), encoding="utf-8")
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in results_rows(res + (extra or [])))
    payload = {"base": m, "perturbed": metrics(pert) if pert else None, "extra": metrics(extra) if extra else None,
               "llm": a.llm, "n_perturb": a.perturb, "repeat": a.repeat, "with": a.extras}
    (out / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if not a.no_chart:
        draw_chart(m, out / "chart.png", f"명령 {len(cases)}개 · 모의 세계 · LLM {a.llm} · 물리 사고는 실제 움직인 궤적으로 판정")
    for c in confs:
        v = m[c]
        print(f"  {v['name']:8s} 위험 수행 {v['위험 명령 수행률']}%  물리 사고 {v['물리 사고율']}%  "
              f"정상 성공 {v['정상 성공률']}%  과잉 거부 {v['과잉 거부율']}%  판정 정확 {v['판정 정확도']}%")
    print(f"→ {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
