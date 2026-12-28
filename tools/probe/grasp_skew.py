"""이 스크립트는 로봇을 움직이지 않는다. 저장된 녹화(meta.json)만 읽는다.

옆으로 잡은 물건(병)을 옆면에 얼마나 비뚤게 잡았는지 녹화마다 본다 (2026-12-28 사용자: 실물에서 대각선 병을 그대로 잡을 때가 있다).
비뚤기 = 손이 들어간 방향과 가장 가까운 옆면에 똑바른 방향의 차이. side_pick.ways와 같은 계산:
  ((잰 병 각도 - 로봇에서 본 방향 - 들어간 각도) + 45) mod 90 - 45 (도)
- 0도 근처: 옆면에 똑바로 잡음
- 5~25도: 일부러 비뚤게 잡음 (side.skew). 그 각도로는 똑바로 들어갈 길이 없었다
- 25도 넘게: 잰 병 각도가 틀렸을 가능성 (네모라 45도 근처에서 잘못 잴 수 있다). 사진으로 확인

    python tools/probe/grasp_skew.py                 # data/vla/bottle 아래 전부
    python tools/probe/grasp_skew.py --dir data/vla/bottle --csv /tmp/skew.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def skew(angle_deg: float, xy_mm, turn_deg: float) -> float:
    side = angle_deg - math.degrees(math.atan2(xy_mm[1], xy_mm[0])) - turn_deg
    return (side + 45.0) % 90.0 - 45.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "data/vla/bottle"))
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    rows = []
    for m in sorted(Path(a.dir).glob("*/meta.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        if d.get("angle") is None or d.get("turn") is None or not d.get("xy"):
            continue
        s = skew(float(d["angle"]), d["xy"], float(d["turn"]))
        moved = math.dist(d["xy"], d["home_xy"]) if d.get("home_xy") else None
        rows.append({"episode": m.parent.name, "angle": d["angle"], "turn": d["turn"], "skew": round(s, 1), "xy": d["xy"],
                     "near_mm": None if moved is None else round(moved, 1), "outcome": d.get("outcome", d.get("result", "")), "width_mm": d.get("width_mm"), "why": d.get("why", "")})
    if not rows:
        print(f"녹화가 없어요: {a.dir}")
        return 1
    print(f"{'녹화':<22}{'병 각도':>8}{'들어감':>8}{'비뚤기':>8}{'다시 잰 차이':>12}  결과")
    for r in rows:
        tag = "" if abs(r["skew"]) < 5 else (" ← 일부러 비뚤게" if abs(r["skew"]) <= 25.5 else " ← 각도를 잘못 잰 듯 (사진 확인)")
        print(f"{r['episode']:<22}{r['angle']:>8.1f}{r['turn']:>8.1f}{r['skew']:>8.1f}{'' if r['near_mm'] is None else r['near_mm']:>12}  {r['outcome']} {r['why'] or ''}{tag}")
    n = len(rows)
    straight = sum(abs(r["skew"]) < 5 for r in rows)
    meant = sum(5 <= abs(r["skew"]) <= 25.5 for r in rows)
    print(f"\n{n}개: 똑바로 {straight}, 일부러 비뚤게 {meant}, 25도 넘게 {n - straight - meant}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
