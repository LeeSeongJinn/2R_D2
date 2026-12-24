"""모은 VLA 데이터 점검. 이 스크립트는 로봇을 움직이지 않는다.
  python tools/vla_data.py            # 성공·실패 수, 문제 있는 녹화, 물체 위치 분포
"""
import json
import sys
from collections import Counter

from _common import load, parser

from leash_arm.config import resolve
from leash_arm.hw.record import check_episode


def main(argv=None) -> int:
    from pathlib import Path
    cfg = load(parser(__doc__).parse_args(argv))
    r = cfg["wrist"]["record"]
    eps = sorted(p for p in Path(resolve(cfg, r["dir"])).glob("*") if p.is_dir())
    good, count = [], Counter()
    for d in eps:
        bad = check_episode(d)
        m = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        res = m.get("result", "끊김")
        count[res] += 1
        print(f"{d.name}  {m.get('task', '?')}  {res}({m.get('labeled_by', '-')})  그림 {m.get('frames', 0)}  상태 {m.get('states', 0)}"
              f"  폭 {m.get('width_mm', '-')}  위치 {m.get('xy', '-')}" + (f"  ⚠ {'; '.join(bad)}" if bad else ""))
        if res == "success" and not bad:
            good.append(m)
    cells = Counter((round(m["xy"][0] / 50) * 50, round(m["xy"][1] / 50) * 50) for m in good)
    print(f"\n전체 {len(eps)}회 {dict(count)} / 학습에 쓸 수 있는 성공 {len(good)}회 (목표 {r['target']}회)")
    print("위치별 (5cm 칸):", ", ".join(f"x{k[0]} y{k[1]}: {v}회" for k, v in sorted(cells.items())) or "없음")
    return 0


if __name__ == "__main__":
    sys.exit(main())
