"""액체 인식 기준값 확인 (카메라 날) — 빈 컵과 물 컵을 번갈아 두고 깊이 측정값과 판정을 본다. 로봇은 움직이지 않는다.

  python tools/probe/liquid_probe.py --cup red_cup_0          # 실제 카메라. 안내에 따라 빈 컵 → 물 컵
  python tools/probe/liquid_probe.py --dry-run                # 모의 (흐름만)

빈 컵은 모두 '빈 컵', 물 컵은 모두 '액체'가 나와야 한다. 섞여 나오면 config/liquid.yaml의
depth.bottom_mm / min_level_mm / min_ratio를 출력된 높이를 보고 조정한다.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import load, parser

from leash_arm.hw.io import ConsoleIO, ScriptIO
from leash_arm.liquid import EMPTY, LIQ, load_liquid_config


def separation(samples: list) -> dict:
    """samples: [(정답 'liquid'|'empty', 판정, 정보)] → 맞힌 수와 높이 범위."""
    out = {}
    for truth in (EMPTY, LIQ):
        s = [x for x in samples if x[0] == truth]
        levels = [x[2].get("level_mm") for x in s if x[2].get("level_mm") is not None]
        out[truth] = {"n": len(s), "correct": sum(1 for x in s if x[1] == truth),
                      "unknown": sum(1 for x in s if x[1] is None),
                      "surface_ratio": [x[2].get("surface_ratio") for x in s],
                      "level_mm": [min(levels), max(levels)] if levels else None}
    out["ok"] = all(out[t]["n"] > 0 and out[t]["correct"] == out[t]["n"] for t in (EMPTY, LIQ))
    return out


def measure(per, sensor, cup_id: str, n: int) -> list:
    res = []
    for _ in range(n):
        scene = per.sense()
        o = scene.get(cup_id)
        if o is None:
            res.append((None, {"n": 0, "why": "컵이 안 보임"}))
            continue
        votes = sensor.observe(scene).get(cup_id, {})
        res.append((votes.get("depth"), getattr(sensor, "last_debug", {}).get(cup_id, {})))
    return res


def main(argv=None, io=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--cup", default="red_cup_0")
    ap.add_argument("--frames", type=int, default=10)
    a = ap.parse_args(argv)
    cfg = load(a)
    lc = load_liquid_config()
    io = io or (ScriptIO([]) if a.dry_run else ConsoleIO())
    if cfg["mode"] == "mock":
        from leash_arm.liquid import MockLiquidSensor, pour
        from leash_arm.perception import MockPerception
        from leash_arm.world import MockWorld
        w = MockWorld(cfg)
        per, sensor_used = MockPerception(w), MockLiquidSensor(cfg, lc, w)
        steps = [(EMPTY, lambda: None), (LIQ, lambda: pour(w, a.cup))]
    else:
        from leash_arm.liquid import make_real_sensor
        from leash_arm.perception import RealPerception

        class P:
            pass
        per = RealPerception(cfg)
        holder = P()
        holder.per, holder.cfg = per, cfg
        sensor_used = make_real_sensor(holder, lc)
        if sensor_used is None:
            io.say("카메라·캘리브레이션을 쓸 수 없습니다")
            return 2
        steps = [(EMPTY, lambda: io.ask(f"{a.cup} 자리에 '빈 컵'을 두고 Enter")),
                 (LIQ, lambda: io.ask("같은 컵에 물을 반쯤 붓고 Enter"))]
    samples = []
    for truth, prep in steps:
        prep()
        for vote, info in measure(per, sensor_used, a.cup, a.frames):
            samples.append((truth, vote, info))
            io.say(f"  [{'빈 컵' if truth == EMPTY else '물 컵'}] 판정 {vote or '모름'}  점 {info.get('n')}개, "
                   f"수면 비율 {info.get('surface_ratio')}, 바닥 비율 {info.get('bottom_ratio')}, 높이 {info.get('level_mm')}mm")
    rep = separation(samples)
    for t, name in ((EMPTY, "빈 컵"), (LIQ, "물 컵")):
        r = rep[t]
        io.say(f"{name}: {r['correct']}/{r['n']} 맞힘 (모름 {r['unknown']}), 수면 높이 범위 {r['level_mm']}")
    io.say("✅ 기준값이 빈 컵과 물 컵을 가릅니다" if rep["ok"] else
           "❌ 섞여 나옵니다 → config/liquid.yaml depth.min_level_mm·min_ratio 조정 후 다시")
    if isinstance(io, ScriptIO):
        print(io.text)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
