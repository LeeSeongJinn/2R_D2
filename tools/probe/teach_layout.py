"""직접교시로 물체 위치를 찍어 고정 배치(config/static_layout.yaml)를 만든다.
이 스크립트는 로봇에 이동 명령을 보내지 않는다. 사람이 핸드 가이딩으로 손끝을 대면 Enter 때 위치만 읽는다.
  python tools/probe/teach_layout.py [--dry-run] [--out 경로]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import load, parser, robot_and_gripper  # noqa: E402

from leash_arm.config import resolve  # noqa: E402
from leash_arm.hw.io import ConsoleIO, ScriptIO, yes  # noqa: E402
from leash_arm.hw.static import save_layout  # noqa: E402
from leash_arm.hw.teach import TeachSession  # noqa: E402


def run(cfg, robot, io, out, read=None) -> int:
    read = read or robot.current_xyz
    s = TeachSession(cfg)
    io.say("1) 손끝을 테이블 면에 살짝 대세요.")
    io.ask("대면 Enter")
    z = s.set_table(read())
    io.say(f"   테이블 높이(TCP z) = {z:.1f}mm")
    labels = list(cfg["objects"])
    while True:
        io.say("물체 종류: " + ", ".join(f"{i}:{l}" for i, l in enumerate(labels)))
        ans = io.ask("번호 (끝내려면 q)").strip()
        if ans.lower() == "q":
            break
        if not ans.isdigit() or int(ans) >= len(labels):
            io.say("   번호를 다시 입력하세요")
            continue
        label = labels[int(ans)]
        oc = cfg["objects"][label]
        io.ask(f"   {label}: 윗면 중심에 손끝을 대고 Enter")
        top = read()
        end = tip = None
        if "sharp" in oc["attrs"]:
            io.ask("   날 끝 쪽에 대고 Enter")
            tip = read()
        elif oc["footprint_r"] >= 80 and yes(io.ask("   긴 물체인가요? 한쪽 끝을 찍을까요? (y/n)")):
            io.ask("   한쪽 끝에 대고 Enter")
            end = read()
        try:
            o = s.add(label, top, end=end, tip=tip)
        except ValueError as e:
            io.say(f"   다시: {e}")
            continue
        io.say(f"   → {o.id} 위치 {[round(v) for v in o.pos[:2]]} yaw {o.yaw:.0f}°" + (f" 날 {o.tip_dir}" if o.tip_dir else ""))
    warns = s.check()
    for w in warns:
        io.say(f"⚠ {w}")
    if not s.objects:
        io.say("찍은 물체가 없어 저장하지 않습니다.")
        return 1
    if warns and not yes(io.ask("경고가 있어요. 그래도 저장할까요? (y/n)")):
        return 1
    save_layout(s.scene(), out)
    io.say(f"저장: {out} ({len(s.objects)}개)")
    return 0


def main(argv=None, io=None, read=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = load(a)
    out = a.out or resolve(cfg, cfg["perception"]["static_layout_file"])
    robot, _, world = robot_and_gripper(cfg)
    if a.dry_run and read is None:              # 모의: 데모 배치를 사람이 찍는 것처럼 흉내
        pts = [[300, 0, 0.0]]
        script = [""]
        for i, o in enumerate(world.objects):
            idx = list(cfg["objects"]).index(o.label)
            script += [str(idx), ""]
            pts.append([o.pos[0], o.pos[1], o.height])
            if "sharp" in o.attrs:
                script.append("")
                pts.append([o.pos[0] + 60 * o.tip_dir[0], o.pos[1] + 60 * o.tip_dir[1], o.height])
            elif o.footprint_r >= 80:
                script.append("n")
            _ = i
        script += ["q", "y"]
        it = iter(pts)
        read = lambda: next(it)  # noqa: E731
        io = io or ScriptIO(script)
    rc = run(cfg, robot, io or ConsoleIO(), out, read=read)
    if isinstance(io, ScriptIO):
        print(io.text)
    return rc


if __name__ == "__main__":
    sys.exit(main())
