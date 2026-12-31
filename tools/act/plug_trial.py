"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check, --mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

충전기 꽂기만 한 번 한다: 홈 → 거치대에서 집기 → 멀티탭에 꽂기 → 놓고 홈. 카메라와 말은 쓰지 않는다. 결과는 logs/plug_trials.jsonl에 쌓인다.
먼저 할 것: 멀티탭 플러그를 벽에서 뺀다. 자리 재기(tools/probe/plug_points.py)와 plug_points.py --check, 그 뒤 사람이 top.yaml adapter의 approved를 true로 바꾼다.
(use는 false로 둔다. 그것은 "충전기 줘"에서 꽂기를 켜는 값이다)

  tools/robot/arm_run.sh tools/act/plug_trial.py --check    로봇을 움직이지 않는다: 연결, 자리, 길 검사
  tools/robot/arm_run.sh tools/act/plug_trial.py --hold     거치대에서 집어 들었다가 도로 놓기. 먼저 이것부터
  tools/robot/arm_run.sh tools/act/plug_trial.py --see --hold [--check]   거치대 자리를 재어 두지 않고 카메라로 찾아서 집어 들었다가 도로 놓기 (plug_see.py). 홈에서 한 번, 위에 가서 다시 한 번 잰다.
                                                            멀티탭 자리는 몰라도 된다. 꽂기는 아직 --see로 못 한다. --check를 붙이면 재고 길만 검사한다
  tools/robot/arm_run.sh tools/act/plug_trial.py --press    집어서 가운데 구멍에 덮개에 막힐 때까지 넣고(8N까지) 놓은 뒤, 손가락을 닫고 위에서 눌러 끝까지 넣고 홈으로. 단계마다 묻는다.
                                                            누르기는 plug_push.py --top 그대로 (30 → 35 → 38 → 40N, 하나씩 묻는다). 펜던트에서 멀티탭 둘레의 충돌 감도 축소 영역을 켠 동안만. --rl과 같이 쓸 수 있다
                                                            --off 1.5 1 = 구멍 자리를 일부러 1.5mm, 1mm 틀리게 알고 시작한다 (2.5mm까지). 자리가 정확하면 두 방법 다 한 번에 들어가 차이가 안 보인다
  tools/robot/arm_run.sh tools/act/plug_trial.py            기존 방식으로 꽂기 (정해진 순서로 찾는다)
  tools/robot/arm_run.sh tools/act/plug_trial.py --rl       강화학습 모델로 꽂기. 토크 확인(tools/probe/wrench_sign.py) 뒤에만. 모델은 사용 승인 전이라 이 시험에서만 쓴다
  python tools/act/plug_trial.py --report                   쌓인 결과를 방법별로 비교
  python tools/act/plug_trial.py --mock [--rl | --hold]     가짜 팔 (장비를 안 움직임)
사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다. 다른 PC의 로봇 서버는 먼저 끈다. 거치대(레고)는 장애물로 등록돼 있지 않다: 책상에는 거치대와 멀티탭만 둔다.
움직이는 동안 멈추기: 비상정지, Ctrl+C.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
import plug_see  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import plug, side_pick, top_pick  # noqa: E402
from bedside_robot.give import slow_cfg  # noqa: E402
from bedside_robot.plug_learned import Brain, LearnedPlug  # noqa: E402

PRESS, HOVER = (30.0, 35.0, 38.0, 40.0), 0.105                  # --press: 위에서 누르는 순서 (실물 1회: 38~39N에서 끝까지. 40N은 사용자와 팀이 정한 한계), 놓은 뒤 손끝이 꽂힌 자리보다 이만큼 위에서 닫는다 (닫으면 손끝이 약 23mm 내려간다)
LOG, MODEL = ROOT / "logs/plug_trials.jsonl", ROOT / "tools/rl/plug/plug_ppo_v1.npz"
NAMES = {"hold": "집었다 놓기", "rule": "기존 방식", "rl": "강화학습"}


def make(cfg: dict, arm, way: str, watch=lambda: "", say=lambda s: None):
    """꽂기 하나. 길을 모두 검사한다. 움직이지 않는다. 안 되면 NoWay."""
    thing, slow = cfg["things"]["adapter"], slow_cfg(cfg)
    if plug.missing(thing):
        raise side_pick.NoWay(plug.missing(thing))
    if way != "rl":
        slow["speed"].update(thing["plug"]["free"])
    a = (slow, arm, plug.plan(thing, slow), thing, watch, say)
    return LearnedPlug(Brain(MODEL), *a) if way == "rl" else plug.PlugRun(*a)


OFF = 0.0025                                                    # --off로 빗나가게 할 수 있는 거리. 찾는 범위(plug.search 3mm) 안


def shift(cfg: dict, off) -> None:
    """구멍 자리를 일부러 off (mm, 베이스 x y)만큼 틀리게 안다. 두 방법이 구멍을 찾는 것을 비교할 때."""
    d = np.asarray(off, float) / 1000
    if not np.hypot(*d) <= OFF:
        raise ValueError(f"빗나가게 하는 거리는 {OFF * 1000:.1f}mm까지입니다")
    p = cfg["things"]["adapter"]["plug"]
    p["socket"] = [round(p["socket"][0] + float(d[0]), 5), round(p["socket"][1] + float(d[1]), 5), *p["socket"][2:]]


def hover(run):
    """--press로 바꾼다: 덮개에 막히면 놓고 충전기 위에 선다. 거기서 누르러 내려갈 길까지 미리 본다. 움직이지 않는다. 안 되면 NoWay."""
    import plug_push as pp
    links, goal = run.c["limits"]["links"], plug.spot_of(run.thing, plug.SOCKET)
    run.above = max(goal.z + HOVER, pp.HIGH + 0.003)            # 이보다 낮으면 누른 뒤 홈으로 가지 않는다
    q, high = np.asarray(run.put.legs["near"][0], float), None
    for z in (run.above, run.above - pp.REACH):
        pts = joint_path.line(q, [goal.x, goal.y, z], links, 0.002)
        why = "팔이 닿지 않아요" if not pts else joint_path.check(q, pts, run.c["limits"])
        if why:
            raise side_pick.NoWay(f"위에서 누를 길이 없어요: {why}")
        q = np.asarray(pts[-1], float)
        high = q if high is None else high
    home = pp.homeward(high, run.c) if run.c.get("others") else ""      # 다 누른 뒤 옆 물건에 막혀 멀티탭 위에 서 버리지 않게 미리 본다
    if isinstance(home, str) and home:
        raise side_pick.NoWay(f"꽂은 뒤 홈으로 갈 길이 없어요: {home}")
    return run


def last_full():
    """끝까지 꽂힌 충전기의 윗면 높이 (top.yaml adapter.plug.full). 비어 있으면 None. 전에는 logs/에서 읽어 잰 PC에서만 됐다."""
    from bedside_core.config import config_path, load_config
    return load_config(config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"].get("full")


def press(run, ask, tell, full, watch=lambda: "", say=lambda s: None, keep: bool = True) -> int:
    """놓고 충전기 위에 선 자리에서, 손가락을 닫고 위에서 눌러 끝까지 넣은 뒤 홈으로 (plug_push.py). full: 손으로 끝까지 꽂아 닫은 손끝으로 잰 윗면 높이."""
    import plug_push as pp
    p = pp.Push(run.c, run.arm, watch, say)
    return pp.top(p, ask, tell, steps=PRESS, keep=keep, full=full) or pp.back(p, ask, keep)


def seen_run(cfg: dict, arm, eye, watch=lambda: "", say=lambda s: None):
    """카메라로 찾은 충전기를 집는 길. 위에 가서 다시 재고 맞춘다. 움직이지 않는다. 못 찾으면 plug_see.Unsure, 길이 없으면 NoWay."""
    thing, slow = cfg["things"]["adapter"], slow_cfg(cfg)
    seen = eye.measure(arm.joints(), rough=True)
    say(plug_see.told(seen))
    spot = eye.spot(seen)
    return top_pick.TopRun(slow, arm, top_pick.plan(spot, thing, slow, turns=(0.0,)), spot, thing, watch, say, aim=eye.again(spot))


def trial(run, way: str, ask) -> tuple:
    """(결과, 글). ok / missed 못 했지만 거치대에 도로 둠 / halted 그 자리에 섬."""
    why = run.pick()
    if why and (not isinstance(run.why, side_pick.Miss) or run.lost):
        return "halted", f"집다가 멈춤: {why}"
    if why or way == "hold" or not ask("집었습니다. 멀티탭 플러그가 벽에서 빠져 있고 근처에 손이 없습니까? 멀티탭으로 가서 꽂습니다 (q = 거치대에 도로 둠)"):
        back = run.leave()
        if isinstance(run.why, plug.Kept):
            return "missed", back
        if back:
            return "halted", f"도로 두다가 멈춤: {back}"
        return ("missed", f"집지 못함: {why}") if why else ("ok" if way == "hold" else "missed", "거치대에 도로 두고 홈으로 왔어요")
    why = run.plug()
    if not why and run.above is not None:
        return "ok", f"{run.tries}번 눌러 {run.seek_s:.0f}초에 넣고 놓았어요. {run.left * 1000:.1f}mm 덜 들어감. 이제 위에서 눌러야 해요"
    if not why:
        return "ok", f"{run.tries}번 눌러 {run.seek_s:.0f}초에 꽂고 홈으로 왔어요"
    if not isinstance(run.why, side_pick.Miss):
        return "halted", f"꽂다가 멈춤: {why}"
    if not ask(f"{why}. 거치대로 돌아가 도로 둘까요?"):
        return "halted", f"{why}. 멀티탭 위에 들고 서 있음"
    back = run.back()
    if isinstance(run.why, plug.Kept):
        return "missed", f"{why}. {back}"
    return ("halted", f"돌아오다가 멈춤: {back}") if back else ("missed", f"{why}. 거치대에 도로 두었어요")


def save(run, way: str, res: str, msg: str, said: str) -> None:
    LOG.parent.mkdir(exist_ok=True)
    p = run.thing["plug"]
    row = {"at": time.strftime("%F %T"), "way": way, "result": res, "message": msg, "person": said, "tries": getattr(run, "tries", 0), "seek_s": round(getattr(run, "seek_s", 0.0), 1), "left_mm": round(getattr(run, "left", 0.0) * 1000, 1),
           "spot": [round(float(v), 4) for v in (run.spot.x, run.spot.y, run.spot.z, run.spot.yaw)], "peak_n": round(run.r.peak_n, 1),
           "push_n": p["push_n"], "off_mm": getattr(run, "off", None), "socket": p["socket"], "model": getattr(run, "brain", None) and [run.brain.name, run.brain.sha],
           "presses": [np.round(v, 3).tolist() for v in getattr(run, "log", [])], "trace": run.r.trace}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def report(rows: list) -> str:
    out = []
    for off, way in ((o, w) for o in (False, True) for w in ("rule", "rl")):
        r = [x for x in rows if x["way"] == way and x["tries"] and bool(x.get("off_mm")) == off]          # 집다가 그만둔 것은 꽂기를 해 보지 않은 것이다. 일부러 빗나가게 한 것은 따로 센다
        ok = [x for x in r if x["result"] == "ok"]
        if r:
            out.append(f"{'(일부러 빗나감) ' if off else ''}{NAMES[way]}: 성공 {len(ok)} / {len(r)}" + (f", 찾아서 넣는 시간 가운데 {np.median([x['seek_s'] for x in ok]):.0f}초, 누른 횟수 가운데 {np.median([x['tries'] for x in ok]):.0f}, 가장 큰 힘 {max(x['peak_n'] for x in r):.0f}N" if ok else ""))
    return "\n".join(out) or "꽂아 본 기록이 없습니다"


def table(at: str = "holder", rub: float = 4.0, hole=(0.0016, -0.0009), fast: float = 40, world=None):
    """가짜 책상: 충전기가 거치대(holder)나 멀티탭(socket)에 있다. (설정, 가짜 팔, 물건 설정)"""
    import fake_scene as sc
    from fetch_server import thing_config
    cfg = thing_config("adapter", moves=False)
    for v in (cfg["speed"], cfg["speed"]["low"], cfg["give"], cfg["things"]["adapter"]["plug"]["free"]):
        v["tip_max"] = 1e9                                     # 가짜 팔은 실제보다 빨리 움직인다
    cfg["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
    thing = cfg["things"]["adapter"]
    thing["plug"].update(settle_s=0.0, holder=[0.43, 0.17, 0.070 - thing["bite"], 1.57], socket=[0.43, -0.10, 0.070 - thing["bite"], 1.57], strip=[0.43, -0.10, 0.10, 0.03, 0.0])
    s, x = plug.spot_of(thing, at), thing["plug"]["socket"]
    bodies = [sc.adapter(s.x, s.y, s.yaw, s.table), sc.strip(x[0], x[1], 0.0, x[2] + thing["bite"] - thing["plug"]["proud"])]
    return cfg, (world or sc.PlugWorld)(cfg["start_joints"], cfg["limits"]["links"], bodies, thing, hole, rub, fast=fast), thing


def fake_eye(cfg: dict, arm, thing: dict):
    """table()의 가짜 책상을 보는 가짜 카메라. 어댑터를 블록 고정대에 세워 둔다."""
    import fake_scene as sc
    hand, tcp = np.load(ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy"), 0.213
    b = arm.bodies[0]
    b.up += 0.033                                              # 실물처럼 윗면이 책상에서 약 108mm (2026-12-29에 잰 값)
    arm.bodies.append(sc.blocks(b.x, b.y, b.yaw))

    def pose(q) -> np.ndarray:
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = plug_see.camera_pose(q, cfg["limits"]["links"], hand, tcp)
        return t
    return plug_see.Eye(sc.FakeCamera(arm, pose, arm.scene), lambda: sc.K, cfg, hand, tcp)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--check", "--mock", "--hold", "--see", "--press", "--rl", "--report"):
        ap.add_argument(k, action="store_true")
    ap.add_argument("--off", type=float, nargs=2, metavar=("X", "Y"), help="구멍 자리를 일부러 틀리게 알고 시작한다 (mm)")
    a = ap.parse_args()
    if a.off and (a.hold or a.see or not np.hypot(*a.off) <= OFF * 1000):
        ap.error(f"--off는 {OFF * 1000:.1f}mm까지이고, --hold, --see와 같이 쓰지 않습니다")
    if a.press and (a.hold or a.see):
        ap.error("--press는 --hold, --see와 같이 쓰지 않습니다")
    if a.hold and a.rl:
        ap.error("--hold와 --rl은 같이 쓰지 않습니다")
    if a.see and not a.hold:
        ap.error("--see는 지금 --hold와 같이만 씁니다 (집었다가 도로 놓기)")
    way = "hold" if a.hold else "rl" if a.rl else "rule"
    if a.report:
        print(report([json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []))
        return 0
    if a.mock:
        cfg, arm, thing = table()
        if a.off:
            shift(cfg, a.off)
        run = seen_run(cfg, arm, fake_eye(cfg, arm, thing), say=print) if a.see else make(cfg, arm, way, say=print)
        yes = lambda t: print(t, "→ 예") or True  # noqa: E731
        if a.press:
            hover(run)
            arm.jam = 0.0056
        res = trial(run, way, yes)
        print(*res)
        if a.press and res[0] == "ok":                         # 누르기의 가짜 팔은 따로 있다
            import plug_push as pp
            m = pp.mock_top(need=37.0)
            return pp.top(m, yes, lambda t: "모의", steps=PRESS, keep=False, full=m.arm.arm.full) or pp.back(m, yes)
        return 0 if res[0] == "ok" else 1
    import real_trial as rt
    from plug_push import answer
    from bedside_core.config import config_path, load_config
    from bedside_robot.top_pick import NotApproved
    from fetch_server import thing_config, zones
    rt.warn_zones()
    try:
        cfg = zones(thing_config("adapter", moves=False), "real") if a.check else thing_config("adapter", moves=True)
    except NotApproved as e:
        print(e)
        return 1
    real = load_config(config_path(ROOT, "real.yaml"))
    real["arm"]["joint_acc"] = min(real["arm"]["joint_acc"], cfg["things"]["adapter"]["plug"]["acc"])          # 이 프로그램만 부드럽게 출발한다
    arm = rt.connect(cfg, real)
    arm.g.g["force_n"], arm.speed = cfg["things"]["adapter"]["force_n"], cfg["speed"]
    eye = plug_see.real_eye(cfg) if a.see else None
    watch = rt.Watch(eye.cam if eye else lambda: (None, 0.0))
    if a.off:
        shift(cfg, a.off)
        print(f"구멍 자리를 일부러 ({a.off[0]:g}, {a.off[1]:g})mm 틀리게 알고 시작합니다")
    p = cfg["things"]["adapter"]["plug"]
    print(f"연결됨: 그리퍼 {arm.width() * 1000:.0f}mm, 힘과 토크 {np.round(arm.wrench(), 2).tolist()}, 누르는 힘 {p['touch_n']}N / {p['push_n']}N, 방법: {NAMES[way]}", flush=True)
    if not rt.at_home(arm, cfg):
        print("홈 자세가 아닙니다. 그리퍼가 빈손인지 보고 tools/act/real_trial.py로 홈에 둔 뒤 다시 해 주세요")
        return 1
    if arm.width() < cfg["gripper"]["open_min"]:
        print("그리퍼가 닫혀 있습니다. 빈손인지 보고 tools/act/real_trial.py --open으로 연 뒤 다시 해 주세요")
        return 1
    try:
        if not a.see:
            run = make(cfg, arm, way, watch, lambda s: print("  " + s, flush=True))
        elif a.check:
            run = seen_run(cfg, arm, eye, watch, lambda s: print("  " + s, flush=True))
        if a.press and not a.see:
            hover(run)
    except (side_pick.NoWay, plug_see.Unsure) as e:
        print("출발하지 않음:", e)
        return 1
    if not a.see:
        run.off = a.off
    full = last_full() if a.press else None
    if a.press and full is None:
        print("출발하지 않음: 끝까지 꽂았을 때의 높이가 없어요 (plug_push.py --touch로 재어 top.yaml plug.full에 적는다)")
        return 1
    if a.check:
        print("자리와 길 검사 통과. 로봇은 움직이지 않았습니다")
        return 0
    if not rt.ask("비상정지 옆에 있고, 테이블 근처에 아무도 없고, 책상에는 고정대에 세운 충전기와 빈 멀티탭만 있고, 다른 PC의 로봇 서버를 껐습니까? 자리를 재고 바로 출발합니다" if a.see else
                  "비상정지 옆에 있고, 테이블 근처에 아무도 없고, 멀티탭 플러그가 벽에서 빠져 있고, 충전기가 거치대에 있고, 충전선은 빠져 있고, 멀티탭이 비어 있고, 다른 PC의 로봇 서버를 껐습니까?"):
        return 0
    if a.press and not rt.ask("펜던트에서 멀티탭 둘레의 충돌 감도 축소 영역을 켰고, 멀티탭이 테이프로 붙어 있고, 끝나면 그 영역을 끌 것입니까? 마지막에 위에서 40N까지 누릅니다"):
        return 0
    if a.see:
        try:                                                   # 손을 뺀 뒤에 잰다
            run = seen_run(cfg, arm, eye, watch, lambda s: print("  " + s, flush=True))
        except (side_pick.NoWay, plug_see.Unsure) as e:
            print("출발하지 않음:", e)
            return 1
    with watch:
        res, msg = trial(run, way, rt.ask)
        print({"ok": "됨", "missed": "안 됨", "halted": "멈춤"}[res] + ":", msg, flush=True)
        save(run, way, res, msg, answer("눈으로 본 것을 적어 주세요 (예: 끝까지 꽂힘 / 2mm 덜 들어감 / 손에서 미끄러짐): "))
        if a.press and res == "ok":
            if not rt.ask("충전기가 구멍에 곧게 서 있고, 벌린 손가락에서 떨어져 있고, 근처에 손이 없습니까? 이제 손가락을 닫고 위에서 누릅니다 (기울었으면 q)"):
                print("누르지 않았습니다. 로봇은 충전기 위에 서 있습니다. 홈으로 보내려면 tools/act/go_home.py")
                return 1
            return press(run, rt.ask, answer, full, watch, lambda s: print("  " + s, flush=True))
    if res == "halted":
        print("로봇은 그 자리에 서 있습니다. 왜 멈췄는지 보기 전에는 다시 움직이지 마세요")
    return 0 if res == "ok" else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                             # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다. 팔은 이미 서 있다
