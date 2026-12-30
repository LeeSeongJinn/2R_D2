"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check, --mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

멀티탭 가운데 구멍에 꽂힌 충전기를 뽑는다: 홈 → 위에서 잡기 → 곧게 당기기(10 → 15 → 20 → 25 → 28N, 하나씩 묻는다) → 빠지면 위로 → 든 채로 홈.
28N에서도 안 빠지면 놓고 홈으로 온다. 힘이 조금 늦게 읽혀 28에서 멈추라고 하면 실제로는 30N쯤까지 간다 (30N은 2026-12-29 사용자 결정, 뽑을 때만).
거치대에 도로 넣지는 않는다. 기록은 logs/plug_pull/에 남는다.

준비 (사람이 한다):
  1. 멀티탭 플러그를 벽에서 뺀다. 멀티탭은 테이프로 책상에 붙인다. 손으로 잡아 주지 않는다
  2. 충전기가 가운데 구멍에 끝까지 꽂혀 있다. 잰 자리(top.yaml plug.socket)에서 멀티탭을 옮기지 않았다
  3. 펜던트의 충돌 감도 축소 영역: 바닥 높이가 90mm면 잡는 높이(약 80mm)가 영역 밖이다. 70mm로 낮추고 켠다. 끝나면 끈다

  tools/robot/arm_run.sh tools/act/plug_pull.py --check     로봇을 움직이지 않는다: 연결, 자리, 길 검사
  tools/robot/arm_run.sh tools/act/plug_pull.py             뽑기
  python tools/act/plug_pull.py --mock [--need 40]          가짜 팔 (장비를 안 움직임). need: 빠지는 힘
사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다. 다른 PC의 로봇 서버는 먼저 끈다.
움직이는 동안 멈추기: 비상정지, Ctrl+C.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
import plug_trial  # noqa: E402
from bedside_robot.give import slow_cfg  # noqa: E402
from bedside_robot.side_pick import Miss, NoWay  # noqa: E402
from bedside_robot.unplug import PullRun  # noqa: E402
from plug_push import Meter, answer  # noqa: E402

OUT = ROOT / "logs/plug_pull"


def make(cfg: dict, arm, watch=lambda: "", say=lambda s: None) -> PullRun:
    """움직이지 않는다. 길이 없으면 NoWay."""
    return PullRun(slow_cfg(cfg), Meter(arm, cfg["limits"]["links"]), cfg["things"]["adapter"], watch, say)


def away(run: PullRun, ask, why: str) -> tuple:
    """안 뽑혔다. 놓고 온 길로 홈."""
    if not ask(f"{why}. 충전기를 놓고 홈으로 갈까요? (q = 잡은 채로 그 자리에 섬)"):
        return "halted", f"{why}. 충전기를 잡은 채로 서 있음"
    back = run.leave()
    return ("halted", f"놓고 돌아오다가 멈춤: {back}") if back else ("missed", f"{why}. 놓고 홈으로 왔어요")


def trial(run: PullRun, ask) -> tuple:
    """(결과, 글). ok 뽑아서 들고 있음 / missed 못 뽑고 홈 / halted 그 자리에 섬."""
    why = run.grab()
    if why and isinstance(run.why, Miss):
        return away(run, ask, f"잡지 못함: {why}")
    if why:
        return "halted", f"잡다가 멈춤: {why}"
    most = run.thing["plug"]["pull_n"][-1]
    for n in run.thing["plug"]["pull_n"]:
        if not ask(f"충전기를 제대로 잡았고, 멀티탭이 들리지 않았고, 근처에 손이 없습니까? {n:.0f}N까지 당깁니다 (미끄러졌거나 들렸으면 q)"):
            return away(run, ask, "사람이 그만둠")
        why = run.pull(n)
        if why:
            return "halted", f"당기다가 멈춤: {why}"
        print(f"  {n:.0f}N: 손끝이 {run.pulls[-1][2]:.1f}mm 올라옴, 서서 잰 힘 {run.pulls[-1][1]:.1f}N" + (" → 빠졌습니다" if run.out else ""), flush=True)
        if run.out:
            break
    else:
        return away(run, ask, f"{most:.0f}N까지 당겨도 안 빠짐")
    if not ask("핀이 구멍에서 다 나왔고, 멀티탭이 딸려 오지 않았습니까? 곧게 위로 올라갑니다"):
        return "halted", f"{n:.0f}N에서 빠짐. 멀티탭 바로 위에 들고 서 있음"
    why = run.lift()
    if why:
        return "halted", f"올라가다가 멈춤: {why}"
    if not ask("충전기를 든 채로 홈으로 갈까요?"):
        return "ok", f"{n:.0f}N에서 빠짐. 멀티탭 위에 들고 서 있음"
    why = run.home()
    return ("halted", f"홈으로 가다가 멈춤: {why}") if why else ("ok", f"{n:.0f}N에서 빠짐. 든 채로 홈에 왔어요")


def save(run: PullRun, res: str, msg: str, said: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    zero = getattr(run, "force0", None)
    f.write_text(json.dumps({"at": time.strftime("%F %T"), "result": res, "message": msg, "person": said, "pulls": run.pulls, "widths": run.r.widths, "peak_n": round(run.r.peak_n, 1),
                             "zero": None if zero is None else [round(float(v), 2) for v in zero], "socket": run.thing["plug"]["socket"], "trace": run.r.trace, "rows": run.arm.rows}, ensure_ascii=False), encoding="utf-8")
    print("남김:", f)


def mock(need: float = 18.0, slide: float = 12.0, grip: float = 60.0, drop: bool = False, say=lambda s: None) -> PullRun:
    """멀티탭에 끝까지 꽂힌 충전기 앞, 홈에 선 가짜 팔."""
    from fake_scene import PullWorld
    cfg, arm, _ = plug_trial.table("socket", hole=(0.0, 0.0), world=PullWorld, fast=10)
    arm.need, arm.slide, arm.grip, arm.drop = need, min(slide, need), grip, drop
    return make(cfg, arm, say=say)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--need", type=float, default=18.0, help="--mock에서 빠지는 힘 (N)")
    a = ap.parse_args()
    if a.mock:
        res, msg = trial(mock(a.need, say=lambda s: print("  " + s)), lambda t: print(t, "→ 예") or True)
        print(res, msg)
        return 0 if res == "ok" else 1
    import real_trial as rt
    from bedside_core.config import config_path, load_config
    from bedside_robot.top_pick import NotApproved
    from fetch_server import thing_config, zones
    rt.warn_zones()
    try:
        cfg = zones(thing_config("adapter", moves=False), "real") if a.check else thing_config("adapter", moves=True)
    except NotApproved as e:
        print(e)
        return 1
    real, thing = load_config(config_path(ROOT, "real.yaml")), cfg["things"]["adapter"]
    real["arm"]["joint_acc"] = min(real["arm"]["joint_acc"], thing["plug"]["acc"])          # plug_trial.py와 같이 부드럽게 출발한다
    arm = rt.connect(cfg, real)
    arm.g.g["force_n"], arm.speed = thing["force_n"], cfg["speed"]
    print(f"연결됨: 그리퍼 {arm.width() * 1000:.0f}mm, 쥐는 힘 {thing['force_n']}N, 당기는 힘 {thing['plug']['pull_n']}N", flush=True)
    if not rt.at_home(arm, cfg):
        print("홈 자세가 아닙니다. 그리퍼가 빈손인지 보고 tools/act/go_home.py로 홈에 둔 뒤 다시 해 주세요")
        return 1
    if arm.width() < cfg["gripper"]["open_min"]:
        print("그리퍼가 닫혀 있습니다. 빈손인지 보고 tools/act/real_trial.py --open으로 연 뒤 다시 해 주세요")
        if not a.check:                                        # 길은 닫혀 있어도 볼 수 있다
            return 1
    watch = rt.Watch(lambda: (None, 0.0))
    try:
        run = make(cfg, arm, watch, lambda s: print("  " + s, flush=True))
    except NoWay as e:
        print("출발하지 않음:", e)
        return 1
    if a.check:
        print("자리와 길 검사 통과. 로봇은 움직이지 않았습니다")
        return 0
    if not rt.ask("비상정지 옆에 있고, 테이블 근처에 아무도 없고, 멀티탭 플러그가 벽에서 빠져 있고, 멀티탭이 테이프로 붙어 있고, 충전기가 가운데 구멍에 꽂혀 있고, 다른 PC의 로봇 서버를 껐습니까?"):
        return 0
    if not rt.ask("펜던트의 충돌 감도 축소 영역을 바닥 70mm까지 낮춰 켰고, 끝나면 끌 것입니까? 당기는 힘은 30N쯤까지 갑니다"):
        return 0
    with watch:
        res, msg = trial(run, rt.ask)
        print({"ok": "됨", "missed": "안 됨", "halted": "멈춤"}[res] + ":", msg, flush=True)
        save(run, res, msg, answer("눈으로 본 것을 적어 주세요 (예: 잘 빠짐 / 손에서 미끄러짐 / 멀티탭이 들림): "))
        if res == "ok" and rt.at_home(arm, cfg) and rt.ask("충전기 아래에 푹신한 것을 깔고 손을 뺐습니까? 그리퍼를 열어 떨어뜨립니다 (q = 든 채로 끝)"):
            arm.open_gripper()
    if res == "halted":
        print("로봇은 그 자리에 서 있습니다. 왜 멈췄는지 보기 전에는 다시 움직이지 마세요")
    return 0 if res == "ok" else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                             # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다. 팔은 이미 서 있다
