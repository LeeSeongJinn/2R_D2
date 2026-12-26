"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--dry-run 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

  venvs/grasp/bin/python tools/grasp/cup_side.py --dry-run     움직이지 않는다: 길 전체를 검사만
  venvs/grasp/bin/python tools/grasp/cup_side.py               단계마다 물으며 실행

서 있는 컵을 옆에서 수평으로 잡았다가 제자리에 다시 놓는다. 자리는 고정 (config/cup_side.yaml). pick.py는 카메라로 잰 자리를 쓴다.
카메라를 보지 않는다. 컵이 그 자리에 있는지, 주변이 비었는지는 사람이 확인한다.
순서: 홈 → 컵 8cm 위 → 똑바로 내려가기 → 닫기 → 들기 → 다시 넣기 → 열기 → 위로 → 홈. 든 채로 홈에 가지 않는다 (컵이 눕는다).
"""
import argparse
import math
import sys

import numpy as np

import pick
from bedside_core.config import config_path, load_config
from bedside_core.safety import body, joint_path

ROOT = pick.ROOT
STEP = 0.0175                  # 길을 나눠 보는 관절 간격 [rad]


def turned(abc, deg: float) -> list:
    """posx 자세를 수직축으로만 돌린 것 (컵은 선 채다). ZYZ라서 첫 각도에 더하면 된다: 다른 각도는 그대로라 MoveLine이 곧게 돈다."""
    return [abc[0] + deg, abc[1], abc[2]]


def give_path(top, c: dict, links, steps: int = 40):
    """든 자리 → 건네는 곳(직선, 손은 수직축으로만) → 곧게 빠지기. 관절 점 두 묶음. 닿지 않으면 None."""
    g = c["give"]
    start, rot = joint_path.frame(top, links)
    goal, turn = np.array(g["xyz"]) / 1000.0, math.radians(g["turn"])
    q, carry = np.asarray(top, float), []
    for t in np.linspace(0, 1, steps + 1)[1:]:
        a = turn * t
        rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        q = joint_path.reach(q, start + (goal - start) * t, rz @ rot, links)
        if q is None:
            return None
        carry.append(q)
    end = joint_path.frame(q, links)[1]
    back = joint_path.line(q, goal - g["back"] / 1000.0 * end[:, 2], links)
    return (carry, back) if back else None


def plan(xy=None, give: bool = False) -> tuple:
    """xy: 카메라로 잰 컵 가운데 [mm]. 없으면 설정의 고정 자리. 높이와 손목 자세는 늘 설정의 값이다.
    돌려주는 것: (길, 컵 설정, 팔 모형). 길은 구간 이름 → 관절 점들 [rad]. 첫 구간은 홈에서 출발한다."""
    c = load_config(config_path(ROOT, "cup_side.yaml"))
    side = load_config(config_path(ROOT, "side.yaml"))
    limits = {**load_config(config_path(ROOT, "act.yaml"))["limits"], **side["limits"]}
    limits["arm_radius"] = c["arm_radius"]
    limits["joint_min"] = [math.radians(v) for v in c["joint_min"]]
    limits["joint_max"] = [math.radians(v) for v in c["joint_max"]]
    tilt = math.radians(c["tilt"])
    limits["low"] = {**limits["low"], "min": [*limits["low"]["min"][:2], c["tip_min"] / 1000.0], "tilt": tilt}
    limits["high"] = {**limits["high"], "tilt": tilt}
    m = {"links": limits["links"], "body": side["body"], "limits": limits}
    if xy is not None:
        c["pose"] = [float(xy[0]), float(xy[1]), *c["pose"][2:]]
    grasp, rot = np.array(c["pose"][:3]) / 1000.0, pick.zyz(c["pose"][3:])
    q = joint_path.reach(np.radians(c["seed"]), grasp, rot, m["links"])
    up = None if q is None else joint_path.line(q, grasp + [0, 0, c["above"] / 1000.0], m["links"])
    if not up:
        sys.exit("컵 자리에 닿는 길이 없어요")
    above = up[-1]
    down = joint_path.line(above, grasp, m["links"])
    home = np.radians(pick.HOME_J)
    if not give:
        return {"to_above": [above], "down": down, "lift": up, "set_down": down, "leave": up, "home": [home]}, c, m
    path = give_path(up[-1], c, m["links"])
    if not path:
        sys.exit("건네는 곳에 닿는 길이 없어요")
    return {"to_above": [above], "down": down, "lift": up, "carry": path[0], "back": path[1], "home": [home]}, c, m


def why_not(legs: dict, c: dict, m: dict) -> str:
    """안전하면 "", 아니면 이유. 컵을 든 구간(lift, set_down)은 컵을 장애물로 보지 않는다."""
    now = np.radians(pick.HOME_J)
    grasp, table = np.array(c["pose"][:3]) / 1000.0, c["table"] / 1000.0
    holder = body.Post("받침", grasp[0], grasp[1], c["holder"]["width"] / 2000.0, 0.0, table + c["holder"]["height"] / 1000.0)
    skins = {k: np.concatenate([body.skin(b) for b in boxes]) for k, boxes in m["body"].items()}
    top = table + (c["holder"]["cup_bottom"] + c["cup"]["height"]) / 1000.0
    for name, points in legs.items():
        path = joint_path.split(now, points, STEP)
        why = joint_path.check(now, path[1:], m["limits"])     # 관절 범위, 손끝 작업 영역, 기울기, 금지 구역
        if why:
            return f"{name}: {why}"
        for q in path:
            p, r = joint_path.frame(q, m["links"])
            for part, pts in skins.items():
                w = p + pts @ r.T
                if w[:, 2].min() * 1000.0 < c["floor"]:
                    return f"{name}: 책상에 너무 가까워요 ({part}, z {w[:, 2].min() * 1000:.0f}mm)"
                near = body.distance(w, holder).min()
                if name not in ("lift", "set_down", "carry"):                  # 컵은 둥글다
                    round_ = np.hypot(w[:, 0] - grasp[0], w[:, 1] - grasp[1]) - c["cup"]["radius"] / 1000.0
                    above = w[:, 2] - top
                    cup = np.hypot(np.maximum(round_, 0), np.maximum(above, 0)) + np.minimum(np.maximum(round_, above), 0)
                    near = min(near, cup.min())
                if near * 1000.0 < c["gap"]:
                    return f"{name}: 컵이나 받침에 너무 가까워요 ({part}, 틈 {near * 1000:.0f}mm)"
        now = np.asarray(points[-1])
    return ""


def run(bot, legs: dict, c: dict, m: dict, ask) -> None:
    grasp, abc = list(c["pose"][:3]), list(c["pose"][3:])
    above = [grasp[0], grasp[1], grasp[2] + c["above"]]
    lo, hi = (v / 1000.0 for v in c["hold"])
    bot.hand.g = {**getattr(bot.hand, "g", {}), "force_n": c["force_n"]}

    def give_up(why: str) -> None:
        """빈손으로 위에 있을 때: 검사한 길로 홈에 돌아가고 끝낸다."""
        ask(f"{why} 홈으로 돌아갈까요?")
        bot.home(pick.HOME_J)
        sys.exit(why)

    ask(f"비상정지 옆에 사람이 있고, x {grasp[0]:.0f} y {grasp[1]:.0f}에 컵이 서 있고, 그 주변이 비었나요?")
    bot.hand.open()
    ask("1) 컵 위로 이동 (손목이 크게 돌아갑니다)")
    bot.home(np.degrees(legs["to_above"][-1]))
    off = math.dist(bot.tcp()[:3], above)
    if off > 10.0:
        sys.exit(f"컵 위에 온 자리가 계산과 {off:.0f}mm 달라 멈춰요 (TCP 설정 확인)")
    bot.line(above, abc, pick.DOWN_VEL)
    ask("2) 손가락이 컵 양옆 위에 고르게 있나요? 똑바로 내려갑니다")
    bot.line(grasp, abc, pick.DOWN_VEL)
    ask("3) 그리퍼를 닫습니다")
    bot.hand.close()
    w = bot.hand.width()
    print(f"   닫힌 폭 {w * 1000:.0f}mm")
    if not lo <= w <= hi:
        bot.hand.open()
        bot.line(above, abc, pick.DOWN_VEL)
        give_up("컵을 잡은 폭이 아니에요.")
    ask("4) 들어 올립니다")
    bot.line(above, abc, pick.DOWN_VEL)
    w = bot.hand.width()
    print(f"   들어 올린 뒤 폭 {w * 1000:.0f}mm")
    if not lo <= w <= hi:
        sys.exit("컵을 놓친 것 같아 멈춰요. 컵을 확인하세요. pick.py로 되돌리지 말고 펜던트로 홈에 옮기세요")
    if "carry" in legs:
        g = c["give"]
        xyz, out = [float(v) for v in g["xyz"]], turned(abc, g["turn"])
        ask("5) 가는 길에 사람 손과 몸이 없나요? 건네는 곳으로 갑니다", always=True)
        bot.line(xyz, out, pick.DOWN_VEL)
        ask("6) 받는 사람이 컵을 아래에서 받쳐 잡았나요? 그리퍼를 엽니다", always=True, hand=True)
        bot.hand.open()
        bot.line((np.array(xyz) - g["back"] * pick.zyz(out)[:, 2]).tolist(), out, pick.DOWN_VEL)
        ask("7) 홈으로 돌아갑니다")
        bot.home(pick.HOME_J)
        print("끝")
        return
    ask("5) 제자리에 다시 놓습니다")
    bot.line(grasp, abc, pick.DOWN_VEL)
    bot.hand.open()
    ask("6) 위로 빠집니다")
    bot.line(above, abc, pick.DOWN_VEL)
    ask("7) 홈으로 돌아갑니다")
    bot.home(pick.HOME_J)
    print("끝")


def ask(msg: str, **_) -> None:
    if input(f"{msg} [y/N] ").strip().lower() != "y":
        sys.exit("그만둡니다. 컵을 든 채라면 pick.py를 실행하지 마세요 (80mm 위에서 그리퍼를 열어 컵이 떨어질 수 있음)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    legs, c, m = plan()
    why = why_not(legs, c, m)
    if why:
        sys.exit(f"움직이지 않아요. {why}")
    print(f"길 검사 통과: 잡는 곳 {c['pose'][:3]}")
    for name, points in legs.items():
        print(f"  {name}: 끝 관절 {np.degrees(points[-1]).round(1)}")
    if a.dry_run:
        return
    bot = pick.Robot()
    if bot.state() != 1:
        sys.exit("로봇이 대기 상태가 아니에요")
    if max(abs(x - y) for x, y in zip(bot.joints(), pick.HOME_J)) > 1.0:
        sys.exit("홈 자세가 아니에요. 홈으로 옮긴 뒤 다시 실행하세요")
    if np.linalg.norm(np.array(bot.tcp()[:3]) - bot.flange()[:3]) < 150:
        sys.exit("TCP가 손끝으로 설정돼 있지 않아요 (GripperDA_v2)")
    bot.connect_gripper()
    if bot.hand.width() < 0.095:
        sys.exit("그리퍼가 다 열려 있지 않아요. 물건을 잡고 있는지 확인하고 연 뒤 다시 실행하세요")
    try:
        run(bot, legs, c, m, ask)
    except (KeyboardInterrupt, RuntimeError) as e:
        pick.stop_and_exit(bot, e)


if __name__ == "__main__":
    main()
