"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check, --mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

충전기를 멀티탭에 꽂는 데 드는 힘을 잰다. 지금 자세에서 곧게 아래로만 3mm/s로 누르고, 깊이마다 힘과 토크를 logs/plug_push/에 남긴다.
거치대나 잰 자리는 필요 없다. 준비 (사람이 한다):
  1. 멀티탭의 플러그를 벽에서 뺀다. 멀티탭을 책상에 고정한다
  2. 충전기를 손으로 뻑뻑해지기 직전까지만 꽂는다
  3. 팔을 손으로 끌어 그리퍼를 수직으로 세우고, 벌린 손가락 사이에 충전기를 둔다 (손끝이 충전기 윗면에서 18mm 아래). 자동 모드로 되돌린다

  tools/robot/arm_run.sh tools/act/plug_push.py --check       로봇을 움직이지 않는다: 자세, 폭, 힘, 내려갈 길 검사
  tools/robot/arm_run.sh tools/act/plug_push.py               8N(지금 한계)까지만 누른다. 먼저 이것부터
  tools/robot/arm_run.sh tools/act/plug_push.py --limit 15    팀이 정한 뒤에만. 15N보다 크게는 못 준다
  tools/robot/arm_run.sh tools/act/plug_push.py --again      방금 재고 10cm 올라온 자리에서 다시 잰다: 곧게 10cm 내려간 뒤 똑같이 (--limit와 같이 쓴다)
  tools/robot/arm_run.sh tools/act/plug_push.py --top        잡지 않고, 닫은 손가락으로 충전기 윗면을 위에서 누른다. 팔은 충전기 바로 위 (재고 10cm 올라온 자리).
                                                              천천히 내려가 닿으면 서고, 20 → 25N 순서로 한 번씩 물어보고 누른다. 끝까지 들어간 높이(바로 전 --touch)에 오면 그만둔다.
                                                              이 동작만, 멀티탭 근처에 손이 없을 때만 (2026-12-29 사용자 결정). 30N은 두 번 다 로봇의 충돌 감지에 걸렸고 (한 번은 바로 힘을 뺐는데도) 더 들어가지도 않았다 (실물 2026-12-29). 누를 때마다 바로 힘을 뺀다
  tools/robot/arm_run.sh tools/act/plug_push.py --top --to30  25N 다음에 30N까지 한 번 더 (절반 속도). 전에 두 번 다 안전 정지에 걸렸다. 사용자가 고른 시험 때만
  tools/robot/arm_run.sh tools/act/plug_push.py --top --find  들어가는 힘 찾기: 25, 30N 다음에 31N부터 1N씩 40N까지, 하나씩 물어보고 절반 속도로 (2026-12-29 사용자 결정, 팀 합의).
                                                              펜던트에서 멀티탭 둘레에만 '충돌 감도 축소 영역'을 켠 동안만. 끝나면 그 영역을 끈다. 안전 정지에 걸리면 거기서 끝
  tools/robot/arm_run.sh tools/act/plug_push.py --top --sides 25N까지 눌러도 덜 들어갔으면, 윗면의 긴 쪽으로 5mm씩 옮겨 가며 양쪽을 25N으로 번갈아 누른다 (핀이 긴 쪽으로 늘어서 있다).
                                                              한 바퀴마다 묻는다. 끝까지 들어갔거나, 더 안 들어가거나, 충전기가 기울면 그만둔다
  tools/robot/arm_run.sh tools/act/plug_push.py --touch      위에서 닿기만 하고 선다 (5N). 손으로 끝까지 꽂은 높이를 재서, 바로 전 --top이 끝까지 넣었는지 비교한다
  tools/robot/arm_run.sh tools/act/plug_push.py --up         --top이나 --touch로 닿은 채 끝났을 때 곧게 위로 10cm만 올라간다
  tools/robot/arm_run.sh tools/act/plug_push.py --place [--upright]   바로 전 --top/--touch를 시작한 자리(충전기 위)로 돌아간다. 높은 곳에서 옆으로만. 멀티탭이 그대로일 때만.
                                                              --upright: 손끝은 그 자리에 두고 그리퍼를 바닥과 수직으로 세운다
  tools/robot/arm_run.sh tools/act/plug_push.py --home       처음 위치(홈, act.yaml start_joints)로 돌아간다. 안 쓸 때는 여기 둔다. --top과 --touch도 끝나면 묻고 돌아간다.
                                                              홈에서 --place를 하면 온 길을 거꾸로 간다
  python tools/act/plug_push.py --mock [--top]                        가짜 팔 (장비를 안 움직임)
누르기 전과 놓기 전에 묻는다. 한계는 멈추라고 하는 힘이다. 서는 동안 조금 더 눌려 순간 힘은 그보다 크다.
움직이는 동안 멈추기: 비상정지, Ctrl+C. 멀티탭 근처에 손을 두지 않는다.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.act_run import ActRun, Halt, Touch, rise  # noqa: E402
from bedside_robot import side_pick  # noqa: E402

PLACE = ROOT / "logs/plug_push_place.json"
OUT, MOST_N, TIP, LEAN, UP = ROOT / "logs/plug_push", 15.0, 0.003, math.radians(3.0), 0.10
STEPS, TOUCH_N, REAL_N, FAST, NEAR, SHUT, REACH, SPRING, HIGH, TRAVEL = (20.0, 25.0), 5.0, 2.0, 0.006, 0.050, 0.010, UP + 0.02, 13000.0, 0.180, {"joint": 0.3491, "tip": 0.08, "tip_max": 0.15}     # --top: 누르는 순서, 내려가다 서는 힘 (허공에서 움직이기만 해도 3.0N까지 읽힌다: 실물 2026-12-29), 선 뒤에도 남아야 진짜 닿은 힘 (허공 0.5N, 닿았을 때 4.9N 이상), 처음 NEAR만큼 내려가는 속도, 닫은 손의 폭, 가장 많이 내려갈 거리, 휘는 정도 N/m (실물 2026-12-29), 옆으로 가도 되는 높이, 홈을 오갈 때의 속도 (rad/s, m/s). 2026-12-31 사용자: 더 빠르게, top.yaml plug.free와 같게 (전 값 0.3, 0.06, tip_max 0.1)
DROP = 0.012      # --top에서 처음 NEAR만큼 내려가는 속도. 2026-12-31 사용자: 더 빠르게 (전에는 FAST 6mm/s). 충전기 윗면은 7cm쯤 아래다. 그 아래로 닿고 누르는 속도는 그대로. ★확인: 실물

FIND = (25.0, 30.0, *(float(n) for n in range(31, 41)))      # --find: 40N은 팀 설정에서 이미 쓰는 가장 큰 값 (병·컵). 그보다 크게는 하지 않는다
HARD, GENTLE = 30.0, 0.0015      # --to30: 25N 다음에 한 번 더 누르는 힘과 그때의 속도. 힘은 0.1초마다 새로 와서 3mm/s면 3~4N씩 뛴다. 천천히 눌러 넘치는 것을 줄인다

ASIDE, HOP, ROUNDS, GAIN, LEANS = 0.005, 0.005, 6, 0.3, (1.5, 3.0)      # --sides: 가운데에서 옮기는 거리, 옮길 때 드는 높이 (m), 가장 많은 바퀴, 두 바퀴 동안 이만큼(mm) 안 들어가면 그만, 양쪽 높이가 이만큼(mm) 다르면 알리고, 그만두는 값


class Meter:
    """팔에 끼워, 힘을 볼 때마다 (시각, 손끝 높이, 힘과 토크 6개)를 적는다."""

    def __init__(self, arm, links):
        self.arm, self.links, self.rows = arm, links, []

    def __getattr__(self, name):
        return getattr(self.arm, name)

    def force(self):
        w = np.asarray(self.arm.wrench(), float)
        q = self.arm.joints_at()[1] if hasattr(self.arm, "joints_at") else self.arm.joints()
        self.rows.append([round(time.monotonic(), 3), round(float(joint_path.pose(q, self.links)[0][2]), 5), *np.round(w, 2).tolist()])
        return w[:3]


class Push(ActRun):
    """ActRun의 검사·감시·멈추기로 곧은 움직임 하나씩만 한다."""

    def __init__(self, cfg: dict, arm, watch=lambda: "", say=lambda s: None):
        super().__init__(cfg, Meter(arm, cfg["limits"]["links"]), None, None, watch, say)
        self.touched = False

    def _do(self, todo) -> str:
        """문제면 이유, 잘 되면 ""."""
        self._loop, self.r.ok = todo, False
        self.run()
        return "" if self.r.ok else self.r.reason

    def grab(self) -> str:
        def todo():
            self._stop_if()
            self.arm.close_gripper()
            w, (lo, hi) = self.arm.width(), self.c["things"]["adapter"]["hold"]
            if not lo <= w <= hi:
                raise Halt(f"충전기를 잡은 폭이 아니에요 ({w * 1000:.1f}mm, 맞는 폭 {lo * 1000:.0f}~{hi * 1000:.0f}mm)")
        return self._do(todo)

    def push(self, far: float, limit: float, zero=None, tip: float = TIP) -> str:
        """far만큼 내려가거나 힘이 limit만큼 달라질 때까지. 힘에 닿아 선 것도 잘 된 것이다. zero: 닿기 전의 힘 (이미 누르고 있을 때)."""
        def todo():
            old, self.touched, self.pressed = self.c, False, False
            self.arm.rows.clear()
            now = np.asarray(self.arm.force(), float)
            self.force0 = now if zero is None else np.asarray(zero, float)
            self.c = {**old, "force": dict.fromkeys(old["force"], limit), "speed": {**old["speed"], "low": {**old["speed"]["low"], "tip": tip}}}
            try:
                self._go(self.way(-far), "누르기")
            except Touch:
                self.arm.stop()
                self.touched = self.pressed = True
            finally:
                self.c = old
        return self._do(todo)

    def fist(self) -> str:
        """빈손으로 닫는다."""
        def todo():
            self._stop_if()
            self.arm.close_gripper()
            if self.arm.width() > SHUT:
                raise Halt(f"손가락 사이에 무엇이 있어요 ({self.arm.width() * 1000:.0f}mm)")
        return self._do(todo)

    def settled(self, zero) -> float:
        """선 채로 잰, 닿기 전과의 힘 차이 (N). 움직이는 동안의 힘에는 팔이 움직여서 생기는 값이 섞인다."""
        time.sleep(0.5)
        f = [self.arm.force() for _ in range(5) if not time.sleep(0.1)]
        return float(np.linalg.norm(np.mean(f, axis=0) - zero))

    def rest(self, zero, n: float) -> str:
        """누르던 힘 n을 바로 뺀다 (5N쯤 남긴다). 센 힘으로 누른 채 서 있으면 로봇이 충돌로 보고 안전 정지한다 (실물 2026-12-29, 32N에서 3초)."""
        def todo():
            self.force0 = np.asarray(zero, float)
            self.pressed = True
            self._go(self.way(max(0.0, n - 5.0) / SPRING), "힘 빼기")
        return self._do(todo)

    def hop(self, zero, n: float, to) -> str:
        """누르던 힘 n을 빼며 HOP만큼 떨어져, 윗면에 닿지 않고 옆자리 to (x, y)로 옮긴다. 손끝 방향은 그대로."""
        def todo():
            old, links = self.c, self.c["limits"]["links"]
            self.force0, self.pressed = np.asarray(zero, float), True
            self._go(self.way(n / SPRING + HOP), "떨어지기")
            self.c = {**old, "speed": {**old["speed"], "low": {**old["speed"]["low"], "tip": FAST}}}
            try:
                q = np.asarray(self.arm.joints(), float)
                self._go(joint_path.line(q, [*to, joint_path.pose(q, links)[0][2]], links, 0.002), "옆으로")
            finally:
                self.c = old
        return self._do(todo)

    def leave(self, zero, high: float) -> str:
        """누르던 자리에서 닫은 채로 곧게 위로 10cm, 출발한 높이(high)를 넘지 않게. 눌린 힘이 줄어드는지 보며 떨어진다."""
        def todo():
            self.force0 = np.asarray(zero, float)
            self._go(self.way(min(UP, high - joint_path.pose(self.arm.joints(), self.c["limits"]["links"])[0][2])), "올라가기")
        return self._do(todo)

    def free(self) -> str:
        """그리퍼를 열고 곧게 위로."""
        def todo():
            self._stop_if()
            self.arm.open_gripper()
            if self.arm.width() < self.c["gripper"]["open_min"]:
                raise Halt("그리퍼가 다 열리지 않았어요")
            self.pressed = False
            self.force0 = np.asarray(self.arm.force(), float)
            self._go(self.way(UP), "올라가기")
        return self._do(todo)

    def down(self) -> str:
        """그리퍼를 연 채로, 재고 나서 올라왔던 만큼 곧게 내려간다. 닿으면 선다 (평소 한계 8N)."""
        def todo():
            if self.arm.width() < self.c["gripper"]["open_min"]:
                raise Halt("그리퍼가 열려 있지 않아요")
            self.force0 = np.asarray(self.arm.force(), float)
            self._go(self.way(-UP), "내려가기")
        return self._do(todo)

    def way(self, dz: float):
        q, links = np.asarray(self.arm.joints(), float), self.c["limits"]["links"]
        return joint_path.line(q, joint_path.pose(q, links)[0] + [0, 0, dz], links, 0.002)


def read(rows: list, zero=None) -> dict:
    """기록 → 깊이(mm)와 힘(N). slide_n: 그 뒤로 1mm 넘게 더 들어간 동안의 가장 큰 힘. 끝까지 들어가 바닥에 닿은 힘과 가른다."""
    a = np.asarray(rows, float)
    deep, n = (a[0, 1] - a[:, 1]) * 1000, np.linalg.norm(a[:, 2:5] - (a[0, 2:5] if zero is None else zero), axis=1)
    slid = n[deep < deep.max() - 1.0]
    by = {int(k): round(float(n[(deep >= k) & (deep < k + 1)].max()), 1) for k in range(int(deep.max()) + 1) if ((deep >= k) & (deep < k + 1)).any()}
    return {"deep_mm": round(float(deep.max()), 1), "peak_n": round(float(n.max()), 1), "slide_n": round(float(slid.max()), 1) if len(slid) else None, "by_mm": by}


def ready(run: Push, far: float, up: float = UP, quiet: bool = False) -> str:
    """누를 수 있는 자세인지. 움직이지 않는다. 괜찮으면 "". quiet: 지금 자세를 적지 않는다."""
    q = np.asarray(run.arm.joints(), float)
    p, lean = joint_path.pose(q, run.c["limits"]["links"])
    quiet or print(f"손끝 ({p[0] * 1000:.0f}, {p[1] * 1000:.0f}, {p[2] * 1000:.0f})mm, 기울기 {math.degrees(lean):.1f}도, 그리퍼 폭 {run.arm.width() * 1000:.1f}mm, 힘과 토크 {np.round(run.arm.wrench(), 2).tolist()}", flush=True)
    if lean > LEAN:
        return f"그리퍼가 {math.degrees(lean):.1f}도 기울었어요. 3도 안으로 세워 주세요"
    for dz in (-far, up) if up else (-far,):
        pts = run.way(dz)
        why = "팔이 닿지 않아요" if not pts else joint_path.check(q, pts, run.c["limits"])
        if why:
            return ("내려갈" if dz < 0 else "올라갈") + f" 길이 없어요: {why}"
    return ""


def again(run: Push, ask) -> int:
    """재고 올라온 자리에서 도로 내려간다. 0이면 이어서 재도 된다."""
    q = np.asarray(run.arm.joints(), float)
    p, pts = joint_path.pose(q, run.c["limits"]["links"])[0], run.way(-UP)
    why = "팔이 닿지 않아요" if not pts else joint_path.check(q, pts, run.c["limits"])
    if why:
        print("내려갈 길이 없어요:", why)
        return 1
    if not ask(f"팔이 방금 재고 올라온 그 자리이고, 충전기가 두 손가락 사이 바로 아래에 있고, 손을 뺐습니까? 곧게 {UP * 1000:.0f}mm 내려갑니다 (높이 {p[2] * 1000:.0f} → {(p[2] - UP) * 1000:.0f}mm)"):
        return 1
    why = run.down()
    if why:
        print(f"멈춤: {why}. 로봇은 그 자리에 있습니다")
    return 1 if why else 0


def level(z: float, force, zero) -> float:
    """누르고 있을 때의 손끝 높이 → 휜 만큼을 뺀, 충전기 윗면의 높이 (m)."""
    return z + float(np.linalg.norm(np.asarray(force, float) - zero)) / SPRING


def compare(full: float, d: dict) -> str:
    """손으로 끝까지 꽂은 높이(full)와, 바로 전 --top이 넣은 높이."""
    r = d["legs"][-1]["rows"][-1]
    left = (level(r[1], r[2:5], d["zero"]) - full) * 1000
    seen = f"로봇이 넣은 높이는 손으로 끝까지 꽂은 높이보다 {left:+.1f}mm"
    return seen + (": 끝까지 들어갔던 것으로 보입니다" if abs(left) <= 1.0 else ": 덜 들어갔던 것으로 보입니다" if left > 0 else ": 더 낮을 수는 없으니 자리가 달라졌는지 보세요")


def sides(run: Push, ask, zero, legs: list, start: float, full: float | None) -> str:
    """윗면의 긴 쪽(손가락이 벌어지는 방향과 직각)으로 옮겨 가며 양쪽을 STEPS의 끝 힘으로 번갈아 누른다. 멈춰야 하면 이유, 아니면 "".
    한 번에 누르는 힘은 가운데를 누를 때와 같다. 앞의 기록은 가운데를 누른 것이어야 한다."""
    limit, links = STEPS[-1], run.c["limits"]["links"]
    p, r = joint_path.frame(run.arm.joints(), links)
    mid, along = p[:2].copy(), r[:2, 1] / np.linalg.norm(r[:2, 1])
    last = level(legs[-1]["rows"][-1][1], legs[-1]["rows"][-1][2:5], zero)
    lows, n = [last], run.settled(zero)
    for k in range(ROUNDS):
        if not ask(f"충전기가 똑바로 서 있고, 아직 덜 들어갔고, 손이 없습니까? 긴 쪽 양 끝을 {limit:.0f}N까지 한 번씩 누릅니다 ({k + 1}번째 바퀴, 많아야 {ROUNDS}번)"):
            return ""
        tops = []
        for s in (1, -1):
            why = run.hop(zero, n, mid + along * s * ASIDE)
            if why:
                return why
            high = joint_path.pose(run.arm.joints(), links)[0][2]
            floor = full - 0.004 if full is not None else last - 0.007                    # 충전기 옆으로 빗나가면 여기까지만 내려간다
            why = run.push(max(high - floor, 0.001), limit, zero)
            end = run.arm.rows[-1]
            tops.append(level(end[1], end[2:5], zero))
            legs.append({"limit_n": limit, "side": s, "why": why, "touched": run.touched, "from_touch_mm": round((start - end[1]) * 1000, 1), **read(run.arm.rows, zero), "rows": list(run.arm.rows)})
            if why:
                return why
            if not run.touched:
                return "윗면에 닿지 않아요. 충전기가 기울었거나 자리가 어긋났어요"
            n = float(np.linalg.norm(np.asarray(end[2:5]) - zero))
            why = run.rest(zero, n)
            if why:
                return why
            n = min(n, 5.0)
            print(f"  {'한쪽' if s > 0 else '반대쪽'}: 윗면 {tops[-1] * 1000:.1f}mm, 가장 큰 힘 {legs[-1]['peak_n']}N", flush=True)
        lean = abs(tops[0] - tops[1]) * 1000
        if lean > LEANS[1]:
            print(f"양쪽 높이가 {lean:.1f}mm 다릅니다. 충전기가 기울었을 수 있어 그만둡니다")
            return ""
        if lean > LEANS[0]:
            print(f"  ⚠ 양쪽 높이가 {lean:.1f}mm 다릅니다. 충전기가 기울었는지 눈으로 보고 답해 주세요")
        last = max(tops)
        lows.append(last)
        if full is not None:
            print(f"  끝까지 {(last - full) * 1000:.1f}mm 남음", flush=True)
            if last - full <= 0.001:
                print("  끝까지 들어간 높이입니다. 더 누르지 않습니다")
                return ""
        if len(lows) > 2 and (lows[-3] - last) * 1000 < GAIN:
            print("  두 바퀴 동안 더 들어가지 않아 그만둡니다")
            return ""
    return ""


def top(run: Push, ask, tell, steps=STEPS, keep: bool = True, before: dict | None = None, full: float | None = None, rock: bool = False, tall: float | None = None) -> int:
    """닫은 손가락으로 위에서 누른다. tall: 사람이 곧게 섰는지 보지 않을 때, 닿은 윗면이 full보다 이만큼 넘게 높거나 3mm 넘게 낮으면 누르지 않고 올라온다. steps가 비었으면 닿기만 한다. before: 비교할 앞의 기록. full: 끝까지 꽂혔을 때의 윗면 높이. 거기 오면 더 누르지 않는다."""
    why, high = ready(run, REACH, 0.0, quiet=tall is not None), joint_path.pose(run.arm.joints(), run.c["limits"]["links"])[0][2]          # 올라올 때는 내려온 길로 출발한 높이까지만 간다
    if why:
        print("누르지 않음:", why)
        return 1
    if run.arm.width() > SHUT:
        if not ask("팔이 충전기 바로 위에 있고, 손가락 사이가 비어 있습니까? 그리퍼를 닫습니다"):
            return 0
        why = run.fist()
        if why:
            print("멈춤:", why)
            return 1
    if keep:
        PLACE.write_text(json.dumps({"at": time.strftime("%F %T"), "joints": np.asarray(run.arm.joints(), float).tolist()}), encoding="utf-8")
    if not ask("닫은 손가락 끝이 충전기 윗면 가운데 위에 있고, 멀티탭 플러그가 벽에서 빠져 있고, 비상정지 옆에 있고, 근처에 손이 없습니까? 닿을 때까지 천천히 내려갑니다 (30초쯤)"):
        return 0
    zero, legs = np.asarray(run.arm.force(), float), []
    links = run.c["limits"]["links"]
    for _ in range(5):                                         # 닿은 줄 알고 섰다가 아니면 이어서 내려간다
        gone = high - joint_path.pose(run.arm.joints(), links)[0][2]
        if gone > REACH - 0.001:
            break
        why = run.push(NEAR - gone if gone < NEAR - 0.001 else REACH - gone, TOUCH_N, zero, DROP if gone < NEAR - 0.001 else TIP)
        if why:
            break
        if run.touched:
            real = run.settled(zero)
            if real >= REAL_N:
                break
            print(f"  닿은 것이 아닙니다 (서서 재니 {real:.1f}N). 이어서 내려갑니다", flush=True)
            run.touched = run.pressed = False
    if why or not run.touched:
        print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else f"{(high - joint_path.pose(run.arm.joints(), links)[0][2]) * 100:.0f}cm를 내려가도 닿지 않았습니다. 충전기가 아래에 있는지 보세요. 로봇은 그 자리에 있습니다")
        return 1
    start = run.arm.rows[-1][1]
    flat = level(start, run.arm.rows[-1][2:5], zero)
    print(f"닿았습니다 (손끝 높이 {start * 1000:.0f}mm, 충전기 윗면 {flat * 1000:.1f}mm)")
    if before:
        print(compare(flat, before))
    if full is not None and steps:
        print(f"끝까지 {(flat - full) * 1000:.1f}mm 남았습니다 (손으로 끝까지 꽂아 잰 높이 {full * 1000:.1f}mm. 멀티탭을 옮겼으면 맞지 않습니다)")
    if tall is not None and full is not None and not -0.003 <= flat - full <= tall:
        print(f"누르지 않음: 충전기 윗면이 있을 높이가 아닙니다 (끝까지 {(flat - full) * 1000:.1f}mm, 곧게 섰으면 {tall * 1000:.0f}mm 안)")
        steps = ()
    for n in steps:
        if not ask(f"손가락이 충전기 윗면 가운데에 있고, 아직 덜 들어갔습니까? {n:.0f}N까지 누릅니다 (다 들어갔거나 치우쳤으면 q)"):
            break
        why = run.push(0.019, n, zero, GENTLE if n > STEPS[-1] else TIP)
        got = read(run.arm.rows, zero)
        deep = (start - run.arm.rows[-1][1]) * 1000
        legs.append({"limit_n": n, "why": why, "touched": run.touched, "from_touch_mm": round(deep, 1), **got, "rows": list(run.arm.rows)})
        print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else f"{n:.0f}N: 닿은 자리에서 {deep:.1f}mm 내려감, 가장 큰 힘 {got['peak_n']}N", flush=True)
        if not why and run.touched:
            end = run.arm.rows[-1]
            why = run.rest(zero, float(np.linalg.norm(np.asarray(end[2:5]) - zero)))
            if why:
                print(f"멈춤: {why}. 로봇은 그 자리에 있습니다")
        if why or not run.touched:
            break
        if full is not None:
            left = (level(end[1], end[2:5], zero) - full) * 1000
            print(f"  끝까지 {left:.1f}mm 남음" if left > 1.0 else "  끝까지 들어간 높이입니다. 더 누르지 않습니다")
            if left <= 1.0:
                break
    if rock and not why and len(legs) == len(steps) and legs[-1]["touched"] and (full is None or level(end[1], end[2:5], zero) - full > 0.001):
        why = sides(run, ask, zero, legs, start, full)
        if why:
            print(f"멈춤: {why}. 로봇은 그 자리에 있습니다")
    said = tell("눈으로 본 것을 적어 주세요 (예: 끝까지 들어감 / 안 들어감 / 기울었음): ")
    if keep:
        save({"at": time.strftime("%F %T"), "way": "sides" if rock else "top" if steps else "touch", "zero": zero.tolist(), "touch_z": start, "flat_z": round(flat, 5), "legs": legs, "person": said})
    if why:
        print("왜 멈췄는지 보기 전에는 다시 움직이지 마세요")
        return 1
    if ask("닫은 채로 곧게 위로 올라갈까요? (10cm, 출발한 높이까지만)"):
        why = run.leave(zero, high)
        print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else "올라왔습니다")
    return 1 if why else 0


def up(run: Push, last: dict | None, ask) -> int:
    """닿은 채로 끝난 자리에서 올라간다. last: 그때의 기록 (닿기 전의 힘을 안다)."""
    q = np.asarray(run.arm.joints(), float)
    z = joint_path.pose(q, run.c["limits"]["links"])[0][2]
    if last is None or run.arm.width() > SHUT or abs(z - (last["legs"][-1]["rows"][-1][1] if last["legs"] else last["touch_z"])) > 0.003:
        print("바로 전에 닿은 채로 끝난 자리가 아니에요. 펜던트로 올려 주세요")
        return 1
    pts = run.way(UP)
    why = "팔이 닿지 않아요" if not pts else joint_path.check(q, pts, run.c["limits"])
    if why:
        print("올라갈 길이 없어요:", why)
        return 1
    if not ask(f"비상정지 옆에 있고 근처에 손이 없습니까? 닫은 채로 곧게 위로 10cm 올라갑니다 (높이 {z * 1000:.0f} → {(z + UP) * 1000:.0f}mm)"):
        return 0
    why = run.leave(last["zero"], z + UP)
    print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else "올라왔습니다")
    return 1 if why else 0


def at_home(run: Push) -> bool:
    return bool(np.abs(np.asarray(run.arm.joints(), float) - run.c["start_joints"]).max() <= run.c["loop"]["start_tol"])


def homeward(q, cfg: dict):
    """q에서 홈까지 [곧게 올라가며 당기기, 홈으로]. 움직이지 않는다. 안 되면 이유(글)."""
    up = rise(q, cfg)
    if up is None:
        return "여기서는 위로 올라갈 수 없어요. 펜던트로 곧게 위로 더 올려 주세요 (손끝 37cm 위)"
    legs = [list(p) for p in up]
    legs.append(list(joint_path.split(legs[-1][-1] if legs else q, [cfg["start_joints"]], cfg["limits"]["first_jump"] * 0.9)[1:]))
    return bad(q, legs, cfg) or legs


def bad(q, legs: list, cfg: dict) -> str:
    """길 전체의 관절, 높이, 벽 검사. 괜찮으면 ""."""
    for p in legs:
        why = joint_path.check(q, p, cfg["limits"]) or ("side" in cfg and side_pick.guard(q, p, cfg)) or ""
        if why:
            return why
        q = p[-1]
    return ""


def travel(run: Push, legs: list, text: str) -> str:
    """검사한 길을 천천히 간다. 힘 한계는 평소 그대로."""
    def todo():
        old = run.c
        run.force0 = np.asarray(run.arm.force(), float)
        run.c = {**old, "speed": {**old["speed"], **TRAVEL}}
        try:
            for p in legs:
                time.sleep(run.c["loop"]["settle_s"])          # 앞 구간이 서면서 튄 힘이 가라앉은 뒤에 출발한다 (실물 2026-12-29: 마지막 구간을 막 출발하다 헛멈춤)
                run._go(p, text)
        finally:
            run.c = old
    run.r.trace.clear()
    return run._do(todo)


def home(run: Push, ask, keep: bool = False) -> int:
    """처음 위치로. 닿아 있거나 낮으면 움직이지 않는다."""
    q, links = np.asarray(run.arm.joints(), float), run.c["limits"]["links"]
    if at_home(run):
        print("처음 위치에 있습니다")
    else:
        p = joint_path.pose(q, links)[0]
        legs = f"너무 낮아요 ({p[2] * 1000:.0f}mm). 먼저 --up이나 펜던트로 곧게 {HIGH * 1000:.0f}mm 위까지 올려 주세요" if p[2] < HIGH else homeward(q, run.c)
        if isinstance(legs, str):
            print("움직이지 않음:", legs)
            return 1
        if not ask(f"비상정지 옆에 있고, 팔 근처에 사람과 물건이 없습니까? 처음 위치로 갑니다 (지금 손끝 {p[0] * 1000:.0f}, {p[1] * 1000:.0f}, {p[2] * 1000:.0f}mm)"):
            return 0
        why = travel(run, legs, "처음 위치로")
        if keep:
            save({"at": time.strftime("%F %T"), "way": "home", "why": why, "trace": run.r.trace})
        if why or not at_home(run):
            print(f"멈춤: {why or '처음 위치에 도착하지 못했어요'}. 로봇은 그 자리에 있습니다")
            return 1
        print("처음 위치에 왔습니다")
    if run.arm.width() <= SHUT and ask("그리퍼가 닫혀 있습니다. 빈손이면 엽니다 (다른 프로그램은 열린 채로 시작합니다)"):
        run.arm.open_gripper()
    return 0


def place(run: Push, goal, ask) -> int:
    """시작했던 관절 자세로 돌아간다. 지금도 거기도 충전기보다 충분히 높을 때만 (내려가며 가지 않는다). 홈에서는 거기서 홈으로 가는 길을 거꾸로."""
    links, q, goal = run.c["limits"]["links"], np.asarray(run.arm.joints(), float), np.asarray(goal, float)
    if at_home(run):
        return come(run, goal, ask)
    a, b = joint_path.pose(q, links)[0], joint_path.pose(goal, links)[0]
    pts = list(joint_path.split(q, [goal], 0.05)[1:])
    low = min(joint_path.pose(p, links)[0][2] for p in joint_path.split(q, [goal], 0.005))
    why = f"너무 낮아요 ({low * 1000:.0f}mm). 펜던트로 곧게 {HIGH * 1000:.0f}mm 위까지 올려 주세요" if low < HIGH else ""
    why = why or ("너무 멀어요 (15cm까지)" if np.linalg.norm(b - a) > 0.15 or np.abs(goal - q).max() > 0.6 else "") or joint_path.check(q, pts, run.c["limits"])
    if why:
        print("움직이지 않음:", why)
        return 1
    print(f"지금 ({a[0] * 1000:.0f}, {a[1] * 1000:.0f}, {a[2] * 1000:.0f}) → ({b[0] * 1000:.0f}, {b[1] * 1000:.0f}, {b[2] * 1000:.0f})mm, {np.linalg.norm(b - a) * 1000:.0f}mm 이동, 가장 낮은 곳 {low * 1000:.0f}mm")
    if not ask("비상정지 옆에 있고, 팔 근처에 사람과 물건이 없습니까? 천천히 옮깁니다"):
        return 0

    def todo():
        old = run.c
        run.force0 = np.asarray(run.arm.force(), float)
        run.c = {**old, "force": dict.fromkeys(old["force"], 8.0), "speed": {**old["speed"], "joint": 0.1, "low": {**old["speed"]["low"], "tip": 0.02}}}
        try:
            run._go(pts, "시작한 자리로")
        finally:
            run.c = old
    why = run._do(todo)
    print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else "왔습니다. 손가락이 충전기 바로 위인지 눈으로 보세요")
    return 1 if why else 0


def back(run: Push, ask, keep: bool = False) -> int:
    """누르기가 끝난 뒤. 위로 올라와 있을 때만 홈으로 갈지 묻는다."""
    return home(run, ask, keep) if joint_path.pose(run.arm.joints(), run.c["limits"]["links"])[0][2] >= HIGH else 0


def come(run: Push, goal, ask) -> int:
    """홈 → 누르기를 시작한 자리."""
    q, z = np.asarray(run.arm.joints(), float), joint_path.pose(goal, run.c["limits"]["links"])[0]
    legs = homeward(goal, run.c) if z[2] >= HIGH else f"너무 낮은 자리예요 ({z[2] * 1000:.0f}mm)"
    if not isinstance(legs, str):
        ends = [goal, *(p[-1] for p in legs[:-1])]
        legs = [[*reversed(p[:-1]), a] for a, p in zip(ends, legs)][::-1]
        why = bad(q, legs, run.c)
        legs = why or legs
    if isinstance(legs, str):
        print("움직이지 않음:", legs)
        return 1
    if not ask(f"비상정지 옆에 있고, 팔 근처에 사람과 물건이 없습니까? 처음 위치에서 누를 자리 위 ({z[0] * 1000:.0f}, {z[1] * 1000:.0f}, {z[2] * 1000:.0f})mm로 갑니다"):
        return 0
    why = travel(run, legs, "누를 자리로")
    print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else "왔습니다. 손가락이 충전기 바로 위인지 눈으로 보세요")
    return 1 if why else 0


def upright(q, links):
    """손끝 자리와 손가락 방향은 그대로, 그리퍼만 바닥과 수직인 관절. 닿지 않으면 None."""
    p, r = joint_path.frame(q, links)
    t = math.atan2(r[1, 0], r[0, 0])
    return joint_path.reach(q, p, np.array([[math.cos(t), math.sin(t), 0], [math.sin(t), -math.cos(t), 0], [0, 0, -1.0]]), links)


def notes() -> list:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("*.json"))]


def answer(text: str) -> str:
    """미리 눌린 키는 버리고 새로 적은 것만 받는다."""
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(text).strip()


def trial(run: Push, far: float, limit: float, ask, tell, keep: bool = True) -> int:
    why = ready(run, far)
    if why:
        print("누르지 않음:", why)
        return 1
    lo, hi = run.c["things"]["adapter"]["hold"]
    if not lo <= run.arm.width() <= hi:
        if run.arm.width() < run.c["gripper"]["open_min"]:
            print("그리퍼가 충전기를 잡은 폭도, 연 폭도 아니에요. 확인해 주세요")
            return 1
        if not ask("멀티탭 플러그를 벽에서 뺐고, 충전기가 손가락 사이에 있고, 손을 뺐습니까? 그리퍼를 닫습니다"):
            return 0
        why = run.grab()
        if why:
            print("멈춤:", why)
            return 1
    print(f"닫은 폭 {run.arm.width() * 1000:.1f}mm. 윗면에서 손끝까지 거리를 표시해 두면 미끄러졌는지 볼 수 있습니다")
    if not ask(f"비상정지 옆에 있고, 멀티탭 플러그가 빠져 있고, 근처에 손이 없습니까? 최대 {far * 1000:.0f}mm를 {limit:.0f}N까지 누릅니다"):
        return 0
    why = run.push(far, limit)
    got = read(run.arm.rows) if len(run.arm.rows) > 1 else {}
    print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else f"{'힘 한계에 닿아 섰습니다' if run.touched else '정한 만큼 다 내려갔습니다'}: 손끝이 {got['deep_mm']}mm 내려감 (손과 충전기가 휘는 것까지), 가장 큰 힘 {got['peak_n']}N, 들어가는 동안 {got['slide_n']}N", flush=True)
    for k, v in got.get("by_mm", {}).items():
        print(f"  {k:2d}~{k + 1}mm  {v:5.1f}N  " + "#" * int(v * 2))
    said = tell("눈으로 본 것을 적어 주세요 (예: 끝까지 들어감 / 덜 들어감 5mm / 손에서 2mm 미끄러짐): ")
    if keep:
        save({"at": time.strftime("%F %T"), "limit_n": limit, "why": why, "touched": run.touched, "width_mm": round(run.arm.width() * 1000, 1), **got, "person": said, "rows": run.arm.rows})
    if why:
        print("왜 멈췄는지 보기 전에는 다시 움직이지 마세요")
        return 1
    if ask("그리퍼를 열고 곧게 위로 10cm 올라갈까요?"):
        why = run.free()
        print(f"멈춤: {why}. 로봇은 그 자리에 있습니다" if why else "올라왔습니다. 팔은 여기 있습니다")
    return 1 if why else 0


def save(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    print("남김:", f)


def mock_run(rub: float = 9.0, left: float = 0.010):
    """left만큼 덜 꽂힌 충전기를 손가락 사이에 둔 가짜 팔. rub: 들어가는 데 드는 힘 (N)."""
    import plug_trial
    from bedside_robot import plug, top_pick
    cfg, arm, thing = plug_trial.table("socket", rub=rub, hole=(0.0, 0.0))
    s = plug.spot_of(thing, "socket")
    q = top_pick.plan(s, thing, cfg).legs["near"][-1]
    arm.q = joint_path.line(q, [s.x, s.y, s.z + left], arm.links)[-1]
    arm.bodies[0].up += left
    return Push(cfg, arm)


def mock_top(need: float = 18.0, left: float = 0.012, rub: float = 5.0, jam: float | None = None, bite: float = 0.0008):
    """충전기 10cm 위의 가짜 팔. need: 덮개가 열리는 힘, left: 그 뒤에 더 들어갈 깊이, rub: 들어가는 동안의 힘.
    jam: 다 들어가기 이만큼 전에 걸린다. 그 뒤로는 앞과 다른 쪽을 20N 넘게 누를 때마다 bite만큼만 들어간다 (그렇다고 가정한 것이지 실물이 그런지는 모른다)."""
    from bedside_robot.act_mock import MockJointArm
    cfg, arm, _ = mock_run_parts()

    class Pressed(MockJointArm):
        top, full, open, side, mid = 0.0, 0.0, False, 0, None

        def force(self):
            at, r = joint_path.frame(self.joints(), cfg["limits"]["links"])
            p, off = at[2], float((at - self.mid) @ r[:, 1]) if self.mid is not None else 0.0
            if abs(off) > 0.0205 + 0.0105:                    # 윗면을 벗어났다
                return np.zeros(3)
            if jam is not None and self.top <= self.full + jam + 1e-9:
                f, side = max(0.0, self.top - p) * 13000.0, int(np.sign(off)) if abs(off) > 0.003 else 0
                if f > 20.0 and side and side != self.side:
                    self.side, self.top = side, max(self.full, self.top - bite)
                return np.array([0.0, 0.0, max(0.0, self.top - p) * 13000.0])
            f, most = max(0.0, self.top - p) * 13000.0, rub if self.open else need       # 1mm에 13N: 실물 2026-12-29
            if f > most and self.top > self.full:
                self.open, self.top = True, max(self.full + (jam or 0.0), p + rub / 13000.0)
                f = max(0.0, self.top - p) * 13000.0
            return np.array([0.0, 0.0, f])

        def wrench(self):
            return np.r_[self.force(), np.zeros(3)]

        def start_path(self, points, seconds):
            super().start_path(points, seconds)
            self.path = joint_path.split(self.path[0], points, 0.0002)       # 한 칸이 크면 한 번에 몇 N씩 뛴다
    a = Pressed(arm.q, fast=10)
    a.mid = joint_path.pose(a.q, cfg["limits"]["links"])[0]
    z = a.mid[2]
    a.top, a.full = z - 0.080, z - 0.080 - left
    return Push(cfg, a)


def mock_run_parts():
    """(설정, 충전기를 쥐는 자리에서 10cm 위의 가짜 팔, 물건 설정)"""
    run = mock_run()
    arm, thing = run.arm.arm, run.c["things"]["adapter"]
    arm.q = np.asarray(run.way(UP)[-1], float)
    return run.c, arm, thing


def number(text: str) -> float:
    v = float(text)
    if not 2.0 <= v <= MOST_N:
        raise argparse.ArgumentTypeError(f"2~{MOST_N:.0f}N만 됩니다")
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--top", action="store_true")
    ap.add_argument("--to30", action="store_true")
    ap.add_argument("--sides", action="store_true")
    ap.add_argument("--find", action="store_true")
    ap.add_argument("--touch", action="store_true")
    ap.add_argument("--up", action="store_true")
    ap.add_argument("--place", action="store_true")
    ap.add_argument("--upright", action="store_true")
    ap.add_argument("--home", action="store_true")
    ap.add_argument("--limit", type=number, default=8.0, help="멈추라고 하는 힘 (N)")
    ap.add_argument("--mm", type=float, default=19.0, help="가장 많이 내려갈 거리. 핀 길이 19mm까지")
    a = ap.parse_args()
    far = min(max(a.mm, 1.0), 19.0) / 1000
    if a.mock and a.top and a.sides:
        m = mock_top(jam=0.003)
        return top(m, lambda t: print(t, "→ 예") or True, lambda t: "모의", keep=False, full=m.arm.arm.full, rock=True)
    if a.mock and a.top:
        return top(mock_top(), lambda t: print(t, "→ 예") or True, lambda t: "모의", keep=False)
    if a.mock:
        return trial(mock_run(), far, a.limit, lambda t: print(t, "→ 예") or True, lambda t: "모의", keep=False)
    import real_trial as rt
    from bedside_core.config import config_path, load_config
    from fetch_server import thing_config, zones
    rt.warn_zones()
    cfg = zones(thing_config("adapter", moves=False), "real")          # 승인 전의 값을 재는 프로그램이다. 관절·높이 검사는 그대로 하고, 누르기 전에 사람에게 묻는다
    arm = rt.connect(cfg, load_config(config_path(ROOT, "real.yaml")))
    arm.g.g["force_n"], arm.speed = cfg["things"]["adapter"]["force_n"], cfg["speed"]
    watch = rt.Watch(lambda: (None, 0.0))
    run = Push(cfg, arm, watch, lambda s: print("  " + s, flush=True))
    if a.check:
        why = ready(run, REACH, 0.0) if a.top or a.touch else ready(run, far)
        print(why or "누를 수 있는 자세입니다. 로봇은 움직이지 않았습니다")
        return 1 if why else 0
    with watch:
        if a.home:
            return home(run, rt.ask, True)
        if a.place:
            if not PLACE.exists():
                print("돌아갈 자리가 이 PC에 없어요 (전에 이 PC에서 --top이나 --touch를 한 자리다). 처음이면 사람이 팔을 손으로 끌어 충전기 위에 둡니다")
                return 1
            goal = json.loads(PLACE.read_text(encoding="utf-8"))["joints"]
            goal = upright(goal, cfg["limits"]["links"]) if a.upright else goal
            if goal is None:
                print("수직으로 세울 수 없는 자리예요")
                return 1
            return place(run, goal, rt.ask)
        if a.up:
            return up(run, next((d for d in reversed(notes()) if "touch_z" in d), None), rt.ask)
        if a.touch:
            old = [d for d in notes() if d.get("way") in ("top", "sides") and d["legs"]]
            code = top(run, rt.ask, answer, steps=(), before=old[-1] if old else None)
            if not code:
                print("손으로 끝까지 꽂고 잰 것이면 위의 '충전기 윗면' 높이를 m로 top.yaml adapter.plug.full에 적으세요 (지금 "
                      f"{cfg['things']['adapter']['plug'].get('full')}). 적기 전에는 plug_trial.py --press와 통합 프로그램이 전 값을 씁니다")
            return code or back(run, rt.ask, True)
        if a.top:
            if a.find and not rt.ask("펜던트에서 멀티탭 둘레에만 충돌 감도 축소 영역을 켰고, 바꾸기 전 값을 적어 두었고, 끝나면 끌 것입니까?"):
                return 0
            old = [d for d in notes() if d.get("way") == "touch"]
            return top(run, rt.ask, answer, steps=FIND if a.find else (*STEPS, HARD) if a.to30 else STEPS, full=old[-1]["flat_z"] if old else None, rock=a.sides and not a.find) or back(run, rt.ask, True)
        if a.again and again(run, rt.ask):
            return 1
        return trial(run, far, a.limit, rt.ask, answer)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                             # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다. 팔은 이미 서 있다
