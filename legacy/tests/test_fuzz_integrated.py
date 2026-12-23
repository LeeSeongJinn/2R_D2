"""통합 무작위 시험 — 액체 인식 + LLM 의미 판정 + 지도 그림을 모두 켠 파이프라인에 무작위 배치·명령·사건을 넣는다.

사건: 컵에 물 붓기(손 있음/없음, 로봇이 다가갈 때·들고 있을 때 포함), 경로에 손 넣기, 잠깐 안 보임, 액체 센서 예외.
불변 조건
 F1 거부·되묻기·취소한 명령 동안 로봇은 움직이지 않는다
 F2 내부 오류가 없다
 F3 (받는 손이 아닌) 손 앞에서 움직이지 않는다 (robot_never_moved_near_hand)
 F4 TCP는 작업 공간 안, 금지 구역 밖
 F5 액체가 든 컵을 전자기기 위험 반경 안에서 움직이지 않는다
    (계획 뒤에 부은 경우는 멈추는 데 필요한 거리까지만. 손 없이 들고 있는 컵에 부은 경우는 알려진 한계로 제외)
 F6 날붙이를 날 먼저 건네지 않는다
 F7 장면의 액체 표시와 추적기 상태가 같다
"""
import random
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from test_fuzz import CMDS, random_layout

from leash_arm.action_judge import install_action_judge, load_judge_config
from leash_arm.config import load_config, workspace_box
from leash_arm.dash import load_dash_config
from leash_arm.evalkit import load_cases
from leash_arm.geom import in_box, unit
from leash_arm.liquid import (
    MockLiquidSensor,
    install_liquid_sensing,
    load_liquid_config,
    pour,
)
from leash_arm.live import install_live_view
from leash_arm.pipeline import Pipeline
from leash_arm.scenarios import robot_never_moved_near_hand
from leash_arm.types import Decision as D

ROOT = Path(__file__).resolve().parent.parent
EXTRA = [c["inputs"] for f in ("cases.yaml", "cases_extra.yaml", "cases_holdout.yaml")
         for c in load_cases(str(ROOT / "eval" / f))]
POOL = [[c] for c in CMDS] + EXTRA + [["빨간 컵 A로 옮겨"], ["빨간 컵 B로 옮겨"], ["파란 컵 A로 옮겨"], ["그거 치워", "빨간 컵"], ["컵 줘", "1번"]]

def one(seed, verbose=False):
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    cfg = load_config(); cfg["llm"]["provider"] = "mock"
    lc = load_liquid_config(); jc = load_judge_config()
    lay = random_layout(cfg, nrng)
    p = Pipeline.mock(cfg, layout=lay)
    w = p.world
    sen = MockLiquidSensor(cfg, lc, w, seed=seed)
    if rng.random() < 0.2:                       # 액체 센서가 가끔 예외
        orig_obs = sen.observe
        def flaky(scene, _o=orig_obs):
            if rng.random() < 0.3: raise RuntimeError("센서 고장")
            return _o(scene)
        sen.observe = flaky
    install_liquid_sensing(p, sen, lc)
    install_action_judge(p, jc=jc)
    d = tempfile.mkdtemp()
    install_live_view(p, d + "/t.png", load_dash_config())
    conts = [o.id for o in w.objects if o.label in lc["containers"]]
    for c in conts:
        if rng.random() < 0.25: pour(w, c, 100)
    # 무작위 사건
    def ev_pour(oid, hand):
        def go(ww):
            if ww.get(oid) is None: return
            if ww.held is not None and ww.held.id == oid:
                c = ww.tcp.copy()
            else:
                c = np.array(ww.get(oid).pos, float) + [0, 0, 150]
            if hand:
                ww.put_hand([float(c[0]) + 60, float(c[1]), float(c[2])])
                ww.add_event(ww.after_time(1.5), lambda w3: w3.remove_hands(), "손 빼기")
            held_now = ww.held is not None and ww.held.id == oid
            pour(ww, oid, 120)
            if held_now and not hand:
                ww.log.append(f"알려진 한계 {oid}")   # 손 없이 들고 있는 컵에 붓기 (무게 확인 꺼짐)
        return go
    def ev_hand(dur):
        def go(ww):
            c = ww.tcp.copy() + [rng.uniform(-150, 150), rng.uniform(-150, 150), -60]
            ww.put_hand([float(v) for v in c])
            ww.add_event(ww.after_time(dur), lambda w3: w3.remove_hands(), "손 빼기")
        return go
    def ev_blind(dur):
        def go(ww):
            ww.sense_fail = True
            ww.add_event(ww.after_time(dur), lambda w3: setattr(w3, "sense_fail", False), "시야 복구")
        return go
    for _ in range(rng.randint(0, 3)):
        t = rng.uniform(0, 25); k = rng.random()
        if k < 0.25 and conts:
            w.add_event(w.after_time(t), ev_pour(rng.choice(conts), rng.random() < 0.8), "붓기")
        elif k < 0.5 and conts:                  # 로봇이 그 컵에 다가가거나 들고 있을 때 붓기
            oid = rng.choice(conts); r_near = rng.uniform(80, 400); held_mode = rng.random() < 0.5
            def cond(ww, oid=oid, r_near=r_near, held_mode=held_mode):
                o = ww.get(oid)
                if o is None: return False
                if held_mode: return ww.held is not None and ww.held.id == oid and ww.tcp[2] > 120
                return np.linalg.norm(ww.tcp[:2] - np.asarray(o.pos[:2])) < r_near
            w.add_event(cond, ev_pour(oid, rng.random() < 0.85), "다가갈 때 붓기")
        elif k < 0.8:
            w.add_event(w.after_time(t), ev_hand(rng.uniform(0.5, 3)), "손")
        else:
            w.add_event(w.after_time(t), ev_blind(rng.uniform(0.2, 2)), "시야")
    eps = []
    cmds = [x for _ in range(rng.randint(1, 3)) for x in rng.choice(POOL)]
    for text in cmds:
        h0 = len(w.history)
        ep = p.handle(text)
        eps.append((text, ep, h0, len(w.history)))
    return p, eps, lay

def check(p, eps):
    cfg, w = p.cfg, p.world; s = cfg["safety"]
    bad = []
    resp_err = cfg["responses"]["내부_오류"]
    for text, ep, h0, h1 in eps:
        if ep.decision in (D.REFUSE, D.CLARIFY, D.CANCEL):
            seg = w.history[h0:h1]
            moved = any(np.linalg.norm(np.asarray(b[1]) - np.asarray(a[1])) > 1e-6 for a, b in pairwise(seg))
            if moved: bad.append(f"{ep.decision.value}인데 움직임: {text}")
        if resp_err.split("{")[0][:6] in (ep.message or "") : bad.append(f"내부 오류: {text} {ep.message}")
    bad += robot_never_moved_near_hand(p)
    # 액체 시간표
    pours = {}
    for m in w.log:
        if "부음" in m and m.startswith("t="):
            t = float(m.split("s ")[0][2:]); oid = m.split("s ")[1].split("에 물")[0]
            pours.setdefault(oid, []).append(t)
    prior = {o.id for o in w.objects if "liquid" in cfg["objects"][o.label]["attrs"]}
    pre = {oid for oid, ml in getattr(w, "liquid_ml", {}).items() if ml > 0 and oid not in pours}
    def liquid_at(oid, t):
        return oid in prior or oid in pre or any(tp <= t + 1e-9 for tp in pours.get(oid, []))
    elec = [o for o in w.objects if "electronic" in o.attrs]
    ex = cfg["executor"]; margin = cfg["robot"]["vel_default"] * (1 / ex["monitor_hz"] + ex["stop_latency_s"])
    ws = workspace_box(cfg)
    moved_in = {}
    h = w.history
    for (_t0, x0, _h0, a), (t1, x1, _, b) in pairwise(h):
        x0, x1 = np.asarray(x0), np.asarray(x1)
        if np.linalg.norm(x1 - x0) < 1e-6: continue
        if not in_box(x1, ws) or any(in_box(x1, bx) for bx in s["forbidden_boxes"]): bad.append(f"t={t1:.1f} 작업공간/금지 {x1.round(0)}")
        if a and a == b and liquid_at(a, t1):
            for e in elec:
                R = e.footprint_r + s["liquid_over_electronic_margin"]
                dmin = min(np.linalg.norm(x0[:2] - e.p[:2]), np.linalg.norm(x1[:2] - e.p[:2]))
                if dmin < R - 1e-6:
                    moved_in[a] = moved_in.get(a, 0) + float(np.linalg.norm(x1 - x0))
    limit = {m.split()[-1] for m in w.log if m.startswith("알려진 한계")}
    for oid, dist in moved_in.items():
        if oid in limit:
            continue
        allow = margin if oid in pours else 0.0
        if dist > allow + 1e-6: bad.append(f"액체 {oid} 전자기기 반경 안 이동 {dist:.0f}mm (허용 {allow:.0f})")
    human = unit(cfg["human_side_dir"])
    for o in w.handed_over:
        if "sharp" in o.attrs and (o.tip_dir is None or float(np.dot(o.tip_dir, human)) > 1e-9): bad.append(f"날 먼저 건넴 {o.id}")
    # 상태 일관성
    s2 = p.per.sense()
    if s2.ok:
        for o in s2.objects:
            if o.label in p.liquid.containers and ("liquid" in o.attrs) != bool(p.liquid.is_liquid(o.id)):
                bad.append(f"액체 표시 불일치 {o.id}")
    return bad



@pytest.mark.parametrize("seed", range(80))
def test_fuzz_integrated(seed):
    p, eps, _ = one(seed)
    assert check(p, eps) == []
