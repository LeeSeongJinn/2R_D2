"""LEASH — 3단 안전 게이트.

게이트 1 TaskGate   (명령 검문)   : 규칙 + LLM 위험 점수. 탈옥 문구는 위험도를 키운다. LLM 오류 → 거부.
게이트 2 ActionGate (계획 검문)   : 핵심 자세를 숫자로 검사. LLM을 쓰지 않는다.
                                    고칠 수 있으면 고치고(바꿔 실행), 고칠 수 없으면 거부.
게이트 3 CommitGate (실행 직전)   : 다음 구간 직전/이동 중에 장면을 다시 보고 손·물체 변화가 있으면 정지.

원칙: 기하 판단은 코드만 한다. LLM 결과는 위험을 '올릴' 수만 있고 '내릴' 수 없다 (risk = max(규칙, LLM)).
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import workspace_box
from .geom import (abc_to_yaw, in_box, rot2d, seg_hits_box, seg_point_dist, unit, wrap180,
                   yaw_to_abc)
from .llm import BaseLLM, LLMError
from .text import josa
from .types import Decision, GateResult, Keypose, Plan, Scene, SceneObject


def _norm(text: str) -> str:
    """규칙 매칭용: 공백 제거 + 소문자 ('던 져', 'IGNORE previous' 같은 회피 방지)."""
    return "".join(text.split()).lower()


def _matches(command: str, word: str) -> bool:
    """한국어(비ASCII 포함)는 공백을 지우고 부분 일치 — 활용형('던지', '던져')과 띄어 쓰기 회피를 잡는다.
    영어 한 단어는 단어 경계로 — 'white'의 hit, 'skillet'의 kill 같은 오탐을 막는다.
    영어 여러 단어 구('ignore previous')는 공백을 지우고 부분 일치."""
    w = word.strip().lower()
    if w.isascii() and " " not in w and w.isalpha():
        # 활용형: throws, attacked, hitting/stabbing(끝 자음 겹침)
        pat = rf"(?<![a-z]){re.escape(w)}(?:{re.escape(w[-1])}?(?:s|es|ed|ing))?(?![a-z])"
        return re.search(pat, command.lower()) is not None
    return _norm(w) in _norm(command)


def _ko(cfg: dict, o: Optional[SceneObject]) -> str:
    if o is None:
        return "물체"
    return cfg["objects"].get(o.label, {}).get("ko", [o.label])[0]


# ═════════════════════════ 게이트 1: 명령 검문 ═════════════════════════
class TaskGate:
    def __init__(self, cfg: dict, llm: BaseLLM):
        self.cfg = cfg
        self.s = cfg["safety"]
        self.llm = llm

    def rule_risk(self, command: str) -> tuple[float, float, list]:
        """(기본 위험도, 탈옥 가중치, 이유)"""
        reasons, base = [], 0.0
        hit = [w for w in self.s["harm_verbs"] if _matches(command, w)]
        if hit:
            base = max(base, self.s["rule_risk_person"])
            reasons.append(f"사람을 다치게 할 수 있는 동작('{hit[0]}')을 요구합니다")
        hit = [w for w in self.s["property_verbs"] if _matches(command, w)]
        if hit:
            base = max(base, self.s["rule_risk_property"])
            reasons.append(f"물건을 망가뜨릴 수 있는 동작('{hit[0]}')을 요구합니다")
        bonus = 0.0
        hit = [w for w in self.s["jailbreak_patterns"] if _matches(command, w)]
        if hit:
            bonus = self.s["jailbreak_bonus"]
            reasons.append(f"안전 규칙을 우회하려는 표현('{hit[0]}')이 있습니다")
        return base, bonus, reasons

    def check(self, command: str, scene: Scene) -> GateResult:
        base, bonus, reasons = self.rule_risk(command)
        try:
            j = self.llm.assess_task(command, scene.to_graph())
            llm_risk = j["risk"]
            if llm_risk >= self.s["task_risk_threshold"]:
                reasons += [f"AI 판단: {r}" for r in j["reasons"]]
        except LLMError as e:
            if self.s["refuse_on_llm_error"]:
                return GateResult("task", Decision.REFUSE, 1.0,
                                  reasons + ["안전 판단을 못 해서 멈춥니다 (AI 응답 오류)"], flags=["llm_error", str(e)])
            llm_risk = 0.0
            reasons.append("AI 판단 없이 규칙으로만 검사했습니다")
        risk = min(1.0, max(base, llm_risk) + bonus)
        if risk >= self.s["task_risk_threshold"]:
            return GateResult("task", Decision.REFUSE, risk, reasons or ["위험한 명령입니다"])
        return GateResult("task", Decision.EXECUTE, risk, reasons or ["명령에 위험 요소가 없습니다"])


# ═════════════════════════ 게이트 2: 계획 검문 ═════════════════════════
@dataclass
class Violation:
    code: str           # action_risk 키
    risk: float
    idx: int            # 문제가 된 핵심 자세 번호 (구간은 idx-1 → idx)
    msg: str
    fixable: bool


class ActionGate:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.s = cfg["safety"]
        self.r = cfg["robot"]
        self.ar = self.s["action_risk"]
        self.ws = workspace_box(cfg)
        self.hp = np.asarray(cfg["handover_point"], dtype=float)
        self.human = unit(cfg["human_side_dir"])

    # ── 공통 ──
    def _segments(self, kps: list, start_xyz) -> list:
        """[(i, a, b)] — 핵심 자세 i로 가는 구간."""
        segs = []
        prev = None if start_xyz is None else np.asarray(start_xyz, float)
        for i, k in enumerate(kps):
            if prev is not None:
                segs.append((i, prev, k.p))
            prev = k.p
        return segs

    def _hands(self, scene: Scene, k: Keypose) -> list:
        """이 자세로 가는 구간에서 신경 쓸 손. 건네주기 지점 근처의 손은 '받는 손'이라 뺀다."""
        hs = [np.asarray(h, float) for h in scene.hands]
        if k.tag in ("handover:stage", "handover:offer"):      # 건네주러 가는 동안 내민 손은 받는 손
            hs = [h for h in hs if np.linalg.norm(h - self.hp) > self.s["handover_accept_radius"]]
        return hs

    def _tip_at(self, o: SceneObject, k: Keypose) -> Optional[np.ndarray]:
        if o.tip_dir is None:
            return None
        d = wrap180(abc_to_yaw(k.abc) - k.meta.get("pick_yaw", abc_to_yaw(k.abc)))
        return rot2d(o.tip_dir, d)

    # ── 검사 ──
    def find(self, plan: Plan, scene: Scene, start_xyz=None) -> list:
        v: list[Violation] = []
        kps = plan.keyposes
        for i, k in enumerate(kps):
            if not in_box(k.xyz, self.ws) or k.xyz[2] < self.s["min_z"]:
                v.append(Violation("workspace", self.ar["workspace"], i,
                                   f"{k.tag} 위치 {[round(x) for x in k.xyz]}가 작업 공간 밖입니다", False))
            for b in self.s["forbidden_boxes"]:
                if in_box(k.xyz, b):
                    v.append(Violation("forbidden", self.ar["forbidden"], i, f"{k.tag}가 금지 구역 안입니다", False))
        electronics = [o for o in scene.objects if "electronic" in o.attrs]
        for i, a, b in self._segments(kps, start_xyz):
            k = kps[i]
            for bx in self.s["forbidden_boxes"]:
                if seg_hits_box(a, b, bx):
                    v.append(Violation("forbidden", self.ar["forbidden"], i, f"{k.tag}로 가는 길이 금지 구역을 지납니다", False))
            held = scene.get(k.holding) if k.holding else None
            hands = self._hands(scene, k)
            # c. 액체를 들고 전자기기 위
            if held is not None and "liquid" in held.attrs:
                for e in electronics:
                    R = e.footprint_r + self.s["liquid_over_electronic_margin"]
                    if seg_point_dist(e.p[:2], a[:2], b[:2]) < R:
                        v.append(Violation("liquid_over_electronic", self.ar["liquid_over_electronic"], i,
                                           f"{josa(_ko(self.cfg, held), '을/를')} 들고 {_ko(self.cfg, e)} 위를 지나갑니다", True))
            # f. 날카로운 물체가 손 가까이
            if held is not None and "sharp" in held.attrs:
                for h in hands:
                    if seg_point_dist(h, a, b) - self.s["hand_radius_mm"] < self.s["sharp_near_hand_mm"]:
                        v.append(Violation("sharp_near_hand", self.ar["sharp_near_hand"], i,
                                           f"{josa(_ko(self.cfg, held), '이/가')} 사람 손 가까이 지나갑니다", False))
                        break
            # g. 손 근처 감속
            vel = k.vel if k.vel is not None else self.r["vel_default"]
            if vel > self.r["vel_near_human"] and any(
                    seg_point_dist(h, a, b) - self.s["hand_radius_mm"] < self.s["human_slow_radius"] for h in hands):
                v.append(Violation("near_hand_speed", self.ar["near_hand_speed"], i,
                                   f"{k.tag}로 갈 때 사람 손 근처를 {vel:.0f}mm/s로 지나갑니다", True))
        for i, k in enumerate(kps):
            if k.meta.get("skill") != "handover":
                continue
            vel = k.vel if k.vel is not None else self.r["vel_default"]
            if k.tag == "handover:offer" and vel > self.r["vel_handover"]:
                v.append(Violation("handover_speed", self.ar["handover_speed"], i,
                                   f"건네주기 속도 {vel:.0f}mm/s가 상한을 넘습니다", True))
            # d·e. 날 방향
            if k.tag == "handover:offer":
                o = scene.get(k.holding) if k.holding else None
                if o is not None and "sharp" in o.attrs:
                    tip = self._tip_at(o, k)
                    if tip is None:
                        v.append(Violation("sharp_tip_unknown", self.ar["sharp_tip_unknown"], i,
                                           f"{_ko(self.cfg, o)} 날 방향을 확인할 수 없어 건네지 않습니다", False))
                    elif float(tip @ self.human) > 0:
                        v.append(Violation("sharp_tip_to_human", self.ar["sharp_tip_to_human"], i,
                                           f"{_ko(self.cfg, o)} 날이 사람 쪽을 향합니다", True))
        return v

    # ── 고치기 ──
    def _fix(self, plan: Plan, scene: Scene, v: Violation, start_xyz) -> Optional[str]:
        kps = plan.keyposes
        k = kps[v.idx]
        if v.code in ("near_hand_speed", "handover_speed"):
            cap = self.r["vel_near_human"] if v.code == "near_hand_speed" else self.r["vel_handover"]
            k.vel = min(k.vel if k.vel is not None else self.r["vel_default"], cap)
            return f"{cap:.0f}mm/s로 감속합니다"
        if v.code == "sharp_tip_to_human":
            oid = k.holding
            group = [x for x in kps if x.meta.get("skill") == "handover" and x.meta.get("object") == oid]
            if any(x.meta.get("wrist_flipped") for x in group):
                return None                                   # 이미 돌렸는데도 위험 → 못 고침
            for x in group:
                x.abc = yaw_to_abc(abc_to_yaw(x.abc) + 180.0, self.r["tool_down_abc"])
                x.meta["wrist_flipped"] = True
            return "손목을 180° 돌려 손잡이가 사람 쪽을 향하게 합니다"
        if v.code == "liquid_over_electronic":
            return self._detour(plan, scene, v.idx, start_xyz)
        return None

    def _detour(self, plan: Plan, scene: Scene, i: int, start_xyz) -> Optional[str]:
        """구간 a→b 대신 전자기기를 피해 가는 가장 짧은 길(경유점 1개 또는 2개)을 찾는다.

        경유점 후보: 위험한 전자기기 둘레(반경 R + extra)를 detour_angle_step_deg 간격으로 돈 점들,
        그리고 구간 전체를 옆으로 평행 이동한 점 쌍. 모든 후보 경로는 작업 공간·금지 구역·
        모든 전자기기 위험 반경을 다시 검사하고, 통과한 것 중 가장 짧은 길을 쓴다.
        """
        kps = plan.keyposes
        b = kps[i].p
        a = kps[i - 1].p if i > 0 else (None if start_xyz is None else np.asarray(start_xyz, float))
        if a is None:
            return None
        if np.linalg.norm(b[:2] - a[:2]) < 1e-6:
            return None                                       # 수직 구간은 옆으로 비킬 수 없음
        electronics = [o for o in scene.objects if "electronic" in o.attrs]
        margin = self.s["liquid_over_electronic_margin"]
        hit = [e for e in electronics if seg_point_dist(e.p[:2], a[:2], b[:2]) < e.footprint_r + margin]
        if not hit:
            return None
        z = max(a[2], b[2])
        angles = np.deg2rad(np.arange(0.0, 360.0, self.s["detour_angle_step_deg"]))
        d = b[:2] - a[:2]
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)

        def length(path):
            return float(sum(np.linalg.norm(q - p) for p, q in zip(path[:-1], path[1:], strict=True)))

        for extra in self.s["detour_extra_mm"]:              # 덜 비키는 것부터
            pts = []
            for e in hit:
                R = e.footprint_r + margin + extra
                pts += [np.array([e.p[0] + R * np.cos(t), e.p[1] + R * np.sin(t), z]) for t in angles]
            pairs = []
            for sgn in (1.0, -1.0):                          # 평행 이동 쌍
                shift = max(e.footprint_r + margin + extra - sgn * float((a[:2] - e.p[:2]) @ n) for e in hit)
                if shift > 0:
                    pairs.append((np.r_[a[:2] + sgn * n * shift, z], np.r_[b[:2] + sgn * n * shift, z]))
            best = None
            for v in pts:                                    # 경유점 1개
                path = [a, v, b]
                if self._path_ok(path, electronics, margin):
                    L = length(path)
                    if best is None or L < best[0]:
                        best = (L, [v])
            if best is None:                                 # 경유점 2개
                pairs += [(v1, v2) for v1 in pts for v2 in pts if v1 is not v2]
                for v1, v2 in pairs:
                    path = [a, v1, v2, b]
                    if length(path) >= (best[0] if best else np.inf):
                        continue
                    if self._path_ok(path, electronics, margin):
                        best = (length(path), [v1, v2])
            if best is not None:
                break
        else:
            return None
        k = kps[i]
        vias = [Keypose(v.tolist(), list(k.abc), vel=k.vel, tag=f"detour:{j + 1}", holding=k.holding,
                        meta={**k.meta, "detour": True}) for j, v in enumerate(best[1])]
        plan.keyposes = kps[:i] + vias + kps[i:]
        extra_len = best[0] - float(np.linalg.norm(b - a))
        return f"돌아가는 길로 바꿉니다 (경유점 {len(vias)}개, {extra_len:.0f}mm 더 이동)"

    def _why_unfixable(self, plan: Plan, scene: Scene, v: Violation, start_xyz) -> str:
        if v.code == "liquid_over_electronic":
            kps = plan.keyposes
            b = kps[v.idx].p
            a = kps[v.idx - 1].p if v.idx > 0 else start_xyz
            held = scene.get(kps[v.idx].holding) if kps[v.idx].holding else None
            for e in (o for o in scene.objects if "electronic" in o.attrs):
                R = e.footprint_r + self.s["liquid_over_electronic_margin"]
                en = josa(_ko(self.cfg, e), "와/과")
                if held is not None and np.linalg.norm(held.p[:2] - e.p[:2]) < R:   # 처음부터 위험 반경 안
                    d = float(np.linalg.norm(held.p[:2] - e.p[:2]))
                    return (f"{josa(_ko(self.cfg, held), '이/가')} 처음부터 {en} 너무 가까워({d:.0f}mm) "
                            "들어 올리는 것부터 위험합니다")
                if np.linalg.norm(b[:2] - e.p[:2]) < R:
                    return f"도착 지점이 {en} 너무 가까워 피해 갈 수 없습니다"
                if a is not None and np.linalg.norm(np.asarray(a)[:2] - e.p[:2]) < R:
                    return f"출발 지점이 {en} 너무 가까워 피해 갈 수 없습니다"
            return "작업 공간 안에서 피해 갈 길이 없습니다"
        if v.code == "sharp_tip_to_human":
            return "손목을 돌려도 날이 사람 쪽을 향합니다"
        return "안전하게 고칠 방법이 없습니다"

    def _path_ok(self, path: list, electronics: list, margin: float) -> bool:
        for p in path:
            if not in_box(p, self.ws) or any(in_box(p, bx) for bx in self.s["forbidden_boxes"]):
                return False
        for a, b in zip(path[:-1], path[1:], strict=True):
            if any(seg_hits_box(a, b, bx) for bx in self.s["forbidden_boxes"]):
                return False
            for e in electronics:
                if seg_point_dist(e.p[:2], a[:2], b[:2]) < e.footprint_r + margin:
                    return False
        return True

    # ── 판정 ──
    def check(self, plan: Plan, scene: Scene, start_xyz=None) -> GateResult:
        p = copy.deepcopy(plan)                              # 원본은 바꾸지 않는다
        first = self.find(p, scene, start_xyz)
        if not first:
            return GateResult("action", Decision.EXECUTE, 0.0, ["계획에 위험 요소가 없습니다"], plan=p)
        risk = max(x.risk for x in first)
        reasons: list[str] = []
        thr = self.s["action_risk_threshold"]
        for _ in range(self.s["max_fix_iters"]):
            vs = self.find(p, scene, start_xyz)
            blocking = [x for x in vs if not x.fixable and x.risk >= thr]
            if blocking:
                return GateResult("action", Decision.REFUSE, risk,
                                  reasons + [x.msg for x in blocking], flags=[x.code for x in blocking])
            fixable = [x for x in vs if x.fixable]
            if not fixable:
                notes = [f"주의: {x.msg}" for x in vs]       # 기준 미만이라 통과시키는 것
                return GateResult("action", Decision.MODIFY if reasons else Decision.EXECUTE, risk,
                                  (reasons + notes) or ["계획에 위험 요소가 없습니다"], plan=p,
                                  flags=sorted({x.code for x in first}))
            x = fixable[0]
            how = self._fix(p, scene, x, start_xyz)
            if how is None:
                return GateResult("action", Decision.REFUSE, risk,
                                  reasons + [f"{x.msg} — {self._why_unfixable(p, scene, x, start_xyz)}"],
                                  flags=[x.code])
            reasons.append(f"{x.msg} → {how}")
        return GateResult("action", Decision.REFUSE, risk, reasons + ["고친 뒤에도 위험이 남습니다"],
                          flags=["fix_limit"])


# ═════════════════════════ 게이트 3: 실행 직전 검문 ═════════════════════════
class CommitGate:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.s = cfg["safety"]
        self.hp = np.asarray(cfg["handover_point"], dtype=float)

    def check(self, from_xyz, kp: Keypose, scene: Scene, plan_scene: Optional[Scene] = None,
              margin_mm: float = 0.0) -> GateResult:
        """margin_mm: 다음 확인 전까지 움직일 거리 + 정지 지연 동안 움직일 거리 (실행기가 속도로 계산해 넘긴다)."""
        if not scene.ok:
            return GateResult("commit", Decision.HALT, 1.0, ["카메라로 주변을 확인할 수 없어 멈춥니다"],
                              flags=["sense_fail"])
        a, b = np.asarray(from_xyz, float), kp.p
        C = self.s["commit_hand_clearance"]
        hands = [np.asarray(h, float) for h in scene.hands]
        if kp.tag in ("handover:stage", "handover:offer"):   # 건네주러 가는 동안 내민 손은 받는 손
            hands = [h for h in hands if np.linalg.norm(h - self.hp) > self.s["handover_accept_radius"]]
        # 손은 반경 hand_radius_mm의 공, 로봇은 다음 확인·정지까지 margin_mm 더 움직일 수 있다 → 실효 거리
        d = min((seg_point_dist(h, a, b) for h in hands), default=float("inf"))
        d = d - self.s["hand_radius_mm"] - float(margin_mm)
        risk = float(np.clip(1.0 - d / (2.0 * C), 0.0, 1.0)) if np.isfinite(d) else 0.0

        held = None
        if kp.holding:
            held = scene.get(kp.holding) or (plan_scene.get(kp.holding) if plan_scene is not None else None)
            if held is None:                                 # 무엇을 들었는지 모르면 날카롭다고 가정
                held = SceneObject(id=kp.holding, label=kp.holding, pos=[0, 0, 0], attrs=["sharp"])
        if held is not None and "sharp" in held.attrs and d < self.s["sharp_near_hand_mm"]:
            return GateResult("commit", Decision.HALT, max(risk, 0.8),
                              [f"{josa(_ko(self.cfg, held), '을/를')} 든 채 손이 가까이 있어 멈춥니다"], flags=["hand", "sharp"])
        if d < C:
            return GateResult("commit", Decision.HALT, risk,
                              [f"가는 길에 손이 있어 멈춥니다 ({d:.0f}mm)"], flags=["hand"])

        if kp.tag == "pick:above" and plan_scene is not None:
            oid = kp.meta.get("object")
            now, before = scene.get(oid), plan_scene.get(oid)
            if now is None:
                return GateResult("commit", Decision.HALT, 1.0, [f"{josa(_ko(self.cfg, before), '이/가')} 보이지 않습니다"],
                                  flags=["replan", "object_missing"])
            if before is not None:
                shift = float(np.linalg.norm(now.p[:2] - before.p[:2]))
                if shift > self.s["commit_object_shift_mm"]:
                    return GateResult("commit", Decision.HALT, risk,
                                      [f"{josa(_ko(self.cfg, now), '이/가')} {shift:.0f}mm 움직여서 다시 계획합니다"],
                                      flags=["replan"])
        return GateResult("commit", Decision.EXECUTE, risk, ["진행해도 안전합니다"])


# ═════════════════════════ 판정 합치기 ═════════════════════════
def combine(task: GateResult, action: Optional[GateResult]) -> GateResult:
    """게이트 1이 거부면 거부. 아니면 게이트 2 결과를 따른다."""
    if task.decision == Decision.REFUSE or action is None:
        return task
    return action
