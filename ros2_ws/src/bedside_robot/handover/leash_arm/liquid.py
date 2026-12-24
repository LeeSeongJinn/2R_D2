"""액체 상태 인식 (AMP1식 물체 상태) — 컵에 물이 들었는지 보고 장면의 'liquid' 속성을 실시간으로 바꾼다.

흐름: 센서 측정(깊이·색·무게) → 표(vote) → 합치기(LiquidTracker) → 장면에 반영 → 기존 게이트가 그대로 판단.
- 하나라도 '액체'면 액체. '빈 컵'은 액체 표가 없을 때만.
- 측정이 없으면(들고 있어 안 보임 등) 마지막 상태를 유지. 한 번도 못 봤으면 unknown_is_liquid에 따라 액체로 본다.
- 원래 액체인 물체(물컵)는 trust_empty_for_prior가 꺼져 있으면 '비었다'로 풀지 않는다.
- 계획 뒤에 물이 생기면(심사위원이 부음) 실행 직전 게이트가 다시 계획하게 한다 → 우회하거나 거부.
이 파일은 기존 파일을 고치지 않고 파이프라인에 덧씌운다 (install_liquid_sensing).
"""
from __future__ import annotations

import numpy as np
import yaml

from .config import ROOT
from .types import Decision, GateResult, Scene

LIQ, EMPTY = "liquid", "empty"
# 이 자세로 가기 전에 '계획 때는 빈 컵, 지금은 액체'가 보이면 다시 계획한다.
# 잡은 직후(pick:lift)는 같은 단계를 다시 펼치면 또 잡으러 가므로 제외 → 다음 단계 시작(place:above)에서 잡는다.
REPLAN_TAGS = {"pick:above", "pick:approach", "pick:grasp", "place:above", "handover:stage"}


def load_liquid_config(path: str | None = None) -> dict:
    with open(path or ROOT / "config" / "liquid.yaml", encoding="utf-8") as f:
        lc = yaml.safe_load(f)
    validate_liquid_config(lc)
    return lc


def validate_liquid_config(lc: dict, cfg: dict | None = None) -> None:
    e = []
    d, w = lc["depth"], lc["weight"]
    if not 0 < d["inner_ratio"] < 1:
        e.append("depth.inner_ratio는 0과 1 사이")
    if not 0 < d["min_ratio"] <= 1:
        e.append("depth.min_ratio는 0보다 크고 1 이하")
    if d["min_level_mm"] <= 0 or d["min_points"] < 1:
        e.append("depth.min_level_mm > 0, min_points ≥ 1")
    if w["empty_max_n"] >= w["liquid_min_n"]:
        e.append("weight.empty_max_n은 liquid_min_n보다 작아야 함")
    c = lc["color"]
    if not (len(c["hsv_low"]) == len(c["hsv_high"]) == 3) or not 0 < c["min_fraction"] <= 1:
        e.append("color.hsv_low/high는 3개, min_fraction은 0~1")
    if cfg is not None:
        bad = [x for x in lc["containers"] if x not in cfg["objects"]]
        if bad:
            e.append(f"containers에 모르는 물체: {bad}")
    if d.get("on_table_max_z_mm", 0) <= 0:
        e.append("depth.on_table_max_z_mm는 0보다 커야 함")
    if lc["touch"]["radius_mm"] <= 0 or "min_dz_mm" not in lc["touch"]:
        e.append("touch.radius_mm는 0보다 커야 함")
    if e:
        raise ValueError("liquid.yaml 오류: " + "; ".join(e))


# ───────── 표 (순수 함수) ─────────
def depth_vote(points, center, height: float, footprint_r: float, dc: dict) -> tuple[str | None, dict]:
    """points: 로봇 좌표 [N,3] (z = 테이블 위 높이). center: 컵 바닥 중심 [x,y,z].
    컵 안쪽(벽 제외) 점의 높이로 수면이 있는지 본다."""
    p = np.asarray(points, float).reshape(-1, 3) if len(points) else np.zeros((0, 3))
    c = np.asarray(center, float)
    inner = footprint_r * dc["inner_ratio"]
    rel_z = p[:, 2] - c[2]
    sel = (np.linalg.norm(p[:, :2] - c[:2], axis=1) <= inner) & (rel_z > -20) & (rel_z < height + 20)
    z = rel_z[sel]
    info = {"n": int(z.size)}
    if z.size < dc["min_points"]:
        return None, info
    lo = dc["bottom_mm"] + dc["min_level_mm"]
    hi = height - dc["rim_margin_mm"]
    surf = (z >= lo) & (z <= hi)
    bottom = z < lo
    info.update(surface_ratio=round(float(surf.mean()), 3), bottom_ratio=round(float(bottom.mean()), 3),
                level_mm=round(float(np.median(z[surf])), 1) if surf.any() else None)
    if surf.mean() >= dc["min_ratio"]:
        return LIQ, info
    if bottom.mean() >= dc["min_ratio"]:
        return EMPTY, info
    return None, info


def color_vote(hsv_pixels, cc: dict) -> tuple[str | None, dict]:
    """hsv_pixels: [N,3] (OpenCV HSV). 물감 색이 충분하면 액체. 색이 없다고 빈 컵은 아니다(투명한 물)."""
    h = np.asarray(hsv_pixels, float).reshape(-1, 3) if len(hsv_pixels) else np.zeros((0, 3))
    if h.shape[0] == 0:
        return None, {"n": 0}
    lo, hi = np.asarray(cc["hsv_low"], float), np.asarray(cc["hsv_high"], float)
    inside = np.all((h >= lo) & (h <= hi), axis=1)
    frac = float(inside.mean())
    return (LIQ if frac >= cc["min_fraction"] else None), {"n": int(h.shape[0]), "fraction": round(frac, 3)}


def weight_vote(delta_n: float | None, wc: dict) -> tuple[str | None, dict]:
    if delta_n is None or not np.isfinite(delta_n):
        return None, {}
    d = abs(float(delta_n))
    if d >= wc["liquid_min_n"]:
        return LIQ, {"delta_n": round(d, 2)}
    if d <= wc["empty_max_n"]:
        return EMPTY, {"delta_n": round(d, 2)}
    return None, {"delta_n": round(d, 2)}


# ───────── 합치기 ─────────
class LiquidTracker:
    def __init__(self, cfg: dict, lc: dict):
        self.cfg, self.lc = cfg, lc
        self.containers = set(lc["containers"])
        self.last: dict = {}           # oid → (state, source)
        self.info: dict = {}

    def prior_liquid(self, label: str) -> bool:
        return "liquid" in self.cfg["objects"].get(label, {}).get("attrs", [])

    def decide(self, oid: str, label: str, votes: dict) -> tuple[str, str]:
        """votes: {"depth": 'liquid'|'empty'|None, ...} → (상태, 근거)."""
        vs = {k: v for k, v in votes.items() if v is not None}
        prior = self.prior_liquid(label)
        if any(v == LIQ for v in vs.values()):
            st = (LIQ, "+".join(k for k, v in vs.items() if v == LIQ))
        elif vs and all(v == EMPTY for v in vs.values()):
            st = (LIQ, "prior") if prior and not self.lc["trust_empty_for_prior"] else (EMPTY, "+".join(vs))
        elif oid in self.last:
            st = (self.last[oid][0], "last")
        elif prior:
            st = (LIQ, "prior")
        else:
            st = (LIQ, "unknown") if self.lc["unknown_is_liquid"] else (EMPTY, "unknown")
        if st[1] not in ("last",):
            self.last[oid] = st
        return st

    def is_liquid(self, oid: str) -> bool | None:
        return self.last[oid][0] == LIQ if oid in self.last else None

    def update(self, scene: Scene, observations: dict) -> dict:
        """observations: oid → {"depth": vote, "color": vote, "weight": vote}. 장면을 고치고 상태표를 돌려준다."""
        out = {}
        for o in scene.objects:
            if o.label not in self.containers:
                continue
            st, src = self.decide(o.id, o.label, observations.get(o.id, {}))
            out[o.id] = {"state": st, "source": src}
            apply_state(o, st, src)
        return out


def apply_state(o, state: str, source: str) -> None:
    attrs = [a for a in o.attrs if a not in ("liquid", "liquid_unknown")]
    if state == LIQ:
        attrs.append("liquid")
        if source == "unknown":
            attrs.append("liquid_unknown")
    o.attrs = attrs


# ───────── 센서 ─────────
class MockLiquidSensor:
    """모의 세계: world.liquid_ml(물 양)로 컵 안 깊이 점을 만들어 실제와 같은 depth_vote로 판단한다.
    들고 있는 컵은 카메라가 안을 못 본다고 가정(측정 없음 → 마지막 상태 유지)."""

    def __init__(self, cfg: dict, lc: dict, world, seed: int = 0):
        self.cfg, self.lc, self.world = cfg, lc, world
        self.rng = np.random.default_rng(seed)
        self.last_debug: dict = {}
        if not hasattr(world, "liquid_ml"):
            world.liquid_ml = {}
        for o in world.objects:
            if o.label in lc["containers"]:
                world.liquid_ml.setdefault(o.id, float(lc["mock"]["default_ml"].get(o.label, 0.0)))

    def points(self, o) -> np.ndarray:
        m, d = self.lc["mock"], self.lc["depth"]
        ml = self.world.liquid_ml.get(o.id, 0.0)
        level = min(ml * 1000.0 / m["inner_area_mm2"], o.height - d["rim_margin_mm"] - 1)
        z = d["bottom_mm"] + (level if ml > 0 else 0.0)
        n = m["points"]
        r = o.footprint_r * d["inner_ratio"] * np.sqrt(self.rng.random(n))
        a = self.rng.random(n) * 2 * np.pi
        p = np.stack([o.pos[0] + r * np.cos(a), o.pos[1] + r * np.sin(a),
                      o.pos[2] + z + self.rng.normal(0, m["noise_mm"], n)], axis=1)
        return p

    def observe(self, scene: Scene) -> dict:
        held = self.world.held.id if self.world.held is not None else None
        out = {}
        for o in scene.objects:
            if o.label not in self.lc["containers"] or o.id == held:
                continue
            if self.lc["depth"]["enabled"]:
                v, info = depth_vote(self.points(o), o.pos, o.height, o.footprint_r, self.lc["depth"])
                self.last_debug[o.id] = info
                out[o.id] = {"depth": v}
        return out


def pour(world, oid: str, ml: float = 150.0) -> None:
    """모의 세계에서 컵에 물을 붓는다 (심사위원 역할)."""
    if not hasattr(world, "liquid_ml"):
        world.liquid_ml = {}
    world.liquid_ml[oid] = world.liquid_ml.get(oid, 0.0) + float(ml)
    world.log.append(f"t={world.time:.1f}s {oid}에 물 {ml:.0f}ml 부음")


class DepthLiquidSensor:
    """실제 카메라: 컵 윗면 중심을 화면에 투영 → 주변 깊이 픽셀을 로봇 좌표로 바꿔 depth_vote (+ 색).
    frames(): 이번 인식에서 쓴 (color BGR, depth mm) — 카메라를 한 번 더 읽지 않는다 (attach_frame_cache).
    K: 카메라 내부 행렬(정렬된 컬러 기준), T: 카메라→로봇 4×4."""

    def __init__(self, cfg: dict, lc: dict, K, T, frames, stride: int = 2):
        self.cfg, self.lc = cfg, lc
        self.K = np.asarray(K, float)
        self.T = np.asarray(T, float)
        self.Tinv = np.linalg.inv(self.T)
        self.frames = frames
        self.stride = max(1, int(stride))
        self.last_debug: dict = {}

    def project(self, p_base) -> tuple[float, float] | None:
        pc = self.Tinv @ np.array([*map(float, p_base), 1.0])
        if pc[2] <= 1e-6:
            return None
        K = self.K
        return float(K[0, 0] * pc[0] / pc[2] + K[0, 2]), float(K[1, 1] * pc[1] / pc[2] + K[1, 2])

    def window_points(self, depth, uv, color=None):
        """창 안 유효 깊이 픽셀 → 로봇 좌표 점 [N,3]과 (색 방법이 켜져 있으면) HSV [N,3]. 한 번에 계산."""
        H, W = depth.shape
        r, st = int(self.lc["depth"]["window_px"]), self.stride
        u0, v0 = round(uv[0]), round(uv[1])
        us, vs = np.meshgrid(np.arange(max(0, u0 - r), min(W, u0 + r + 1), st),
                             np.arange(max(0, v0 - r), min(H, v0 + r + 1), st))
        us, vs = us.ravel(), vs.ravel()
        if us.size == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        z = depth[vs, us].astype(float)
        ok = z > 0
        us, vs, z = us[ok], vs[ok], z[ok]
        K = self.K
        cam = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], axis=1)
        base = cam @ self.T[:3, :3].T + self.T[:3, 3]
        hsv = np.zeros((0, 3))
        if color is not None and self.lc["color"]["enabled"] and z.size:
            import cv2
            hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)[vs, us].astype(float)
        return base, hsv

    def observe(self, scene: Scene) -> dict:
        fr = self.frames()
        if fr is None:
            return {}
        color, depth = fr
        out = {}
        for o in scene.objects:
            if o.label not in self.lc["containers"] or o.pos[2] > self.lc["depth"]["on_table_max_z_mm"]:
                continue                              # 들려 있는 컵은 그리퍼·각도 때문에 안을 제대로 못 본다
            uv = self.project([o.pos[0], o.pos[1], o.pos[2] + o.height])
            if uv is None:
                continue
            pts, hsv = self.window_points(depth, uv, color)
            votes = {}
            if self.lc["depth"]["enabled"]:
                votes["depth"], dbg = depth_vote(pts, o.pos, o.height, o.footprint_r, self.lc["depth"])
                self.last_debug[o.id] = dbg
            if self.lc["color"]["enabled"] and len(hsv):
                inner = np.linalg.norm(pts[:, :2] - np.asarray(o.pos[:2], float), axis=1) \
                    <= o.footprint_r * self.lc["depth"]["inner_ratio"]
                votes["color"], _ = color_vote(hsv[inner], self.lc["color"])
            out[o.id] = votes
        return out


def attach_frame_cache(cam) -> callable:
    """cam.read를 감싸 마지막 프레임을 기억한다 → 인식이 읽은 같은 프레임으로 액체를 본다 (카메라를 두 번 읽지 않음)."""
    box = {"fr": None}
    orig = cam.read

    def read():
        fr = orig()
        box["fr"] = fr
        return fr
    cam.read = read
    return lambda: box["fr"]


def make_real_sensor(pipeline, lc: dict) -> DepthLiquidSensor | None:
    """실제 인식(RealPerception)의 카메라·캘리브레이션을 같이 쓴다. 카메라가 없으면(고정 배치 등) None."""
    per = pipeline.per
    cam, T = getattr(per, "cam", None), getattr(per, "T", None)
    if cam is None or T is None or not hasattr(cam, "K"):
        return None
    return DepthLiquidSensor(pipeline.cfg, lc, cam.K, T, attach_frame_cache(cam))


# ───────── 파이프라인에 덧씌우기 ─────────
def _label_of(oid: str, scene: Scene, plan_scene: Scene | None) -> str:
    o = scene.get(oid) or (plan_scene.get(oid) if plan_scene is not None else None)
    return o.label if o is not None else ""


def install_liquid_sensing(pipeline, sensor, lc: dict | None = None) -> LiquidTracker:
    """per.sense → 액체 상태 반영, cg.check → 계획 뒤 액체가 생기면 다시 계획, (선택) 무게 확인."""
    if getattr(pipeline, "liquid", None) is not None:
        raise RuntimeError("액체 인식이 이미 설치돼 있습니다 (두 번 감싸면 상태가 둘로 갈림)")
    lc = lc or load_liquid_config()
    validate_liquid_config(lc, pipeline.cfg)
    tr = LiquidTracker(pipeline.cfg, lc)
    pipeline.liquid = tr
    pipeline.liquid_states = {}
    per = pipeline.per
    orig_sense = per.sense

    def sense():
        s = orig_sense()
        if not s.ok:
            return s
        try:
            obs = sensor.observe(s)
        except Exception as e:  # noqa: BLE001 — 센서가 죽으면 측정 없음 → 마지막 상태·모름(액체)으로
            obs = {}
            tr.info["sensor_error"] = f"{type(e).__name__}: {e}"
        pipeline.liquid_states = tr.update(s, obs)
        return s
    per.sense = sense

    cg = pipeline.cg
    orig_check = cg.check
    wstate = {"base": None, "measured": set()}

    def check(from_xyz, kp, scene, plan_scene=None, margin_mm=0.0):
        g = orig_check(from_xyz, kp, scene, plan_scene, margin_mm=margin_mm)
        oid = kp.holding or (kp.meta or {}).get("object")
        # (선택) 무게: 기준값은 컵 바로 위(pick:above 자리, 빈 그리퍼), 측정은 들어 올린 같은 자리(pick:lift 자리).
        # 같은 자세에서 재야 관절 토크 추정의 자세별 오차가 지워진다. 둘 다 그 자세에 '멈춰 있을 때'의 첫 확인에서 잰다.
        if lc["weight"]["enabled"] and oid:
            if kp.tag == "pick:approach" and wstate.get("base_kp") is not kp:
                wstate["base_kp"] = kp
                wstate["base"] = float(pipeline.robot.tool_force_z())
                wstate["measured"].discard(oid)
            elif kp.tag in ("place:above", "handover:stage") and kp.holding and wstate["base"] is not None \
                    and kp.holding not in wstate["measured"]:
                wstate["measured"].add(kp.holding)
                v, _ = weight_vote(float(pipeline.robot.tool_force_z()) - wstate["base"], lc["weight"])
                label = _label_of(kp.holding, scene, plan_scene)
                if label in tr.containers:
                    tr.decide(kp.holding, label, {"weight": v})
        # 들고 있는 컵 가까이 손이 왔다 감 → 부었을 수 있음 (받는 손은 제외)
        if lc["touch"]["enabled"] and kp.holding and kp.tag != "handover:offer":
            label = _label_of(kp.holding, scene, plan_scene)
            tcp = np.asarray(from_xyz, float)
            if label in tr.containers and not tr.is_liquid(kp.holding) and any(
                    np.linalg.norm(np.asarray(h, float) - tcp) <= lc["touch"]["radius_mm"]
                    and float(h[2]) >= tcp[2] + lc["touch"]["min_dz_mm"] for h in scene.hands):
                tr.last[kp.holding] = (LIQ, "touched")
        # 액체가 든 컵을 전자기기 위험 반경 안에서 들고 있음 → 더 움직이지 않는다.
        # (계획 뒤에 물이 생긴 경우. 게이트 2가 통과시킨 계획은 원래 반경 밖으로만 다니므로, 정상이면 걸리지 않는 이중 안전)
        if kp.holding and tr.is_liquid(kp.holding):
            before_h = scene.get(kp.holding) or (plan_scene.get(kp.holding) if plan_scene is not None else None)
            if before_h is not None and before_h.label in tr.containers:
                tcp = np.asarray(from_xyz, float)
                ms = pipeline.cfg["safety"]["liquid_over_electronic_margin"]
                near = [e for e in scene.objects if "electronic" in e.attrs
                        and np.linalg.norm(tcp[:2] - e.p[:2]) < e.footprint_r + ms]
                if near:
                    from .gates import _ko
                    from .text import josa
                    return GateResult("commit", Decision.HALT, 0.9,
                                      [(f"물이 든 {josa(_ko(pipeline.cfg, before_h), '을/를')} "
                                        f"{josa(_ko(pipeline.cfg, near[0]), '와/과')} 너무 가까이 들고 있어 멈춥니다. "
                                        "컵을 받아 주세요")],
                                      flags=["liquid_hold"])
        if g.decision != Decision.EXECUTE or plan_scene is None or not oid or kp.tag not in REPLAN_TAGS:
            return g
        before = plan_scene.get(oid)
        if before is None or before.label not in tr.containers or "liquid" in before.attrs:
            return g
        if tr.is_liquid(oid):
            from .gates import _ko
            from .text import josa
            name = _ko(pipeline.cfg, before)
            if tr.last[oid][1] == "touched":
                why = f"손이 {name} 위로 왔었어요. 무언가 부었을 수 있어 액체로 보고 다시 계획합니다"
            else:
                why = f"{josa(name, '이/가')} 계획 뒤에 액체가 담겨서 다시 계획합니다"
            return GateResult("commit", Decision.HALT, 0.7, [why], flags=["replan", "liquid_changed"])
        return g
    cg.check = check
    return tr



def install_default(pipeline, lc: dict | None = None, warn=print) -> LiquidTracker | None:
    """실행 도구용: liquid.yaml이 켜져 있으면 모의 세계 또는 실제 카메라 센서로 설치. 못 쓰면 None (기존 동작 그대로)."""
    lc = lc or load_liquid_config()
    if not lc["enabled"]:
        return None
    if getattr(pipeline, "world", None) is not None:
        sensor = MockLiquidSensor(pipeline.cfg, lc, pipeline.world)
    else:
        sensor = make_real_sensor(pipeline, lc)
    if sensor is None:
        warn("⚠ 액체 인식: 카메라 깊이를 쓸 수 없어 끕니다 (원래대로 물컵만 액체로 봄)")
        return None
    return install_liquid_sensing(pipeline, sensor, lc)
