"""환자 판단 — 같은 요청도 이 환자에게 해도 되는지 본다. LLM을 쓰지 않는다.

  긴급   : "아파", "숨차" → LLM·게이트보다 먼저 정지 + 간호사 호출
  게이트1: 명령을 환자 상태 카드·오늘 준 양과 대조 (LLM 호출 전)
  재확인 : LLM이 세운 '계획'을 다시 대조. 요청에 없던 물·물건이 끼어들면 계획을 버린다
  실행 중: 물건을 든 동안 구간마다 카드를 다시 읽는다 (그 사이 금식으로 바뀌면 멈춘다)

원칙: 카드만 믿는다. 환자가 말로 "금식 풀렸어"라고 해도 카드가 바뀌기 전에는 그대로다.
      값이 없거나, 이상하거나, 오래됐으면 안전하다고 보지 않는다 (fail-closed).
"""
from __future__ import annotations

import copy
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import yaml

from .config import ROOT, resolve
from .types import Decision, GateResult, Plan, Scene, Step


class PatientError(RuntimeError):
    """환자 정보를 믿을 수 없음 → 거부."""


def _compact(text: str) -> str:
    return "".join((text or "").split()).lower()


def load_patient_config(path: Optional[str] = None) -> dict:
    with open(path or ROOT / "config" / "patient.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ───────── 상태 카드 ─────────
def read_card(path, now: float, max_age_h: float) -> dict:
    """카드를 읽는다. 못 읽거나 시각이 없거나 오래됐으면 PatientError. 항목 값은 쓰는 곳에서 검사한다."""
    try:
        with open(path, encoding="utf-8") as f:
            card = yaml.safe_load(f)
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise PatientError("환자 상태 카드를 읽을 수 없어요") from e
    if not isinstance(card, dict):
        raise PatientError("환자 상태 카드가 비어 있어요")
    ts = card.get("updated_at")
    try:
        t = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts))
        if t.tzinfo is None:                         # 시간대가 없으면 몇 시간 어긋나도 알 수 없다
            raise ValueError("시간대 없음")
        age_h = (now - t.timestamp()) / 3600.0
    except ValueError as e:
        raise PatientError("환자 상태 카드의 입력 시각을 알 수 없어요") from e
    if age_h > max_age_h:
        raise PatientError("환자 상태 카드가 오래됐어요")
    if age_h < -0.1:
        raise PatientError("환자 상태 카드의 입력 시각이 미래예요")
    return card


# ───────── 오늘 준 물 ─────────
class FluidLog:
    def __init__(self, path, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path), clock
        self.broken = False                          # 기록에 실패하면 실제 양을 모른다 → 더 주지 않는다

    def today(self, patient: str) -> float:
        if self.broken:
            raise PatientError("오늘 준 물의 양을 기록하지 못했어요")
        if not self.path.exists():
            return 0.0
        day, total = datetime.fromtimestamp(self.clock()).date(), 0.0
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        if r["patient"] == patient and datetime.fromtimestamp(r["t"]).date() == day:
                            total += float(r["ml"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise PatientError("오늘 준 물의 양을 확인할 수 없어요") from e
        return total

    def add(self, patient: str, ml: float, obj: str) -> None:
        try:
            _append(self.path, {"t": self.clock(), "patient": patient, "ml": ml, "object": obj})
        except OSError:
            self.broken = True
            raise


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ───────── 환자 판단 ─────────
class PatientGuard:
    def __init__(self, cfg: dict, pcfg: Optional[dict] = None, *, card_file=None, fluid_log=None, nurse_log=None,
                 clock: Callable[[], float] = time.time, on_call: Optional[Callable[[dict], None]] = None):
        self.p = pcfg or load_patient_config()
        self.cfg = cfg
        self.clock, self.on_call = clock, on_call
        self.card_path = card_file or resolve(cfg, self.p["card_file"])
        self.fluid = FluidLog(fluid_log or resolve(cfg, self.p["fluid_log"]), clock)
        self.nurse_path = Path(nurse_log or resolve(cfg, self.p["nurse_log"]))
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self.tray_zone = {h: t["zone"] for h, t in self.p["trays"].items()}

    @staticmethod
    def with_trays(cfg: dict, pcfg: Optional[dict] = None) -> dict:
        """트레이를 내려놓기 구역으로 더한 설정 사본. Pipeline을 만들기 전에 부른다."""
        out = copy.deepcopy(cfg)
        for t in (pcfg or load_patient_config())["trays"].values():
            out["zones"][t["zone"]] = list(t["pos"])
        return out

    # ── 말 해석 ──
    def is_emergency(self, text: str) -> bool:
        t = _compact(text)
        for w in self.p["emergency_ignore"]:
            t = t.replace(w, "")
        return any(w in t for w in self.p["emergency_words"])

    def wants(self, text: str) -> set:
        """명령이 말하는 섭취 종류: {'drink', 'food'}의 부분집합."""
        t, out = _compact(text), set()
        # '물'은 띄어쓰기를 살려서 본다. 지우면 '나 물 줘'가 '나물', '물 건네줘'가 '물건'이 된다
        before, after = "".join(self.p["water_not_after"]), "|".join(self.p["water_not_before"])
        if any(w in t for w in self.p["drink_words"]) or re.search(rf"(?<![{before}])물(?!{after})", text or ""):
            out.add("drink")
        if any(w in t for w in self.p["food_words"]):
            out.add("food")
        return out

    def is_tidy(self, text: str) -> bool:
        return any(w in _compact(text) for w in self.p["tidy_words"])

    # ── 규칙 ──
    def _card(self) -> dict:
        return read_card(self.card_path, self.clock(), self.p["card_max_age_h"])

    def _check_intake(self, card: dict, kind: str, ml: float) -> None:
        """마시거나 먹어도 되는가. 안 되면 PatientError(이유)."""
        npo = card.get("npo")
        if npo is True:
            raise PatientError("지금은 금식 중이에요")
        if npo is not False:
            raise PatientError("금식 여부가 입력되지 않았어요")
        if card.get("swallow") == "impaired":
            raise PatientError("삼키기 어려운 상태예요")
        if card.get("swallow") != "normal":
            raise PatientError("삼킴 상태가 입력되지 않았어요")
        if kind == "food" and card.get("head_up") is not True:
            raise PatientError("상체를 먼저 세워야 해요")
        if kind == "drink":
            limit = card.get("fluid_limit_ml")
            if limit == "unlimited":
                return
            if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit >= 0:
                raise PatientError("하루 수분 한도가 입력되지 않았어요")
            used = self.fluid.today(self._pid(card))
            if used + ml > limit:
                raise PatientError(f"오늘 {used:.0f}ml를 드셔서 하루 한도 {limit:.0f}ml를 넘게 돼요")

    @staticmethod
    def _pid(card: dict) -> str:
        pid = card.get("patient")
        if not pid:
            raise PatientError("환자 이름이 입력되지 않았어요")
        return str(pid)

    def check_drink(self, label: str) -> str:
        """계획 없이 바로 건네는 경로(웹 로봇 서버)용. 마셔도 되면 환자 이름, 아니면 PatientError."""
        card = self._card()
        pid = self._pid(card)
        self._check_item(card, label)               # 알레르기, 금식, 삼킴, 한도
        return pid

    def _check_item(self, card: dict, label: str) -> None:
        item = self.p["items"].get(label)
        if item is None or item.get("intake") not in ("none", "drink", "food"):
            raise PatientError("환자에게 줘도 되는지 등록되지 않은 물건이에요")
        al = card.get("allergies")
        if not isinstance(al, list):
            raise PatientError("알레르기가 입력되지 않았어요")
        if {str(a).lower() for a in al} & {str(a).lower() for a in item.get("allergens") or []}:
            raise PatientError("알레르기가 있는 물건이에요")
        if item["intake"] != "none":
            self._check_intake(card, item["intake"], float(item.get("ml") or 0))

    @staticmethod
    def _refuse(why: str, flag: str) -> GateResult:
        return GateResult("patient", Decision.REFUSE, 1.0, [f"{why}. 간호사를 부를게요"], flags=[flag])

    def check_command(self, command: str) -> GateResult:
        """게이트 1: LLM을 부르기 전에 명령만 보고 거른다. '치워'류는 먹겠다는 뜻이 아니므로 계획 재확인에 맡긴다."""
        kinds = set() if self.is_tidy(command) else self.wants(command)
        try:
            if kinds:
                card = self._card()
                drinks = [float(i.get("ml") or 0) for i in self.p["items"].values() if i.get("intake") == "drink"]
                for k in sorted(kinds):
                    self._check_intake(card, k, min(drinks, default=0.0))
        except PatientError as e:
            return self._refuse(str(e), "patient_command")
        return GateResult("patient", Decision.EXECUTE, 0.0, ["이 환자에게 해도 되는 요청입니다"])

    def drink_hint(self, command: str, scene: Scene) -> Optional[str]:
        """'물 줘'처럼 컵 이름을 말하지 않았고 마실 것이 하나뿐이면 그 물체."""
        if self.is_tidy(command) or "drink" not in self.wants(command):
            return None
        ids = [o.id for o in scene.objects if self.p["items"].get(o.label, {}).get("intake") == "drink"]
        return ids[0] if len(ids) == 1 else None

    def _delivers(self, st: Step) -> bool:
        return st.skill == "handover" or (st.skill == "place" and st.args["zone"] in self.tray_zone.values())

    def check_plan(self, command: str, plan: Plan, scene: Scene, expand: Callable, hint: Optional[str] = None) -> GateResult:
        """재확인: 환자에게 가는 물건을 하나씩 본다. 건네주기는 환자가 쓸 수 있는 손 쪽 트레이에 놓기로 바꾼다."""
        t, asked, tidy = _compact(command), self.wants(command), self.is_tidy(command)
        steps, moved = [], None
        try:
            given = [s for s in plan.steps if self._delivers(s)]
            card = self._card() if given else {}
            if len(given) > 1:
                # 트레이는 하나씩만 쓴다. 두 번째 물건이 첫 물건 위로 내려가는 것도 막는다
                raise PatientError("한 번에 하나만 전달할 수 있어요")
            for st in plan.steps:
                if not self._delivers(st):
                    steps.append(st)
                    continue
                o = scene.get(st.args["object"])
                if o is None:
                    raise PatientError("전달할 물건을 확인할 수 없어요")
                kind = self.p["items"].get(o.label, {}).get("intake")
                names = [_compact(n) for n in self.cfg["objects"].get(o.label, {}).get("ko", [])]
                named = o.id == hint or any(n in t for n in names)
                zone_said = st.skill == "place" and _compact(st.args["zone"]) in t
                if tidy and not zone_said:
                    raise PatientError("치워 달라는 요청인데 계획에 물건 건네기가 끼어들었어요")
                if kind in ("drink", "food") and kind not in asked and not named:
                    raise PatientError("요청하지 않은 마실 것이나 음식이 계획에 끼어들었어요")
                self._check_item(card, o.label)
                hand = card.get("usable_hand")
                if hand not in ("left", "right", "both"):
                    raise PatientError("쓸 수 있는 손이 입력되지 않았어요")
                side = self.p["default_hand"] if hand == "both" else hand
                zone = self.tray_zone[side]
                self._check_tray_free(o, zone, scene)
                if hand != "both" and hand != self.p["default_hand"]:
                    moved = "왼쪽" if side == "left" else "오른쪽"
                steps.append(Step("place", {"zone": zone, "object": o.id}))
        except PatientError as e:
            return self._refuse(str(e), "patient_plan")
        new = copy.deepcopy(plan)
        if steps != plan.steps:
            new.steps, new.keyposes = steps, expand(steps, scene)
        if moved:
            return GateResult("patient", Decision.MODIFY, 0.0,
                              [f"{moved} 손만 쓸 수 있어서 → {moved} 트레이에 놓습니다"], plan=new)
        return GateResult("patient", Decision.EXECUTE, 0.0, ["계획도 이 환자에게 괜찮습니다"], plan=new)

    def _check_tray_free(self, o, zone: str, scene: Scene) -> None:
        zx, zy = self.cfg["zones"][zone][:2]
        for other in scene.objects:
            if other.id != o.id and ((other.pos[0] - zx) ** 2 + (other.pos[1] - zy) ** 2) ** 0.5 \
                    < other.footprint_r + o.footprint_r:
                raise PatientError("전달 트레이에 이미 물건이 있어요")

    def recheck_held(self, plan: Plan, scene: Scene, obj_id: str) -> Optional[str]:
        """실행 중: 들고 있는 물건을 지금 카드로도 줘도 되는가. 안 되면 이유."""
        if not any(self._delivers(s) and s.args["object"] == obj_id for s in plan.steps):
            return None
        o = scene.get(obj_id)
        try:
            if o is None:
                raise PatientError("들고 있는 물건을 확인할 수 없어요")
            self._check_item(self._card(), o.label)
        except PatientError as e:
            return str(e)
        return None

    # ── 기록 ──
    def record_delivery(self, plan: Plan, scene: Scene, events: list) -> None:
        """실제로 트레이에서 손을 연 마실 것만 더한다. 도중에 실패했어도 이미 내려놓았으면 더한다."""
        opened = sum(e.kind == "grip" and e.data.get("tag") == "place:touch" for e in events)
        for st in [s for s in plan.steps if s.skill == "place"][:opened]:
            o = scene.get(st.args["object"])
            item = self.p["items"].get(o.label, {}) if o else {}
            if not self._delivers(st) or item.get("intake") != "drink":
                continue
            try:
                self.fluid.add(self._pid(self._card()), float(item.get("ml") or 0), o.id)
            except (OSError, PatientError):
                self.fluid.broken = True
                self.call_nurse("오늘 준 물의 양을 기록하지 못했어요", "", urgent=True)

    def call_nurse(self, reason: str, said: str, urgent: bool = False) -> dict:
        """호출을 남긴다. 파일 기록이 실패해도 화면 알림(on_call)은 간다."""
        reason = reason.removesuffix(". 간호사를 부를게요")      # 환자에게 하는 말은 간호사 화면에서 뺀다
        row = {"t": self.clock(), "urgent": urgent, "reason": reason, "said": said}
        with self._lock:
            self.calls.append(row)
            try:
                _append(self.nurse_path, row)
            except OSError as e:
                row["log_error"] = str(e)
        if self.on_call:
            try:
                self.on_call(row)
            except Exception as e:                   # 화면이 죽어도 로봇 정지·거부는 계속돼야 한다
                row["screen_error"] = f"{type(e).__name__}: {e}"
        return row
