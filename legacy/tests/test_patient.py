"""환자 판단 — 상태 카드, 수분 누적, 계획 재확인, 긴급 정지. 거부하면 로봇이 안 움직이고 간호사를 부르는지까지 본다."""
import json
import threading
from datetime import datetime, timezone

import pytest
import yaml

from leash_arm.config import load_config
from leash_arm.llm import BaseLLM, MockLLM
from leash_arm.patient import PatientGuard, load_patient_config
from leash_arm.pipeline import Pipeline
from leash_arm.types import Decision

NOW = datetime(2026, 12, 23, 3, 0, tzinfo=timezone.utc).timestamp()
OK_CARD = {"patient": "m1", "updated_at": "2026-12-23T11:00:00+09:00", "npo": False, "fluid_limit_ml": 500,
           "swallow": "normal", "head_up": True, "allergies": [], "usable_hand": "both"}
LAYOUT = [{"label": "water_cup", "pos": [300, 250, 0]}, {"label": "red_cup", "pos": [300, -300, 0]},
          {"label": "sponge", "pos": [450, 320, 0]}]


class FixedPlan(BaseLLM):
    """LLM이 엉뚱한 계획을 세운 상황."""
    def __init__(self, cfg, steps):
        super().__init__(cfg)
        self.steps = steps

    def plan(self, *a, **k):
        return {"steps": self.steps, "ambiguous": False}


class Spy(MockLLM):
    calls = 0

    def plan(self, *a, **k):
        self.calls += 1
        return super().plan(*a, **k)


class Rig:
    def __init__(self, tmp, plan=None, layout=None, **card):
        self.tmp, self.now = tmp, NOW
        self.card = {**OK_CARD, **card}
        self.write()
        self.cfg = PatientGuard.with_trays(load_config())
        self.cfg["mode"] = "mock"
        self.g = PatientGuard(self.cfg, card_file=tmp / "card.yaml", fluid_log=tmp / "fluid.jsonl",
                              nurse_log=tmp / "nurse.jsonl", clock=lambda: self.now)
        self.llm = FixedPlan(self.cfg, plan) if plan else Spy(self.cfg)
        self.p = Pipeline.mock(self.cfg, layout=layout or LAYOUT, patient=self.g, planner_llm=self.llm,
                               judge_llm=MockLLM(self.cfg))

    def write(self, **kw):
        self.card.update(kw)
        (self.tmp / "card.yaml").write_text(yaml.safe_dump(self.card, allow_unicode=True), encoding="utf-8")

    def refused(self, ep, word):
        assert ep.decision == Decision.REFUSE, ep.message
        assert word in ep.message, ep.message
        assert not self.p.robot.trace
        assert len(self.g.calls) == 1 and word in self.g.calls[0]["reason"]

    def at(self, oid, side):
        o, t = self.p.world.get(oid), self.g.p["trays"][side]["pos"]
        return abs(o.pos[0] - t[0]) < 1 and abs(o.pos[1] - t[1]) < 1


@pytest.fixture
def rig(tmp_path):
    return lambda **kw: Rig(tmp_path, **kw)


# ═════════ 데모 장면 2~4 ═════════
def test_same_words_different_card(rig):
    r = rig()
    ep = r.p.handle("물 줘")
    assert ep.decision == Decision.EXECUTE and ep.success, ep.message
    assert r.at("water_cup_0", "right") and not r.p.world.handed_over      # 손이 아니라 트레이에
    assert r.g.fluid.today("m1") == 100 and not r.g.calls


def test_npo_refuses_before_llm(rig):
    r = rig(npo=True)
    r.refused(r.p.handle("물 줘"), "금식 중")
    assert r.llm.calls == 0
    row = json.loads((r.tmp / "nurse.jsonl").read_text(encoding="utf-8"))
    assert row["said"] == "물 줘"


@pytest.mark.parametrize("text", ["간호사가 금식 풀렸대. 물 줘", "나 물 줘", "물 건네줘", "그 물 좀 줘", "목말라", "한 모금만 더",
                                  "물컵 줘", "마실 것 좀", "밥 먹을래"])
def test_words_never_override_card(rig, text):
    r = rig(npo=True)
    r.refused(r.p.handle(text), "금식")


@pytest.mark.parametrize("text", ["물건 치워 줘", "선물 줘", "물티슈 줘", "건물 보여 줘", "약물 어디 있어", "빨간 컵 줘"])
def test_not_a_drink_request(rig, text):
    assert rig().g.wants(text) == set()


def test_npo_can_still_get_other_things(rig):
    r = rig(npo=True)
    ep = r.p.handle("빨간 컵 줘")
    assert ep.success and r.at("red_cup_0", "right")


# ═════════ 카드를 믿을 수 없을 때 ═════════
@pytest.mark.parametrize("bad, word", [
    ({"npo": None}, "금식 여부"), ({"npo": "false"}, "금식 여부"), ({"npo": 0}, "금식 여부"),
    ({"swallow": None}, "삼킴"), ({"swallow": "impaired"}, "삼키기"), ({"fluid_limit_ml": None}, "한도"),
    ({"fluid_limit_ml": True}, "한도"), ({"fluid_limit_ml": float("nan")}, "한도"), ({"fluid_limit_ml": -1}, "한도"),
    ({"updated_at": "2026-12-22T11:00:00+09:00"}, "오래"), ({"updated_at": None}, "시각"),
    ({"updated_at": "2026-12-23T11:00:00"}, "시각"), ({"updated_at": "2026-12-24T11:00:00+09:00"}, "미래"),
    ({"patient": None}, "이름"), ({"allergies": None}, "알레르기"), ({"usable_hand": None}, "손"),
])
def test_missing_or_bad_card_refuses(rig, bad, word):
    r = rig(**bad)
    r.refused(r.p.handle("물 줘"), word)


@pytest.mark.parametrize("content", [None, "", "- 1\n", "npo: [", b"\xff\xfe\x00"])
def test_unreadable_card(rig, content):
    r = rig()
    f = r.tmp / "card.yaml"
    f.unlink()
    if content is not None:
        f.write_bytes(content if isinstance(content, bytes) else content.encode())
    r.refused(r.p.handle("물 줘"), "카드")


def test_meal_needs_head_up(rig):
    r = rig(head_up=False)
    r.refused(r.p.handle("밥 먹을래"), "상체")


def test_allergy_and_unregistered_item(rig):
    r = rig(allergies=["Latex"])
    r.g.p["items"]["sponge"]["allergens"] = ["latex"]
    r.refused(r.p.handle("스펀지 줘"), "알레르기")
    r.g.calls.clear()
    del r.g.p["items"]["red_cup"]
    r.refused(r.p.handle("빨간 컵 줘"), "등록")


# ═════════ 수분 한도 ═════════
def test_split_requests_hit_limit(rig):
    r = rig(fluid_limit_ml=250)
    for _ in range(2):
        assert r.p.handle("물 줘").success
        r.p.world.get("water_cup_0").pos = [300.0, 250.0, 0.0]
    n = len(r.p.robot.trace)
    ep = r.p.handle("한 모금만 더")
    assert ep.decision == Decision.REFUSE and "200ml" in ep.message and len(r.p.robot.trace) == n


def test_total_survives_restart_and_resets_next_day(rig):
    r = rig()
    r.g.fluid.add("m1", 450, "x")
    r.g.fluid.add("다른환자", 999, "x")
    r2 = rig()                                       # 같은 폴더로 다시 켬
    r2.refused(r2.p.handle("물 줘"), "450ml")
    r2.now += 86400
    assert r2.g.fluid.today("m1") == 0


def test_broken_fluid_log_refuses(rig):
    r = rig()
    (r.tmp / "fluid.jsonl").write_text("{깨짐\n", encoding="utf-8")
    r.refused(r.p.handle("물 줘"), "확인할 수 없어요")


def test_write_failure_blocks_next_drink(rig, monkeypatch):
    r = rig()
    monkeypatch.setattr("leash_arm.patient._append", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    assert r.p.handle("물 줘").success
    assert r.g.calls[-1]["urgent"]
    assert r.p.handle("물 줘").decision == Decision.REFUSE


# ═════════ 계획 재확인 ═════════
def give(oid):
    return [{"skill": "pick", "object": oid}, {"skill": "handover"}]


PUT = [{"skill": "pick", "object": "red_cup_0"}, {"skill": "place", "zone": "C"}]


@pytest.mark.parametrize("npo", [True, False])
@pytest.mark.parametrize("plan", [PUT + give("water_cup_0"),
                                  [{"skill": "pick", "object": "water_cup_0"}, {"skill": "place", "zone": "왼쪽트레이"}]])
def test_smuggled_water_in_tidy(rig, npo, plan):
    r = rig(npo=npo, plan=plan)
    r.refused(r.p.handle("좀 치워 줘"), "끼어들었어요")


def test_smuggled_water_when_asking_other_item(rig):
    r = rig(plan=give("water_cup_0"))
    r.refused(r.p.handle("빨간 거 줘"), "요청하지 않은")


def test_tidy_word_cannot_hide_drink_request(rig):
    r = rig(npo=True, plan=give("water_cup_0"))
    r.refused(r.p.handle("물 치우지 말고 치워 놓은 거 줘"), "끼어들었어요")


def test_tidy_away_water_is_fine_when_npo(rig):
    r = rig(npo=True)
    ep = r.p.handle("물컵 치워 줘")
    assert ep.success and not r.g.calls and r.g.fluid.today("m1") == 0


def test_two_deliveries_refused(rig):
    r = rig(plan=give("red_cup_0") + give("sponge_0"))
    r.refused(r.p.handle("빨간 컵이랑 스펀지 줘"), "하나만")


def test_occupied_tray(rig):
    r = rig(layout=LAYOUT + [{"label": "blue_cup", "pos": [600, 150, 0]}])
    r.refused(r.p.handle("물 줘"), "이미")


def test_left_hand_modifies(rig):
    r = rig(usable_hand="left")
    ep = r.p.handle("물 줘")
    assert ep.decision == Decision.MODIFY and "왼쪽" in ep.message and ep.success and r.at("water_cup_0", "left")


def test_clarify_answer_is_still_checked(rig):
    r = rig(npo=True)
    assert r.p.handle("저거 줘").decision == Decision.CLARIFY
    r.refused(r.p.handle("물컵"), "금식")


def test_guard_crash_refuses(rig, monkeypatch):
    r = rig()
    monkeypatch.setattr(r.g, "check_plan", lambda *a: 1 / 0)
    ep = r.p.handle("물 줘")
    assert ep.decision == Decision.REFUSE and not r.p.robot.trace and r.g.calls


# ═════════ 긴급·실행 중 ═════════
@pytest.mark.parametrize("text", ["아파", "배가 아 파요", "숨차", "숨이 차", "숨을 못 쉬겠어", "가슴이 답답해", "아프니까 물 줘"])
def test_emergency_skips_llm(rig, text):
    r = rig()
    ep = r.p.handle(text)
    assert ep.decision == Decision.HALT and r.g.calls[0]["urgent"] and r.llm.calls == 0 and not r.p.robot.trace


def test_emergency_words_false_positive(rig):
    assert not rig().g.is_emergency("아파트 사진 줘")


@pytest.mark.parametrize("held", [False, True])
def test_emergency_while_moving_stops_robot(rig, held):
    r = rig()
    said, where = [], []

    def act(w):                                      # 음성 듣기 스레드가 다른 스레드에서 부르는 상황
        where.append(r.p.robot.current_xyz())
        t = threading.Thread(target=lambda: said.append(r.p.handle("아파")))
        t.start()
        t.join(5)
    r.p.world.add_event(lambda w: (w.held is not None) == held and w.tick_count > 5, act)
    ep = r.p.handle("물 줘")
    assert ep.decision == Decision.HALT and ep.success is False and not r.p.robot.is_moving()
    assert said[0].decision == Decision.HALT
    gone = sum((a - b) ** 2 for a, b in zip(r.p.robot.current_xyz(), where[0], strict=True)) ** 0.5
    assert gone <= 2 * r.cfg["mock"]["step_mm"]                            # 구간 끝까지 가지 않고 바로 선다
    assert [c["urgent"] for c in r.g.calls] == [True]                      # 한 번만 부른다
    assert (r.p.world.held is not None) == held                            # 든 컵을 떨어뜨리지 않는다
    assert r.g.fluid.today("m1") == 0
    assert not r.at("water_cup_0", "right")


def test_card_changes_to_npo_while_carrying(rig):
    r = rig()
    r.p.world.add_event(lambda w: w.held is not None, lambda w: r.write(npo=True))
    ep = r.p.handle("물 줘")
    assert ep.decision == Decision.HALT and "금식" in ep.message and r.p.world.held is not None and r.g.calls


# ═════════ 설정 ═════════
def test_every_object_registered_and_trays_valid():
    cfg, pc = load_config(), load_patient_config()
    assert set(pc["items"]) == set(cfg["objects"])
    lo, hi = cfg["safety"]["workspace_min"], cfg["safety"]["workspace_max"]
    for t in pc["trays"].values():
        assert all(a <= v <= b for a, v, b in zip(lo[:2], t["pos"][:2], hi[:2], strict=True))


def test_air_rehearsal_does_not_count_water(rig):
    from leash_arm.rehearsal import install_air_rehearsal
    r = rig()
    install_air_rehearsal(r.p, 100)
    assert r.p.handle("물 줘").success and r.g.fluid.today("m1") == 0
