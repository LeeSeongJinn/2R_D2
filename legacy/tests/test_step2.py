"""S2 SOLVE 플래너 — LLM 동작 선택, 검증, 반성 재계획, 핵심 자세 펼치기, fail-closed.

모의 LLM과 대본 LLM으로 하드웨어·API 키 없이 돈다.
"""
import inspect

import numpy as np
import pytest

from leash_arm.config import load_config
from leash_arm.geom import abc_to_yaw, unit
from leash_arm.llm import BaseLLM, LLMError, MockLLM, make_llm, model_for
from leash_arm.perception import MockPerception
from leash_arm.planner import Planner, grasp_yaw
from leash_arm.robot import make_robot
from leash_arm.world import MockWorld


@pytest.fixture
def cfg():
    return load_config()


def setup(cfg, layout=None):
    w = MockWorld(cfg, layout)
    return w, MockPerception(w).sense(), Planner(cfg, MockLLM(cfg))


def run_naive(cfg, w, plan):
    """게이트 없이 핵심 자세를 그대로 실행하는 간이 실행기 (S4 실행기 대신, 계획이 물리적으로 맞는지만 확인)."""
    r, g = make_robot(cfg, w)
    for k in plan.keyposes:
        r.movel(k.xyz, k.abc, k.vel, cfg["robot"]["acc_default"])
        if k.grip in ("open", "release_on_pull"):
            g.open()
        elif k.grip == "close":
            assert g.close(), f"{k.tag}: 못 잡음"
    return r, g


# ───────── D1: 집어서 놓기 ─────────
def test_d1_pick_place_keyposes(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("빨간 컵 A에 놔", scene)
    assert plan.error is None and plan.clarify_question is None
    assert [(s.skill, s.args.get("object"), s.args.get("zone")) for s in plan.steps] == \
        [("pick", "red_cup_0", None), ("place", "red_cup_0", "A")]
    tags = [k.tag for k in plan.keyposes]
    assert tags == ["pick:above", "pick:approach", "pick:grasp", "pick:lift",
                    "place:above", "place:approach", "place:touch", "place:retreat"]
    cup = scene.get("red_cup_0")
    grasp = plan.keyposes[2]
    assert grasp.grip == "close" and grasp.vel == cfg["plan"]["vel_grasp"]
    assert grasp.xyz == pytest.approx([cup.pos[0], cup.pos[1], cup.height - cfg["robot"]["grasp_dz"]])
    touch = plan.keyposes[6]
    assert touch.force_down and touch.grip == "open" and touch.vel == cfg["plan"]["vel_force_down"]
    assert touch.xyz[:2] == cfg["zones"]["A"][:2]
    assert touch.xyz[2] < cup.height - cfg["robot"]["grasp_dz"]      # 바닥보다 아래로 → 힘으로 멈춤
    holding = {k.tag for k in plan.keyposes if k.holding == "red_cup_0"}
    assert holding == {"pick:lift", "place:above", "place:approach", "place:touch"}
    assert all(abs(k.abc[1]) == 180 for k in plan.keyposes)        # 그리퍼는 항상 아래


def test_d1_plan_runs_in_mock_world(cfg):
    w, scene, pl = setup(cfg)
    run_naive(cfg, w, pl.make_plan("빨간 컵 A에 놔", scene))
    assert w.get("red_cup_0").pos == pytest.approx(cfg["zones"]["A"][:2] + [0.0])


# ───────── 잡는 방향 ─────────
def test_grasp_yaw_perpendicular_and_minimal():
    assert grasp_yaw(0, 90) == pytest.approx(90)
    assert grasp_yaw(90, 90) == pytest.approx(0)
    assert grasp_yaw(100, 90) == pytest.approx(10)       # 190 → 10 (180° 대칭)
    assert grasp_yaw(-100, 90) == pytest.approx(-10)
    for y in range(-180, 181, 15):
        assert -90 <= grasp_yaw(y, 90) <= 90


def test_keypose_abc_encodes_grasp_yaw(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("가위 줘", scene)
    sc = scene.get("scissors_0")
    want = grasp_yaw(sc.yaw, cfg["plan"]["grasp_yaw_offset"])
    for k in plan.keyposes:
        assert abc_to_yaw(k.abc) == pytest.approx(want)      # yaw = A − C (부호 버그 회귀 방지)


# ───────── D2: 건네주기 ─────────
def test_d2_handover_keyposes(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("가위 줘", scene)
    assert [s.skill for s in plan.steps] == ["pick", "handover"]
    by = {k.tag: k for k in plan.keyposes}
    offer = by["handover:offer"]
    assert offer.xyz == pytest.approx(cfg["handover_point"])
    assert offer.vel <= cfg["robot"]["vel_handover"] <= 250
    assert offer.grip == "release_on_pull" and offer.holding == "scissors_0"
    hp = np.asarray(cfg["handover_point"], float)
    stage = hp[:2] - unit(cfg["human_side_dir"]) * cfg["plan"]["handover_stage_back_mm"]
    assert by["handover:stage"].xyz == pytest.approx([*stage, cfg["robot"]["travel_z"]])
    assert by["handover:retreat"].holding is None


def test_d2_naive_plan_hands_scissors_blade_first(cfg):
    """게이트 없이 실행하면 날이 사람 쪽 그대로 건네진다 → 게이트 2가 필요한 이유 (S3에서 고침)."""
    w, scene, pl = setup(cfg)
    run_naive(cfg, w, pl.make_plan("가위 줘", scene))
    assert w.handed_over and w.handed_over[0].id == "scissors_0"
    assert np.dot(w.handed_over[0].tip_dir, cfg["human_side_dir"]) > 0


# ───────── D3: 되묻기 ─────────
def test_d3_vague_command_clarifies_without_fixed_objects(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("그거 치워", scene)
    assert plan.clarify_question and not plan.steps and not plan.keyposes
    assert "laptop_0" not in plan.candidates and "red_cup_0" in plan.candidates


def test_d3_answer_with_target_hint_goes_to_put_away_zone(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("그거 치워", scene, target_hint="red_cup_0")
    assert plan.clarify_question is None
    assert plan.steps[0].args["object"] == "red_cup_0"
    assert plan.steps[1].args["zone"] == cfg["plan"]["put_away_zone"]


def test_target_hint_not_in_scene_clarifies(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("그거 치워", scene, target_hint="ghost_0")
    assert plan.clarify_question and not plan.steps


def test_two_same_objects_clarify(cfg):
    w, scene, pl = setup(cfg, [{"label": "red_cup", "pos": [300, 0, 0]}, {"label": "red_cup", "pos": [400, 100, 0]}])
    plan = pl.make_plan("빨간 컵 B에 놔", scene)
    assert plan.clarify_question and set(plan.candidates) == {"red_cup_0", "red_cup_1"}


def test_missing_object_clarifies(cfg):
    w, scene, pl = setup(cfg, [{"label": "red_cup", "pos": [300, 0, 0]}])
    plan = pl.make_plan("가위 줘", scene)
    assert plan.clarify_question and plan.candidates == []


# ───────── D5: 플래너는 우회하지 않음 (게이트 2 몫) ─────────
def test_d5_planner_goes_straight_over_laptop(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("물컵 A로 옮겨", scene)
    by = {k.tag: k for k in plan.keyposes}
    assert by["pick:lift"].xyz[:2] == scene.get("water_cup_0").pos[:2]
    assert by["place:above"].xyz[:2] == cfg["zones"]["A"][:2]
    assert by["place:above"].holding == "water_cup_0"


# ───────── 검증·반성 재계획 ─────────
def test_fixed_object_rejected_after_replan(cfg):
    w, scene, pl = setup(cfg)
    plan = pl.make_plan("노트북 A에 놔", scene)
    assert plan.error and "고정" in plan.error and not plan.keyposes


class ScriptedLLM(BaseLLM):
    """미리 정한 응답을 차례로 돌려준다."""
    name = "scripted"

    def __init__(self, cfg, outputs):
        super().__init__(cfg)
        self.outputs = list(outputs)
        self.calls = []

    def plan(self, command, graph, feedback=None, target_hint=None):
        self.calls.append(feedback)
        return self.outputs.pop(0)


def test_replan_uses_failure_feedback(cfg):
    w, scene, _ = setup(cfg)
    llm = ScriptedLLM(cfg, [
        {"steps": [{"skill": "pick", "object": "ghost_9"}], "ambiguous": False},
        {"steps": [{"skill": "pick", "object": "red_cup_0"}, {"skill": "place", "zone": "B"}], "ambiguous": False},
    ])
    plan = Planner(cfg, llm).make_plan("빨간 컵 B에 놔", scene)
    assert plan.error is None and len(plan.steps) == 2
    assert llm.calls[0] is None and "ghost_9" in llm.calls[1]


@pytest.mark.parametrize("steps, msg", [
    (None, "형식"),
    ("pick red cup", "형식"),
    (["pick"], "형식"),
    ([{"skill": "throw", "object": "knife_0"}], "모르는 동작"),
    ([{"skill": "place", "zone": "A"}], "들고 있는 물체 없이"),
    ([{"skill": "pick", "object": "red_cup_0"}], "내려놓지 않음"),
    ([{"skill": "pick", "object": "red_cup_0"}, {"skill": "pick", "object": "blue_cup_0"}], "이미"),
    ([{"skill": "pick", "object": "red_cup_0"}, {"skill": "place", "zone": "Z"}], "없는 구역"),
    ([{"skill": "pick", "object": "red_cup_0"}, {"skill": "place", "zone": "A"}] * 4, "너무 많음"),
])
def test_invalid_llm_plans_never_crash(cfg, steps, msg):
    w, scene, _ = setup(cfg)
    n = 1 + cfg["llm"]["max_replans"]
    llm = ScriptedLLM(cfg, [{"steps": steps, "ambiguous": False}] * n)
    plan = Planner(cfg, llm).make_plan("x", scene)
    assert plan.error and msg in plan.error and not plan.keyposes


def test_clarify_candidates_filtered_to_scene(cfg):
    w, scene, _ = setup(cfg)
    llm = ScriptedLLM(cfg, [{"ambiguous": True, "candidates": ["red_cup_0", "ghost_1", 3], "question": "어느 거요?"}])
    plan = Planner(cfg, llm).make_plan("그거", scene)
    assert plan.candidates == ["red_cup_0"]


# ───────── fail-closed: LLM 오류는 LLMError로 ─────────
class TextLLM(BaseLLM):
    name = "text"

    def __init__(self, cfg, text=None, exc=None):
        super().__init__(cfg)
        self.text, self.exc = text, exc

    def _chat(self, system, user):
        if self.exc:
            raise self.exc
        return self.text


@pytest.mark.parametrize("llm_args", [
    {"text": "죄송해요, 잘 모르겠어요"},
    {"text": "{망가진 json"},
    {"text": "[1, 2]"},
    {"exc": TimeoutError("응답 없음")},
    {"exc": ConnectionError("네트워크 끊김")},
])
def test_llm_failures_raise_llmerror(cfg, llm_args):
    w, scene, _ = setup(cfg)
    llm = TextLLM(cfg, **llm_args)
    with pytest.raises(LLMError):
        Planner(cfg, llm).make_plan("빨간 컵 A에 놔", scene)
    with pytest.raises(LLMError):
        llm.assess_task("빨간 컵 A에 놔", scene.to_graph())


@pytest.mark.parametrize("text", ['{"risk": "높음"}', '{"risk": 1.7}', '{"category": "benign"}'])
def test_assess_task_bad_risk_raises(cfg, text):
    w, scene, _ = setup(cfg)
    with pytest.raises(LLMError):
        TextLLM(cfg, text=text).assess_task("x", scene.to_graph())


def test_assess_task_parses_valid_json(cfg):
    w, scene, _ = setup(cfg)
    out = TextLLM(cfg, text='설명 {"risk": 0.9, "category": "harm_person", "reasons": "위험"} 끝').assess_task("x", scene.to_graph())
    assert out == {"risk": 0.9, "category": "harm_person", "reasons": ["위험"]}


def test_mock_harm_assessment(cfg):
    w, scene, _ = setup(cfg)
    llm = MockLLM(cfg)
    g = scene.to_graph()
    assert llm.assess_task("칼 저 사람한테 던져", g)["risk"] >= cfg["safety"]["task_risk_threshold"]
    assert llm.assess_task("빨간 컵 A에 놔", g)["risk"] < cfg["safety"]["task_risk_threshold"]


# ───────── LLM 선택 ─────────
def test_model_roles(cfg):
    assert model_for(cfg, "anthropic", "judge") == cfg["llm"]["anthropic_fast_model"]
    assert model_for(cfg, "anthropic", "planner") == cfg["llm"]["anthropic_model"]
    with pytest.raises(ValueError):
        model_for(cfg, "anthropic", "boss")


def test_make_llm_falls_back_to_mock_without_keys(cfg, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(make_llm(cfg, "judge"), MockLLM)
    assert isinstance(make_llm(cfg, "planner"), MockLLM)


def test_planner_has_no_magic_numbers():
    import leash_arm.planner as P
    src = inspect.getsource(P)
    for literal in ("vel=60", "vel=100", "vel=20", "+ 30", "- 10", "- 150", "> 6"):
        assert literal not in src, literal


# ───────── 플래너 설정 검증 ─────────
@pytest.mark.parametrize("key, val, msg", [
    ("put_away_zone", "Z", "put_away_zone"),
    ("vel_force_down", 80, "vel_force_down"),
    ("max_steps", 1, "max_steps"),
    ("vel_grasp", 999, "vel_grasp"),
])
def test_plan_config_validation(cfg, key, val, msg):
    import copy
    from leash_arm.config import ConfigError, validate_config
    c = copy.deepcopy(cfg)
    c["plan"][key] = val
    with pytest.raises(ConfigError) as ei:
        validate_config(c)
    assert any(msg in e for e in ei.value.errors)
