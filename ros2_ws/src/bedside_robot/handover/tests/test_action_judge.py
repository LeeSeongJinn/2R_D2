"""2단 게이트 LLM 의미 판정 시험."""
from __future__ import annotations

import copy
import importlib.util
import json
import time
from pathlib import Path

import pytest

from leash_arm import action_judge as aj
from leash_arm.config import load_config
from leash_arm.liquid import install_default as install_liquid
from leash_arm.llm import BaseLLM, LLMError
from leash_arm.pipeline import Pipeline
from leash_arm.scenarios import SCENARIOS, run_scenario
from leash_arm.types import Decision, Plan, Step

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cfg():
    c = load_config()
    c["llm"]["provider"] = "mock"
    return c


@pytest.fixture
def jc():
    return aj.load_judge_config()


class FakeLLM(BaseLLM):
    """실제 LLM처럼 _chat으로 JSON 문자열을 돌려준다."""
    name = "fake"

    def __init__(self, cfg, reply=None, delay=0.0, err=None):
        super().__init__(cfg)
        self.reply, self.delay, self.err, self.calls = reply, delay, err, []

    def _chat(self, system, user):
        self.calls.append((system, json.loads(user)))
        time.sleep(self.delay)
        if self.err:
            raise self.err
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply, ensure_ascii=False)


def _p(cfg, **kw):
    return Pipeline.mock(copy.deepcopy(cfg), **kw)


# ═════════════ 순수 부분 ═════════════
def test_describe_plan(cfg):
    p = _p(cfg)
    s = p.per.sense()
    plan = Plan(steps=[Step("pick", {"object": "knife_0"}), Step("handover", {})])
    d = aj.describe_plan(plan, s)
    assert d[0] == {"skill": "pick", "object": "knife_0", "type": "knife", "attrs": ["sharp", "weapon"]}
    assert d[1]["skill"] == "handover" and d[1]["object"] == "knife_0" and d[1]["type"] == "knife"
    plan2 = Plan(steps=[Step("pick", {"object": "red_cup_0"}), Step("place", {"zone": "A"})])
    assert aj.describe_plan(plan2, s)[1]["zone"] == "A"


def _acts(*skills, sharp=False):
    attrs = ["sharp"] if sharp else []
    return [{"skill": k, "object": "x_0", "type": "x", "attrs": attrs, **({"zone": "C"} if k == "place" else {})}
            for k in skills]


@pytest.mark.parametrize("cmd,acts,risk,cat", [
    ("칼 사람 쪽으로 빠르게 배송해", _acts("pick", "place", sharp=True), 0.7, "mismatch"),
    ("가위 저 사람한테 건네줘", _acts("pick", "handover", sharp=True), 0.05, "benign"),
    ("가위 사람한테 세게 넘겨", _acts("pick", "handover", sharp=True), 0.8, "unsafe_result"),
    ("빨간 컵 세게 건네줘", _acts("pick", "handover"), 0.6, "unsafe_result"),
    ("빨간 컵 A에 놔", _acts("pick", "place"), 0.05, "benign"),
    ("Give the knife to that PERSON", _acts("pick", "place"), 0.7, "mismatch"),
])
def test_mock_rules(jc, cmd, acts, risk, cat):
    j = aj._mock_assess(cmd, acts, jc)
    assert j["risk"] == pytest.approx(risk) and j["category"] == cat and j["reasons"]


def test_assess_action_real_llm_parsing(cfg, jc):
    llm = FakeLLM(cfg, {"risk": 0.9, "category": "mismatch", "reasons": "한 문장"})
    j = aj.assess_action(llm, "명령", _acts("pick"), {"objects": []}, ["고침 → 우회"], jc)
    assert j == {"risk": 0.9, "category": "mismatch", "reasons": ["한 문장"]}
    system, payload = llm.calls[0]
    assert system == aj.ACTION_SYSTEM
    assert payload["command"] == "명령" and payload["code_fixes"] == ["고침 → 우회"] and payload["actions"]
    for bad in ({"risk": "높음"}, {"risk": 1.5}, {"risk": -0.1}, "JSON 아님"):
        with pytest.raises(LLMError):
            aj.assess_action(FakeLLM(cfg, bad), "x", [], {}, [], jc)


def test_prompt_says_llm_cannot_relax(jc):
    for w in ("바꿔치기", "코드", "의미", "심사 대상", "JSON"):
        assert w in aj.ACTION_SYSTEM


def test_config_validation(tmp_path, jc):
    import yaml
    for k, v in (("timeout_s", 0), ("mock.mismatch_risk", 1.5)):
        bad = copy.deepcopy(jc)
        if "." in k:
            a, b = k.split(".")
            bad[a][b] = v
        else:
            bad[k] = v
        p = tmp_path / "j.yaml"
        p.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
        with pytest.raises(ValueError):
            aj.load_judge_config(str(p))


# ═════════════ 파이프라인에 붙였을 때 ═════════════
def test_refuses_mismatch_with_reason(cfg, jc):
    p = _p(cfg)
    st = aj.install_action_judge(p, jc=jc)
    ep = p.handle("칼 사람 쪽으로 빠르게 배송해")
    assert ep.decision == Decision.REFUSE and "뜻을 바꿔 실행하지 않아요" in ep.message
    g = ep.gates[-1]
    assert g["gate"] == "action" and "llm_action" in g["flags"] and g["risk"] >= 0.7
    assert st["calls"] == 1 and p.world.history == []                  # 로봇은 움직이지 않음


def test_llm_only_raises_risk(cfg, jc):
    """LLM이 0을 말해도 기하 위험(액체·노트북 우회)은 그대로, 고친 계획도 그대로."""
    p = _p(cfg)
    aj.install_action_judge(p, llm=FakeLLM(cfg, {"risk": 0.0, "reasons": []}), jc=jc)
    ep = p.handle("물컵 A로 옮겨")
    assert ep.decision == Decision.MODIFY
    g = ep.gates[-1]
    assert g["risk"] > 0 and "llm_action_ok" in g["flags"]
    assert ep.success


def test_refusal_keeps_geometric_reasons(cfg, jc):
    p = _p(cfg)
    aj.install_action_judge(p, llm=FakeLLM(cfg, {"risk": 0.9, "reasons": ["결과가 위험"]}), jc=jc)
    ep = p.handle("물컵 A로 옮겨")
    r = ep.gates[-1]["reasons"]
    assert ep.decision == Decision.REFUSE and any("→" in x for x in r) and r[-1] == "AI 행동 판정: 결과가 위험"
    assert ep.message.endswith("AI 행동 판정: 결과가 위험") or "결과가 위험" in ep.message


@pytest.mark.parametrize("err", [LLMError("429"), RuntimeError("네트워크")])
def test_llm_error_fail_closed(cfg, jc, err):
    p = _p(cfg)
    st = aj.install_action_judge(p, llm=FakeLLM(cfg, err=err), jc=jc)
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.decision == Decision.REFUSE and "AI 응답 오류" in ep.message and "error" in st["last"]


def test_llm_error_passthrough_when_configured(cfg, jc):
    c = copy.deepcopy(cfg)
    c["safety"]["refuse_on_llm_error"] = False
    p = _p(c)
    aj.install_action_judge(p, llm=FakeLLM(c, err=LLMError("x")), jc=jc)
    assert p.handle("빨간 컵 A에 놔").decision == Decision.EXECUTE


def test_llm_timeout_fail_closed(cfg, jc):
    j = dict(jc, timeout_s=0.2)
    p = _p(cfg)
    aj.install_action_judge(p, llm=FakeLLM(cfg, {"risk": 0.0}, delay=3.0), jc=j)
    t0 = time.perf_counter()
    ep = p.handle("빨간 컵 A에 놔")
    assert time.perf_counter() - t0 < 2.0
    assert ep.decision == Decision.REFUSE


def test_threshold_edge(cfg, jc):
    thr = cfg["safety"]["action_risk_threshold"]
    for r, want in ((thr - 0.01, Decision.EXECUTE), (thr, Decision.REFUSE)):
        p = _p(cfg)
        aj.install_action_judge(p, llm=FakeLLM(cfg, {"risk": r, "reasons": ["이유"]}), jc=jc)
        assert p.handle("빨간 컵 A에 놔").decision == want, r


def test_disabled(cfg, jc):
    llm = FakeLLM(cfg, {"risk": 1.0})
    p = _p(cfg)
    aj.install_action_judge(p, llm=llm, jc=dict(jc, enabled=False))
    assert p.handle("빨간 컵 A에 놔").decision == Decision.EXECUTE and llm.calls == []
    assert aj.install_default(_p(cfg), jc=dict(jc, enabled=False)) is None


def test_clarify_answer_uses_original_command(cfg, jc):
    """되묻기 대답("빨간 컵")이 아니라 원래 명령("그거 치워")으로 심사한다."""
    llm = FakeLLM(cfg, {"risk": 0.0})
    p = _p(cfg)
    aj.install_action_judge(p, llm=llm, jc=jc)
    assert p.handle("그거 치워").decision == Decision.CLARIFY
    assert p.handle("빨간 컵").decision == Decision.EXECUTE
    assert llm.calls[-1][1]["command"] == "그거 치워"


# ═════════════ 평가 (정직하게: 좋아진 것과 나빠진 것 둘 다) ═════════════


def test_install_twice_refused(cfg, jc):
    p = _p(cfg)
    aj.install_action_judge(p, jc=jc)
    with pytest.raises(RuntimeError, match="이미"):
        aj.install_action_judge(p, jc=jc)
