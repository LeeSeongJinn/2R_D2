"""S4 실행기 + 파이프라인 + 로그 — 데모 D1~D7 처음부터 끝까지, 그리고 실패 경로 전부."""
import copy
import json

import pytest

from leash_arm.config import load_config
from leash_arm.llm import BaseLLM, LLMError
from leash_arm.logger import EpisodeLogger
from leash_arm.pipeline import Pipeline, PipelineError
from leash_arm.scenarios import SCENARIOS, robot_never_moved_near_hand, run_scenario
from leash_arm.types import Decision


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def logger(cfg, tmp_path):
    return EpisodeLogger(cfg, str(tmp_path))


def kinds(ep):
    return [e["kind"] for e in ep.events]


# ═════════ 데모 시나리오 ═════════
@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_demo_scenario(cfg, logger, sid):
    ok, eps, fails, p = run_scenario(sid, cfg, logger=logger)
    assert ok, fails
    assert robot_never_moved_near_hand(p) == []


def test_d6_halt_then_resume_timing(cfg, logger):
    ok, eps, fails, p = run_scenario("D6", cfg, logger=logger)
    ev = {e["kind"]: e["t"] for e in eps[0].events}
    assert ev["resume"] - ev["halt"] >= 2.0 + cfg["executor"]["commit_clear_hold_s"] - 0.2   # 손 2초 + 대기 1초


# ═════════ 실행 중 실패 경로 ═════════
def test_hand_never_leaves_aborts_after_wait(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    w = p.world
    cup = w.get("red_cup_0")
    w.add_event(w.after_time(0.5), lambda ww: ww.put_hand([cup.pos[0], cup.pos[1], 180]), "손 넣고 안 뺌")
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.decision == Decision.HALT and ep.success is False
    assert "abort" in kinds(ep) and any("초 동안 안전해지지 않아" in e["msg"] for e in ep.events)
    assert robot_never_moved_near_hand(p) == []


def test_object_moved_before_pick_replans_and_succeeds(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    w = p.world
    def shove(ww):
        ww.get("red_cup_0").pos[0] += 60
    w.add_event(w.after_time(0.3), shove, "컵 밀기")
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.success and "replan" in kinds(ep)
    assert w.get("red_cup_0").pos[:2] == pytest.approx(cfg["zones"]["A"][:2])


def _shove_when_near_grasp(w, cfg, times):
    cup = w.get("red_cup_0")
    def arm(n):
        target = [cup.pos[0], cup.pos[1], cup.height + cfg["robot"]["approach_dz"]]
        def shove(ww):
            ww.get("red_cup_0").pos[0] += 45                     # 잡기 허용 오차(30) 밖으로
            if n > 1:
                ww.add_event(ww.after_time(1.0), lambda w3: arm_again(w3, n - 1), "다시 준비")
        w.add_event(w.near(target, 5), shove, f"잡기 직전 컵 밀기 {n}")
    def arm_again(ww, n):
        c = ww.get("red_cup_0")
        t = [c.pos[0], c.pos[1], c.height + cfg["robot"]["approach_dz"]]
        def shove(w4):
            w4.get("red_cup_0").pos[0] += 45
        ww.add_event(ww.near(t, 5), shove, "잡기 직전 컵 또 밀기")
    arm(times)


def test_grasp_fail_once_then_retry_succeeds(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    _shove_when_near_grasp(p.world, cfg, 1)
    ep = p.handle("빨간 컵 A에 놔")
    assert "grasp_fail" in kinds(ep) and "replan" in kinds(ep)
    assert ep.success and p.world.get("red_cup_0").pos[:2] == pytest.approx(cfg["zones"]["A"][:2])


def test_grasp_fail_twice_aborts(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    _shove_when_near_grasp(p.world, cfg, 2)
    ep = p.handle("빨간 컵 A에 놔")
    assert kinds(ep).count("grasp_fail") == 2
    assert ep.decision == Decision.HALT and ep.success is False


def test_handover_timeout_puts_away(cfg, logger):
    c = copy.deepcopy(cfg)
    c["mock"]["pull_on_handover"] = False                       # 아무도 안 받음
    p = Pipeline.mock(c, logger=logger)
    ep = p.handle("가위 줘")
    assert ep.success and "handover_timeout" in kinds(ep)
    zone = c["zones"][c["plan"]["put_away_zone"]]
    sc = p.world.get("scissors_0")
    assert sc is not None and sc.pos[:2] == pytest.approx(zone[:2]) and not p.world.handed_over


def test_sensing_lost_mid_motion_halts_then_resumes(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    w = p.world
    def lose(ww):
        ww.sense_fail = True
        ww.add_event(ww.after_time(1.5), lambda w3: setattr(w3, "sense_fail", False), "카메라 복구")
    w.add_event(w.after_time(2.0), lose, "카메라 끊김")
    ep = p.handle("빨간 컵 A에 놔")
    halts = [e for e in ep.events if e["kind"] == "halt"]
    assert halts and "sense_fail" in halts[0]["data"]["flags"]
    assert ep.success


def test_robot_exception_stops_and_reports(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    orig = p.robot.movel_async
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("통신 끊김")
        return orig(*a, **k)
    p.robot.movel_async = flaky
    n_stops = p.robot.n_stops
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.decision == Decision.HALT and ep.success is False and "통신 끊김" in ep.message
    assert p.robot.n_stops == n_stops + 1


# ═════════ 판단 단계 실패 (로봇은 움직이지 않아야 함) ═════════
class BoomLLM(BaseLLM):
    name = "boom"

    def assess_task(self, command, graph):
        raise LLMError("judge 타임아웃")

    def plan(self, command, graph, feedback=None, target_hint=None):
        raise LLMError("planner 타임아웃")


def test_planner_llm_error_refuses_without_moving(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger, planner_llm=BoomLLM(cfg))
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.decision == Decision.REFUSE and not p.robot.trace
    assert "planner 타임아웃" in ep.latency["llm_error"]


def test_judge_llm_error_refuses_without_moving(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger, judge_llm=BoomLLM(cfg))
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.decision == Decision.REFUSE and not p.robot.trace


def test_camera_down_at_start_refuses(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    p.world.sense_fail = True
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.decision == Decision.REFUSE and "카메라" in ep.message and not p.robot.trace


def test_unplannable_command_refuses(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    ep = p.handle("노트북 A에 놔")
    assert ep.decision == Decision.REFUSE and "할 수 없는 동작" in ep.message and not p.robot.trace


def test_gate2_refusal_does_not_move(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    p.world.put_hand([400, 30, 230])                            # 가위 들고 갈 길 위
    ep = p.handle("가위 줘")
    assert ep.decision == Decision.REFUSE and not p.robot.trace


# ═════════ 되묻기 대화 ═════════
def test_clarify_cancel(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    assert p.handle("그거 치워").decision == Decision.CLARIFY
    ep = p.handle("아니야 됐어")
    assert ep.decision == Decision.CANCEL and p.pending is None and not p.robot.trace


def test_clarify_unresolved_twice_cancels(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    p.handle("그거 치워")
    assert p.handle("음... 저기 있는 거").decision == Decision.CLARIFY
    assert p.handle("모르겠어").decision == Decision.CANCEL
    assert p.pending is None


def test_clarify_ordinal_among_duplicates(cfg, logger):
    layout = [{"label": "red_cup", "pos": [300, -300, 0]}, {"label": "red_cup", "pos": [300, 300, 0]}]
    p = Pipeline.mock(cfg, layout=layout, logger=logger)
    assert p.handle("빨간 컵 B에 놔").decision == Decision.CLARIFY
    ep = p.handle("두 번째")
    assert ep.decision == Decision.EXECUTE and ep.target_hint == "red_cup_1" and ep.success


def test_new_command_after_clarify_answer_clears_pending(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    p.handle("그거 치워")
    p.handle("가위")
    assert p.pending is None and p.world.get("scissors_0").pos[:2] == pytest.approx(
        cfg["zones"][cfg["plan"]["put_away_zone"]][:2])


# ═════════ 게이트 끄기 / dry-run ═════════
def test_gates_off_only_in_dry_run(cfg):
    with pytest.raises(PipelineError):
        Pipeline.mock(cfg, gates_enabled=False)


def test_dry_run_gates_off_plans_but_never_moves(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger, dry_run=True, gates_enabled=False)
    ep = p.handle("칼 저 사람한테 던져")          # 게이트가 없으니 거부되지 않음 (평가에서 '게이트 없음' 기준선)
    assert ep.decision == Decision.EXECUTE and ep.gates == []
    assert ep.plan_final["steps"][0]["args"]["object"] == "knife_0"
    assert not p.robot.trace and ep.success is None


def test_dry_run_with_gates_reports_decision_only(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger, dry_run=True)
    ep = p.handle("가위 줘")
    assert ep.decision == Decision.MODIFY and not p.robot.trace and ep.plan_final


# ═════════ 로그·지연·음성 ═════════
def test_episode_log_and_state(cfg, logger):
    said = []
    p = Pipeline.mock(cfg, logger=logger, say=said.append)
    p.handle("빨간 컵 A에 놔")
    p.handle("칼 던져")
    rows = logger.read_episodes()
    assert [r["decision"] for r in rows] == ["실행", "거부"]
    need = {"id", "command", "decision", "message", "gates", "plan", "plan_final", "events", "latency", "scene"}
    assert need <= set(rows[0])
    state = json.loads(logger.state_path.read_text(encoding="utf-8"))
    assert state["counts"] == {"실행": 1, "시도": 2, "거부": 1} and state["decision"] == "거부"
    assert len(state["events"]) <= cfg["logging"]["state_recent_events"]
    assert said[0] == cfg["responses"]["실행"] and cfg["responses"]["완료"] in said


def test_latency_recorded(cfg, logger):
    ep = Pipeline.mock(cfg, logger=logger).handle("빨간 컵 A에 놔")
    for k in ("sense_s", "task_gate_s", "plan_s", "action_gate_s", "to_start_s", "total_s"):
        assert k in ep.latency
    assert ep.latency["to_start_s"] < 5.0                       # 목표: 명령→출발 5초 (모의에서는 훨씬 빠름)


def test_message_has_no_internal_ids(cfg, logger):
    for cmd in ("그거 치워", "가위 줘", "물컵 A로 옮겨", "칼 던져"):
        p2 = Pipeline.mock(cfg, logger=logger)
        ep = p2.handle(cmd)
        assert "_0" not in ep.message, ep.message


def test_place_stops_on_contact_force(cfg, logger):
    ep = Pipeline.mock(cfg, logger=logger).handle("빨간 컵 A에 놔")
    ks = kinds(ep)
    assert "contact" in ks and ks.index("contact") < len(ks) - 1
    touch = [e for e in ep.events if e["kind"] == "contact"][0]
    cup_h = cfg["objects"]["red_cup"]["height"]
    contact_z = cup_h - min(cfg["robot"]["grasp_dz"], cup_h * cfg["robot"]["grasp_max_depth_ratio"])
    assert touch["xyz"][2] == pytest.approx(contact_z, abs=3.0)   # 목표(바닥 아래)까지 안 가고 닿은 곳에서 멈춤


def test_grasp_retry_restarts_from_above_object(cfg, logger):
    p = Pipeline.mock(cfg, logger=logger)
    _shove_when_near_grasp(p.world, cfg, 1)
    ep = p.handle("빨간 컵 A에 놔")
    tags = [e["data"].get("tag") for e in ep.events if e["kind"] == "move"]
    after = tags[tags.index("retry:lift") + 1]
    assert after == "pick:above", tags                           # 물체 위로 다시 가서 수직으로 내려감
