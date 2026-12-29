"""꽂힌 충전기 뽑기 (가짜 팔). 실물의 뽑는 힘은 모른다: 여기서 보는 것은 순서와 멈추기."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import plug_pull as pp  # noqa: E402
import plug_trial  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.side_pick import NoWay  # noqa: E402

YES = lambda t: True  # noqa: E731


def z(run) -> float:
    return joint_path.pose(run.arm.joints(), run.arm.links)[0][2]


def home(run) -> bool:
    return np.abs(np.asarray(run.arm.joints()) - run.c["start_joints"]).max() <= run.c["loop"]["start_tol"]


def test_comes_out_and_goes_home_holding_it():
    run = pp.mock(need=18.0)
    res, msg = pp.trial(run, YES)
    assert res == "ok", msg
    assert home(run) and run.held and [p[0] for p in run.pulls] == [10, 15, 20]
    assert run.arm.scene()[0].up > 0.1                          # 충전기가 손에 딸려 왔다
    assert run.pulls[-1][2] == pytest.approx(22, abs=1)


def test_never_pulls_past_30_and_lets_go():
    run = pp.mock(need=45.0)
    res, msg = pp.trial(run, YES)
    assert res == "missed" and "28N" in msg
    assert home(run) and not run.held and run.arm.width() > run.c["gripper"]["open_min"]
    assert max(np.linalg.norm(np.array(r[2:5])) for r in run.arm.rows) <= 30.0
    assert run.arm.scene()[0].up < 0.06                         # 충전기는 멀티탭에 남았다


def test_strong_limit_only_while_pulling():
    run = pp.mock(need=45.0)
    pp.trial(run, YES)
    big = [s for s in run.r.trace if max(s["limit"][:2]) > 15.0]
    assert len(big) == 3 and all(s["to"][2] < run.high + 0.001 for s in big)        # 20, 25, 28N으로 당긴 것뿐


def test_force_is_let_off_after_each_pull():
    run = pp.mock(need=45.0)
    assert not run.grab()
    for n in (10, 15, 20, 25, 28):
        assert not run.pull(n) and not run.out
        assert np.linalg.norm(run.arm.force()) < 6.0


@pytest.mark.parametrize("drop, said", [(False, "남아 있어요"), (True, "손에서 빠졌어요")])
def test_slipping_fingers_are_not_a_success(drop, said):
    run = pp.mock(need=45.0, grip=17.0, drop=drop)
    res, msg = pp.trial(run, YES)
    assert res == "halted" and said in msg and not run.out
    assert z(run) < run.high + 0.002                           # 더 올라가지 않고 그 자리에


def test_asks_before_every_pull_and_q_lets_go():
    seen = []

    def ask(t):
        seen.append(t)
        return "15N" not in t
    run = pp.mock(need=45.0)
    res, _ = pp.trial(run, ask)
    assert res == "missed" and home(run) and [p[0] for p in run.pulls] == [10]
    assert sum("당깁니다" in t for t in seen) == 2


def test_stop_while_pulling():
    run = pp.mock(need=45.0)
    assert not run.grab()
    run.watch = lambda: "사람이 멈춤"
    assert run.pull(10) == "사람이 멈춤" and not run.out


def test_empty_socket_goes_home():
    run = pp.mock()
    run.arm.arm.slip = "empty"
    res, msg = pp.trial(run, YES)
    assert res == "missed" and "잡지 못함" in msg and home(run)


def test_refuses_a_larger_limit():
    from fake_scene import PullWorld
    cfg, arm, thing = plug_trial.table("socket", world=PullWorld)
    thing["plug"]["pull_n"] = [10, 35]
    with pytest.raises(NoWay):
        pp.make(cfg, arm)


def test_cannot_carry_before_it_is_out():
    run = pp.mock()
    assert not run.grab()
    assert "아직" in run.home() and not home(run)


def test_save(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "OUT", tmp_path)
    run = pp.mock()
    res, msg = pp.trial(run, YES)
    pp.save(run, res, msg, "잘 빠짐")
    assert '"pulls": [[10' in next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
