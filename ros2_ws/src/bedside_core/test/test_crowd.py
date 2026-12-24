"""사람 감시를 받아 둔 것(Crowd)의 판정. 로봇 노드와 로봇 서버가 같이 쓴다."""
from types import SimpleNamespace as N

import pytest

from bedside_core.safety.crowd import Crowd

CFG = {"frames": {"base": "base_link"}, "timeouts": {"monitor_stale_s": 0.5},
       "motion": {"vel": 0.2}, "safety": {"monitor_period_s": 0.1, "stop_latency_s": 0.3, "person_clearance": 0.05, "head_radius": 0.12, "body_radius": 0.2, "hand_radius": 0.05}}
AT = (0.5, 0.0, 0.3)


def seen(cfg=CFG, valid=True, frame="base_link", stamp=100.0, wall=100.0, **who):
    c = Crowd(cfg)
    p = {k: [N(x=v[0], y=v[1], z=v[2]) for v in who.get(k, [])] for k in ("heads", "bodies", "hands")}
    c.take(N(valid=valid, header=N(frame_id=frame, stamp=N(sec=int(stamp), nanosec=0)), **p), 10.0, wall)
    return c


def test_lost_before_the_first_message_when_invalid_and_when_old():
    assert Crowd(CFG).lost(0.0)
    assert not seen().lost(10.4) and seen().lost(10.6)
    assert seen(valid=False).lost(10.0)


@pytest.mark.parametrize("kw,word", [(dict(frame="camera"), "좌표 기준"), (dict(stamp=0), "시각이 없어요")])
def test_people_that_cannot_be_placed_or_timed_stop_the_arm(kw, word):
    far = {"hands": [(9, 9, 9)]}
    assert seen(**far).near([AT], 10.0) == ""
    assert word in seen(**kw, **far).near([AT], 10.0)


@pytest.mark.parametrize("part", ["heads", "bodies", "hands"])
def test_every_part_is_kept_away_from_the_hand_and_from_the_arm(part):
    c = seen(**{part: [AT]})
    assert c.near([AT], 10.0) and not c.near([(0.5, 0.0, 2.0)], 10.0)
    assert c.near([(0.5, 0.0, 2.0)], 10.0, arms=[[(0.0, 0.0, 0.3), (0.9, 0.0, 0.3)]])       # 손끝은 멀어도 팔이 지난다
    assert c.near(None, 10.0)                                                                # 팔 위치를 모르면 가까운 것으로 친다
    assert seen().near([AT], 10.0) == ""


def test_late_news_grows_the_distance():
    hand = {"hands": [(0.5, 0.22, 0.3)]}                         # 있어야 할 거리는 0.18m, 0.4초 늦으면 0.26m
    assert seen(**hand).near([AT], 10.0) == ""
    assert seen(wall=100.4, **hand).near([AT], 10.0)                # 찍히고 0.4초 뒤에 왔다
    assert seen(**hand).near([AT], 10.4)                            # 받은 지 0.4초 지났어도 같다
