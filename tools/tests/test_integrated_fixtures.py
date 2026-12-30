"""책상에 늘 있는 멀티탭과 고정대(config.yaml fixtures)는 손으로 세지 않고 피해 간다. 로봇을 움직이지 않는다."""
import numpy as np

from test_integrated import FILES, desk, jobs, rig, sc  # noqa: F401  (rig는 fixture)

SPOTS = {"box": (0.60, 0.04), "cup": (0.50, -0.20), "bottle": (0.45, 0.06)}      # 병이 고정대 옆 (2026-12-29 실물에서 막힌 모양)


# 이름이 "arm"인 것은 가짜 카메라가 무엇인지 모르고 깊이에만 보인다


def stand(r, known: bool):
    """멀티탭과 고정대를 놓는다. known: 프로그램이 그 자리를 안다."""
    for o in desk.fixtures():
        r.w.bodies.append(sc.Body("arm", o.x, o.y, o.yaw, [("box", o.half - 0.005, o.half2 - 0.005, 0.0, o.top - 0.005, (240, 240, 240))]))
    if known:
        r.table.fixed = [*r.table.fixed, *desk.fixtures()]
    return r


def why(r, job="물"):
    return " ".join(r.table.survey([job]))


def test_unknown_fixtures_are_taken_for_a_hand_and_known_ones_are_not(rig):
    assert "바로 옆에 손" in why(stand(rig(SPOTS), known=False))
    assert "바로 옆에 손" not in why(stand(rig(SPOTS), known=True))


def test_fixtures_are_kept_as_obstacles_for_every_job(rig):
    r = stand(rig(SPOTS), known=True)
    r.table.survey(["컵"], ways=False)
    for got in (r.table.others, r.table.bottle.fixed, r.table.cup.fixed, r.table.charger.fixed):
        assert {"멀티탭", "고정대"} <= {o.name for o in got}


def test_the_tissue_box_beside_the_long_strip_is_not_the_strip():
    """멀티탭 가운데에서 14cm 안에 있어도 옆에 있는 갑은 갑이다. 멀티탭을 잘못 알아본 것은 버린다."""
    d, k, t = np.full((100, 100), 1.0), (1000.0, 1000.0, 50.0, 50.0), np.eye(4)
    strip = desk.fixtures()[0]
    mask = np.zeros((100, 100), bool)
    mask[45:55, 45:55] = True
    t[:3, 3] = [strip.x, strip.y - strip.half2 - 0.06, -1.0]
    assert not desk.sp.standing_at(mask, d, k, t, [strip])
    t[:3, 3] = [strip.x + 0.08, strip.y, strip.top - 1.0]
    assert desk.sp.standing_at(mask, d, k, t, [strip])
    t[2, 3] = strip.top + 0.09 - 1.0                              # 멀티탭 위에 올려 둔 컵은 멀티탭이 아니다
    assert not desk.sp.standing_at(mask, d, k, t, [strip])


def charger_in_the_stand(r):
    o = r.table.stood([])[0]
    return sc.Body("arm", o.x, o.y, o.yaw, [("box", o.half, o.half2, 0.0, o.top, (30, 30, 30))])


def test_a_charger_in_the_stand_the_camera_missed_is_not_a_hand(rig, monkeypatch):
    r = stand(rig(SPOTS), known=True)
    r.w.bodies.append(charger_in_the_stand(r))
    assert "바로 옆에 손" not in why(r)
    assert all("세워 둔 충전기" in {o.name for o in got} for got in (r.table.others, r.table.bottle.fixed, r.table.cup.fixed))
    assert "세워 둔 충전기" not in {o.name for o in r.table.charger.fixed}            # 집을 물건을 피하지는 않는다
    monkeypatch.setattr(r.table, "stood", lambda seen: [])
    assert "바로 옆에 손" in why(r)                                                # 전에는 이렇게 막혔다


def test_a_hand_near_the_stand_is_still_a_hand(rig):
    r = stand(rig(SPOTS), known=True)
    c = charger_in_the_stand(r)
    r.w.bodies += [c, sc.Body("arm", c.x - 0.02, c.y - 0.10, 0.0, [("box", 0.03, 0.03, 0.0, 0.14, (120, 150, 200))])]
    assert "바로 옆에 손" in why(r)


def test_a_charger_the_camera_sees_is_used_as_measured(rig):
    r = rig(SPOTS)
    o = r.table.stood([])[0]
    assert r.table.stood([o]) == [] and len(r.table.stood([desk.body.Post("충전기", o.x, o.y - 0.2, 0.02, 0.0, 0.10)])) == 1
