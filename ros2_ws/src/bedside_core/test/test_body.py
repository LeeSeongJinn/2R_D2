"""눕힌 그리퍼가 테이블이나 물건에 닿는 길을 막는지."""
import numpy as np
import pytest

from bedside_core.safety import body
from bedside_core.safety.joint_path import frame

LINKS = [[0, 0, 0.068], [0, 0, 0.068], [0, 0, 0.410], [0, 0, 0.184], [0, 0, 0.184], [0, 0, 0.1675], [0, 0, 0.1675]]
BOX = [[-0.04, -0.04, -0.21], [0.04, 0.04, -0.06]]
BODY = {"손바닥": [BOX]}
Q = np.radians([0, 10, 110, 0, 0, 90])


def test_distance_outside_inside_and_turned():
    post = body.Post("병", 0.5, 0.0, 0.03, 0.0, 0.2)
    pts = np.array([[0.4, 0.0, 0.1], [0.5, 0.0, 0.1], [0.5, 0.0, 0.25], [0.44, 0.04, 0.1]])
    assert body.distance(pts, post) == pytest.approx([0.07, -0.03, 0.05, np.hypot(0.03, 0.01)])
    turned = body.Post("병", 0.5, 0.0, 0.03, np.pi / 4, 0.2)          # 모서리가 앞을 보면 더 가깝다
    assert body.distance(pts[:1], turned)[0] == pytest.approx(0.1 - 0.03 * 2 ** 0.5)


def test_skin_covers_the_box_without_big_holes():
    p = body.skin(BOX, 0.012)
    assert p.min(0) == pytest.approx([-0.04, -0.04, -0.21]) and p.max(0) == pytest.approx([0.04, 0.04, -0.06])
    rng = np.random.default_rng(0)
    on = rng.uniform([-0.04, -0.04, -0.21], [0.04, 0.04, -0.06], (200, 3))
    on[:, 0] = 0.04
    assert max(np.linalg.norm(p - q, axis=1).min() for q in on) < 0.009


def test_low_palm_and_near_thing_are_refused_with_the_reason():
    p, r = frame(Q, LINKS)
    low = min((p + r @ c)[2] for c in body.skin(BOX))
    assert body.check(Q, [Q], LINKS, BODY, low - 0.001) == ""
    assert "테이블에 너무 가까워요 (손바닥" in body.check(Q, [Q], LINKS, BODY, low + 0.001)
    palm = p + r @ [0, 0, -0.06]
    near = body.Post("병", palm[0] + 0.03, palm[1], 0.031, 0.0, palm[2] + 0.1)
    assert "병에 너무 가까워요 (손바닥" in body.check(Q, [Q], LINKS, BODY, -1.0, near, 0.008)
    far = body.Post("병", palm[0] + 0.3, palm[1], 0.031, 0.0, palm[2] + 0.1)
    assert body.check(Q, [Q], LINKS, BODY, -1.0, far, 0.008) == ""


def test_every_box_of_a_part_counts():
    p, r = frame(Q, LINKS)
    tip = [[-0.01, -0.01, -0.02], [0.01, 0.01, 0.0]]
    low = min((p + r @ c)[2] for c in body.skin(tip))
    assert "손바닥" in body.check(Q, [Q], LINKS, {"손바닥": [BOX, tip]}, low + 0.001) and body.check(Q, [Q], LINKS, {"손바닥": [BOX]}, low + 0.001) == ""


def test_the_middle_of_the_way_is_looked_at_too():
    """양 끝은 괜찮고 지나가는 길에만 물건이 있는 경우."""
    a, b = Q + [-0.6, 0, 0, 0, 0, 0], Q + [0.6, 0, 0, 0, 0, 0]
    p = frame(Q, LINKS)[0]
    post = body.Post("병", p[0] - 0.1, 0.0, 0.031, 0.0, p[2] + 0.2)
    assert body.check(a, [a], LINKS, BODY, -1.0, post, 0.008) == "" and body.check(b, [b], LINKS, BODY, -1.0, post, 0.008) == ""
    assert "병" in body.check(a, [b], LINKS, BODY, -1.0, post, 0.008)


def test_shell_moves_with_the_hand_and_others_stop_the_way():
    a, b = np.radians([0, 10, 110, 0, 0, 90]), np.radians([40, 10, 110, 0, 0, 90])
    p, r = frame(a, LINKS)
    mine = body.Post("병", p[0], p[1], 0.031, 0.0, p[2] + 0.05)
    held = body.in_hand(body.shell(mine, p[2] - 0.05), a, LINKS)
    p2, r2 = frame(b, LINKS)
    assert np.linalg.norm((held @ r2.T + p2).mean(0) - p2) == pytest.approx(np.linalg.norm((held @ r.T + p).mean(0) - p))
    mid = frame(np.radians([20, 10, 110, 0, 0, 90]), LINKS)[0]
    # 손끝에서 바깥쪽으로 7cm: 그리퍼는 비켜 가지만 쥔 병은 스친다
    out = mid[:2] * (1 + 0.075 / np.hypot(*mid[:2]))
    cup = body.Post("컵", *out, 0.03, 0.0, mid[2] + 0.02, round=True)
    assert "가는 길에 컵이 있어요 (든 물건" in body.check(a, [b], LINKS, BODY, -1.0, others=[cup], space=0.015, held=held)
    assert body.check(a, [b], LINKS, {"없음": [[[0, 0, -0.01], [0.001, 0.001, 0]]]}, -1.0, others=[cup], space=0.015) == ""
    wall = body.Post("티슈 갑", mid[0], mid[1], 0.06, 0.0, mid[2] + 0.3)
    assert "티슈 갑이 있어요 (손바닥" in body.check(a, [b], LINKS, BODY, -1.0, others=[wall], space=0.015)


def test_a_part_can_have_its_own_least_gap():
    """되돌리기: 손가락은 옆 물건에 바짝 가도 되지만 손목, 카메라, 손바닥은 재는 오차만큼 띄운다 (2027-01-02)."""
    p = frame(Q, LINKS)[0]
    cup = body.Post("컵", p[0] + 1.0, p[1], 0.03, 0.0, p[2] + 0.3, round=True)
    at = lambda x: body.Post("컵", x, p[1], 0.03, 0.0, p[2] + 0.3, round=True)  # noqa: E731
    gap = lambda o: body.room(Q, [Q], LINKS, BODY, o)["손바닥"][1]  # noqa: E731
    lo, hi = p[0], cup.x
    for _ in range(40):                                           # 손바닥에서 5mm 떨어진 자리
        lo, hi = ((lo + hi) / 2, hi) if gap(at((lo + hi) / 2)) < 0.005 else (lo, (lo + hi) / 2)
    see = lambda **kw: body.check(Q, [Q], LINKS, BODY, -1.0, others=[at(hi)], **kw)  # noqa: E731
    assert see(space=0.0) == "" == see(space=0.0, least={"손목": 0.010})
    assert "컵이 있어요 (손바닥" in see(space=0.0, least={"손바닥": 0.010})
    assert "컵이 있어요 (손바닥" in see(space=0.015, least={"손바닥": 0.0})      # 더 넓은 쪽으로 본다


def test_the_forearm_is_seen_only_when_asked():
    """그리퍼 상자는 손목까지라 그 뒤의 팔뚝은 보지 않았다. 되돌리기에서 낮게 눕혀 가다 팔뚝이 병을 62N으로 눌렀다 (2027-01-02 시뮬). least에 팔뚝이 있으면 본다."""
    from bedside_core.safety.joint_path import bones
    b = bones(Q, LINKS)
    mid = (b[1] + b[2]) / 2                                       # 팔꿈치와 손목 사이
    see = lambda top, **kw: body.check(Q, [Q], LINKS, BODY, -5.0, others=[body.Post("병", mid[0], mid[1], 0.03, 0.0, top, round=True)], thick=0.055, **kw)  # noqa: E731
    under = float(min(b[1][2], b[2][2])) - 0.055
    assert see(mid[2]) == "" and "병이 있어요 (팔뚝" in see(mid[2], least={"팔뚝": 0.010})
    assert see(under - 0.05, least={"팔뚝": 0.010}) == ""          # 충분히 낮은 것은 그 위로 지나가도 된다


@pytest.mark.parametrize("round_", [True, False])
def test_shell_points_sit_on_the_surface(round_):
    post = body.Post("물건", 0.5, 0.1, 0.04, 0.6, 0.12, 0.025, round=round_) if not round_ else body.Post("물건", 0.5, 0.1, 0.04, 0.0, 0.12, round=True)
    s = body.shell(post, 0.0)
    assert np.abs(body.distance(s[(s[:, 2] > 0.02) & (s[:, 2] < 0.09)], post)).max() < 0.0405     # 안쪽 점(윗면·밑면)은 음수로 나온다
    assert body.distance(s, post).max() < 1e-6 and s[:, 2].min() == 0.0 and s[:, 2].max() == pytest.approx(0.12)


def test_a_wall_is_seen_by_the_parts_that_stick_out():
    """벽을 금지 구역으로 적어도 손끝 선만 보면, 12cm 튀어나온 카메라가 벽을 친다 (2026-12-25 시뮬에서 117N, 실물 2026-12-24 19:19에 118N)."""
    p, r = frame(Q, LINKS)
    camera = {"카메라": [[[0.06, -0.02, -0.16], [0.12, 0.02, -0.12]]]}
    out = p + r @ [0.12, 0, -0.14]                                    # 이 자세에서 손의 x가 세계의 y
    side = np.sign(out[1] - p[1])
    face = out[1] - side * 0.01                                       # 카메라 끝이 1cm 들어간다
    lo, hi = sorted((face, face + side * 0.5))
    wall = {"name": "벽", "min": [-1, lo, 0], "max": [2, hi, 2]}
    assert body.check(Q, [Q], LINKS, camera, -1.0, walls=[wall]) == "카메라가 금지 구역에 너무 가까워요 (벽)"
    assert body.check(Q, [Q], LINKS, {"손끝": [[[0, 0, -0.01], [0.001, 0.001, 0]]]}, -1.0, walls=[wall]) == ""
    apart = {**wall, "min": [-1, lo + side * 0.03, 0], "max": [2, hi + side * 0.03, 2]}      # 2cm 떨어진 벽
    assert body.check(Q, [Q], LINKS, camera, -1.0, space=0.015, walls=[apart]) == "" and "벽" in body.check(Q, [Q], LINKS, camera, -1.0, space=0.025, walls=[apart])
    held = body.in_hand(np.array([out + [0, 0, -0.1]]), Q, LINKS)      # 쥔 물건만 벽에 닿는 경우
    assert "든 물건이 금지 구역" in body.check(Q, [Q], LINKS, {"없음": [[[0, 0, -0.01], [0.001, 0.001, 0]]]}, -1.0, walls=[wall], held=held)


def test_skipping_far_points_gives_the_same_answer_as_measuring_every_point():
    """먼 것을 건너뛰어 빠르게 한 검사 (2026-12-29). 모든 점을 잰 값과 같아야 한다."""
    rng = np.random.default_rng(3)
    for _ in range(60):
        a = np.radians([0, 10, 110, 0, 0, 90]) + rng.uniform(-0.5, 0.5, 6)
        way = [a + rng.uniform(-0.3, 0.3, 6)]
        p, _ = frame(a, LINKS)
        post = body.Post("병", *(p[:2] + rng.uniform(-0.2, 0.2, 2)), 0.03, 0.4, p[2] + rng.uniform(-0.1, 0.1), rng.choice([0, 0.1]), bool(rng.random() < 0.5))
        fr = [frame(q, LINKS) for q in body.split(a, way, 0.0175)]
        for name, (low, near) in body.room(a, way, LINKS, BODY, post).items():
            pts = np.concatenate([body.skin(b) for b in BODY[name]])
            every = np.concatenate([pts @ r.T + p for p, r in fr])
            assert low == pytest.approx(every[:, 2].min()) and near == pytest.approx(body.distance(every, post).min())
        for space in (0.0, 0.015, 0.05):
            close = min(body.distance(np.concatenate([body.skin(b, 0.015) for b in BODY[name]]) @ r.T + p, post).min() for name in BODY for p, r in (frame(q, LINKS) for q in body.split(a, way, 0.035)))
            assert bool(body.check(a, way, LINKS, BODY, -1.0, others=[post], space=space)) == bool(close < space)
