"""병·컵·충전기·에어팟을 집어 건네는 순서 하나. 집기가 빈손이면 홈으로 돌아와 다시 재고 한 번 더 한다. 그래도 안 되면 직원에게 알린다.
fetch_server.py가 쓴다. 이 파일만으로는 아무것도 움직이지 않는다 (팔은 Station에 들어 있는 것).

다시 하는 것은 "아무것도 건드리지 않은 실패"(side_pick.Miss: 못 재었다, 빈손, 모델이 헤맸다)뿐이다. 부딪힘, 정지 명령, 놓쳐서 떨어뜨린 것은 다시 하지 않고 그 자리에 선다.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.korean import josa  # noqa: E402
from bedside_robot import side_pick, top_pick  # noqa: E402
from bedside_robot.give import Straight, give, slow_cfg  # noqa: E402
from bedside_robot.side_give import Sideways  # noqa: E402

CALL = "직원을 불러 주세요"


def near_people(cfg: dict, act: dict) -> dict:
    """사람에게 건네는 일에 쓰는 설정. side.yaml의 낮은 곳 힘 한계 40N은 '근처에 사람이 없을 때만'이라는 결정이므로 act.yaml 값(8N)으로 되돌린다."""
    cfg["force"]["down"] = min(cfg["force"]["down"], act["force"]["down"])
    return cfg


def _measure(st, watch, looks: int) -> tuple:
    """((자리, 길), "") 또는 (None, 이유). 흔들려서 못 잰 것은 looks번까지 다시 본다."""
    why = ""
    for _ in range(looks):
        if watch():
            return None, watch()
        try:
            return st.measure(), ""
        except (sp.NotYet, side_pick.NoWay, RuntimeError) as e:
            why = str(e)
        time.sleep(st.cfg["loop"]["settle_s"])
    return None, why


def fetch(st: "rp.Station", watch, say, state, tries: int = 2, looks: int = 3, waiting=lambda: None, clear=lambda: "") -> tuple:
    """(결과, 글). 결과: handed 건넴 / refused 출발 안 함 / missed 못 집고 홈에 있음 (직원 알림) / halted 그 자리에 섬 (직원 알림)."""
    name, way, why = st.thing["name"], Straight() if st.kind is top_pick else Sideways(), ""
    for k in range(tries):
        got, why = _measure(st, watch, looks)
        if watch():
            return ("refused" if not k else "missed"), watch()
        if not got:
            if k:
                break
            return "refused", why
        spot, plan = got
        slow = slow_cfg(st.cfg)                    # 잴 때 함께 본 옆 물건들(cfg["others"])까지 들어 있다
        way.held = side_pick.held_by(plan, spot, st.thing, st.links)
        bad = way.ready(slow) or way.lifted(plan, slow)
        if bad:
            return ("refused" if not k else "missed"), f"집어도 건네줄 수 없는 자리예요: {bad}"
        say(f"{josa(name, '을를')} 찾았어요. {'다시 ' if k else ''}가지러 가요")
        run = st.runner(spot, plan, watch=watch, say=say, before=lambda text: "")
        why = run.pick()
        if not why:
            way.held = run.load
            state("handover")
            r = give(st.arm, st.cfg, watch, say, waiting, way, clear)
            return ("handed", r.reason) if r.ok else ("halted", f"{r.reason} (단계: {r.stage}{', 놓음' if r.released else ''}). {CALL}")
        if not isinstance(run.why, side_pick.Miss) or run.lost:
            return "halted", f"집다가 멈춤: {why}. {CALL}"
        state("returning")
        back = run.leave()
        if back:
            return "halted", f"{why}. 돌아오다가 멈춤: {back}. {CALL}"
        state("working")
        say(f"못 집었어요 ({why})" + (". 다시 재고 한 번 더 해 볼게요" if k + 1 < tries else ""))
    return "missed", f"{josa(name, '을를')} {tries}번 시도했지만 집지 못했어요 ({why}). {CALL}"
