"""환자 상태 카드를 적는다. 로봇을 움직이지 않는다. 카드가 없으면 로봇은 전달을 모두 거부한다. 오래된 카드도 거부하려면 common.yaml의 card_max_age_h.

manager·robot 노드를 켜는 PC의 저장소 최상위에서 실행한다. 환자는 가명만 적는다.
  venvs/bedside/bin/python tools/patient_card.py                       # 지금 카드 보기
  venvs/bedside/bin/python tools/patient_card.py --by 이름 --patient demo-01 --npo no --swallow normal --head-up yes --fluid-limit 1500 --allergies ""
화면에서 고르는 환자(common.yaml patients)마다 따로 적는다: 뒤에 --for demo-02. 안 적으면 지금 고른 환자의 카드 (아무도 안 골랐으면 예전 카드 하나).
  venvs/bedside/bin/python tools/patient_card.py --for demo-02 --by 이름 --npo yes --swallow normal --head-up yes --fluid-limit 1500 --allergies ""
적지 않은 항목은 지금 값을 그대로 둔다 (다시 확인한 것으로 시각이 새로 찍힌다). 카드가 없으면 모두 적어야 로봇이 움직인다.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.store.card_book import FIELDS, CardBook  # noqa: E402
from bedside_core.store.who import make_who  # noqa: E402

YES = {"yes": True, "no": False}


def main(argv=None, root: Path = ROOT, mode: str = "real") -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--by", help="적는 사람. 이것이 있어야 저장한다")
    ap.add_argument("--for", dest="whose", default="", help="누구의 카드인지: demo-01 …")
    ap.add_argument("--patient")
    ap.add_argument("--npo", choices=YES, help="금식")
    ap.add_argument("--swallow", choices=["normal", "impaired"])
    ap.add_argument("--head-up", choices=YES, help="상체를 세웠나")
    ap.add_argument("--fluid-limit", help="하루 수분 한도 ml 또는 unlimited")
    ap.add_argument("--allergies", help="쉼표로 나눈다. 없으면 빈 글자")
    a = ap.parse_args(argv)
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, f"{mode}.yaml"))
    who = make_who(cfg, root)
    whose = a.whose or who.id()
    if whose is None or whose and whose not in who.names:
        ap.error(f"환자는 {', '.join(who.names)} 중에서 고른다" + ("" if a.whose else " (지금 환자를 알 수 없음)"))
    if whose and a.patient not in (None, whose):
        ap.error(f"{whose}의 카드에 다른 환자({a.patient})를 적을 수 없다")
    f, folder = cfg["files"], root / cfg["files"]["by_patient"].format(id=whose)
    book = CardBook(folder / "card.yaml", folder / "card_history.jsonl") if whose else CardBook(root / f["card"], root / f["history"])
    print(f"[{whose} {who.names[whose]}]" if whose else "[환자를 고르지 않았을 때 쓰는 카드]")
    old = book.read()
    if not a.by:
        print(old if old["updated_at"] else "카드가 없어요")
        return 0
    form = {k: old[k] for k in FIELDS}
    given = {"patient": whose or a.patient, "npo": YES.get(a.npo), "swallow": a.swallow, "head_up": YES.get(a.head_up),
             "fluid_limit_ml": a.fluid_limit if a.fluid_limit in (None, "unlimited") else int(a.fluid_limit),
             "allergies": None if a.allergies is None else [x.strip() for x in a.allergies.split(",") if x.strip()]}
    form.update({k: v for k, v in given.items() if v is not None})
    why = book.save(form, a.by, old["updated_at"])
    print(why or f"저장했어요: {book.read()}")
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
