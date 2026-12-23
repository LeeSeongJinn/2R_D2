"""이 스크립트는 로봇을 움직이지 않는다. 물건 지식을 Neo4j에 넣고 조회한다.

  cd vision && unset PYTHONPATH && source .venv/bin/activate
  python tools/knowledge_graph.py load                           # knowledge.yaml → Neo4j
  python tools/knowledge_graph.py find "마실 거"                  # 용도로 찾고 방법까지
  python tools/knowledge_graph.py plan 충전기                     # 물체의 방법과 이유
  python tools/knowledge_graph.py state 충전기 plug plugged       # 지금 상태 기록
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vision.scene_graph.knowledge import Plan, read
from vision.scene_graph.store import DOWN, Store
from vision.settings import ROOT, load_config


def show(name: str, p: Plan, actions: dict) -> None:
    print(f"[{p.status}] {name} {p.message}".rstrip())
    for title, ids in (("필요", p.required), ("금지", p.forbidden)):
        if ids:
            print(f"  {title}: " + ", ".join(actions.get(a, {"name": a})["name"] for a in ids))
    for r in p.reasons:
        print(f"  이유: {r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="물건 지식 그래프")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load")
    sub.add_parser("find").add_argument("use")
    sub.add_parser("plan").add_argument("item")
    st = sub.add_parser("state")
    for a in ("item", "kind", "value"):
        st.add_argument(a)
    args = ap.parse_args()

    cfg = load_config()["knowledge_graph"]
    g = read(ROOT / cfg["file"])
    actions = g.nodes["Action"]
    with Store(cfg, ROOT / cfg["env_file"]) as store:
        try:
            if args.cmd == "load":
                store.load(g)
                print(f"점 {sum(map(len, g.nodes.values()))}개, 선 {len(g.edges)}개를 넣음 (지금 상태 선은 따로)")
                return 0
            if args.cmd == "state":
                ok = store.set_state(args.item, args.kind, args.value, "사람 입력")
                print("기록함" if ok else "기록 안 함: 등록 안 된 물체이거나 가질 수 없는 상태")
                return 0 if ok else 1
        except DOWN as e:
            print(f"Neo4j에 쓰지 못함: {type(e).__name__}: {e}")
            return 1
        if args.cmd == "plan":
            p = store.plan(args.item)
            show(args.item, p, actions)
            return 0 if p.status == "ok" else 1
        status, items = store.find(args.use)
        print(f"[{status}] {args.use}: " + (", ".join(i["name"] for i in items) or "정보 없음"))
        for i in items:
            show(i["name"], store.plan(i["id"]), actions)
        return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
