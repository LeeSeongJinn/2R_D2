"""콘센트 꽂기를 PPO로 배운다 (시뮬, CPU). 이 프로그램은 로봇을 움직이지 않는다.
  venvs/rl/bin/python tools/rl/plug/train.py --name try1 --steps 200000 --seed 0
결과: logs/rl/plug/<이름>/ 에 model.zip, best.zip, curve.jsonl(중간 채점), args.json
"""
import argparse

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0, choices=range(5))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--each", type=int, default=10)
    p.add_argument("--every", type=int, default=20_000)
    p.add_argument("--valid", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--std", type=float, default=-0.7)
    p.add_argument("--ent", type=float, default=0.0)
    a = p.parse_args()
    from ppo import run                                        # 여기서 부른다. 위에서 부르면 일꾼마다 torch를 읽어 메모리를 5GB 더 쓴다
    run(a)
