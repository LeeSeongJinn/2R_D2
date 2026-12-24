"""pick.py --model이 부른다 (venvs/graspgenx). 로봇을 움직이지 않는다.
물건 하나의 점(베이스 좌표, m)을 받아 GraspGen-X를 여러 번 돌리고, 번마다 위에서 잡는 1위 후보를 저장한다.
model_grasp.py <점.npy> <저장할 .npz>"""
import sys
from pathlib import Path

import numpy as np
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.samplers import run_planner_on_object
from graspgenx.utils.checkpoint_io import load_model_cfg

REPO = Path.home() / "project/graspgenx"      # 16349a5, MLflow graspgenx v1
CKPT = REPO / "ext/graspgenx_checkpoints/release"
ASSETS = REPO / "ext/gripper_descriptions/gripper_descriptions/assets"
RUNS, TILT_DEG, MAX_POINTS = 10, 30.0, 8000

points, out = sys.argv[1:]
pc = np.load(points).astype(np.float32)
if len(pc) > MAX_POINTS:                      # 점이 많으면 메모리가 넘친다
    pc = pc[np.random.default_rng(0).choice(len(pc), MAX_POINTS, replace=False)]
sampler = GraspGenXSampler(load_model_cfg(str(CKPT / "gen"), str(CKPT / "dis")), gripper_name="onrobot_RG2", assets_dir=str(ASSETS))
grasps, scores = [], []
for _ in range(RUNS):
    g, c, _, _ = run_planner_on_object(pc, sampler, planner="graspmoe", grasp_threshold=-1.0)
    g, c = np.asarray(g), np.asarray(c)
    down = np.flatnonzero(-g[:, 2, 2] >= np.cos(np.radians(TILT_DEG))) if len(c) else []
    if len(down):
        best = down[c[down].argmax()]
        grasps.append(g[best])
        scores.append(c[best])
np.savez(out, grasps=np.array(grasps).reshape(-1, 4, 4), scores=np.array(scores), runs=RUNS)
