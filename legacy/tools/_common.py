"""tools 공통: 설정 읽기, --dry-run이면 모의 장비, 아니면 실제 장비."""
from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leash_arm.config import ConfigError, load_config, resolve, validate_config  # noqa: E402
from leash_arm.robot import make_robot  # noqa: E402
from leash_arm.signals import guarded  # noqa: E402, F401  (움직이는 도구의 시작점)
from leash_arm.world import MockWorld  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--dry-run", action="store_true", help="장비 없이 모의 장비로 흐름만 확인")
    ap.add_argument("--config", help="설정 파일 경로")
    return ap


def load(args) -> dict:
    cfg = load_config(args.config)
    if args.dry_run:
        cfg = copy.deepcopy(cfg)
        cfg["mode"] = "mock"
        return cfg
    cfg["mode"] = "real"
    try:
        validate_config(cfg)
    except ConfigError as e:
        print(e)
        print("→ config.yaml에서 gripper.type(onrobot_rg2|dsr_do), camera.type(realsense)을 실제 값으로 바꾸세요.")
        sys.exit(2)
    return cfg


def out_path(args, cfg: dict, configured: str) -> str:
    """저장할 파일. --dry-run은 --out이 없으면 임시 폴더에 쓴다 — 가짜 결과가 진짜 설정 파일을 덮어쓰지 않게."""
    if args.out:
        return args.out
    if args.dry_run:
        return os.path.join(tempfile.gettempdir(), f"leash_arm_dryrun_{os.path.basename(configured)}")
    return resolve(cfg, configured)


def robot_and_gripper(cfg: dict):
    if cfg["mode"] == "mock":
        w = MockWorld(cfg)
        r, g = make_robot(cfg, w)
        return r, g, w
    r, g = make_robot(cfg)
    r.set_software_limits()
    return r, g, None
