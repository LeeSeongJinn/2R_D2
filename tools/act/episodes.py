"""녹화 폴더 점검: 학습에 쓸 수 있는 것 고르기. 이 스크립트는 로봇을 움직이지 않는다. 검사는 bedside_vla/record.py 하나다."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/bedside_vla"))
from bedside_vla.record import check_episode, usable  # noqa: E402, F401
