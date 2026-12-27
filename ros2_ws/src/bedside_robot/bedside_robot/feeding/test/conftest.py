import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
for p in ("bedside_core", "bedside_robot", "bedside_perception", "bedside_gaze"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))
