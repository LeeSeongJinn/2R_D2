"""휴지·컵·물(VLA)·충전기 가져다주기, 저장·되돌리기, 음성, LLM을 한 프로그램으로. 켜는 파일은 run.py, 나눈 까닭과 파일별 일은 README.md."""
import sys
from pathlib import Path

ACT = str(Path(__file__).resolve().parents[1] / "act")          # 팔·카메라·재기 코드(record_pick, real_trial, pour_trial …)가 있는 곳
if ACT not in sys.path:
    sys.path.insert(0, ACT)
