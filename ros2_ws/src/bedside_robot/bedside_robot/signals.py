"""로봇을 움직이는 프로그램이 어떻게 닫혀도 정지를 보내고 끝나게 한다. ROS 없음."""
from __future__ import annotations

import os
import signal


def close_like_ctrl_c() -> None:
    """kill(SIGTERM)과 터미널 창 닫기(SIGHUP)도 Ctrl+C처럼 KeyboardInterrupt로 만든다. 주 스레드에서 한 번 부른다.
    그냥 두면 프로그램이 그 자리에서 죽어, 로봇이 마지막에 받은 길을 감시 없이 끝까지 간다."""
    kinds = [signal.SIGINT, signal.SIGTERM]
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:      # nohup으로 일부러 무시한 경우는 그대로
        kinds.append(signal.SIGHUP)

    def interrupt(signum, frame):
        for s in kinds:                             # 정지하는 동안 다른 신호가 와도 끊기지 않게
            signal.signal(s, signal.SIG_IGN)
        if signum == signal.SIGHUP:                 # 터미널이 없어져 print가 오류를 낸다. 정지하는 코드가 그 오류로 끊기지 않게 버린다
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, 1)
            os.dup2(null, 2)
        raise KeyboardInterrupt

    for s in kinds:
        signal.signal(s, interrupt)
