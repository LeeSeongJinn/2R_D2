"""모델 프로그램과의 연결. 모델은 가짜를 쓴다."""
import socket
import threading
import time

import numpy as np
import pytest

from bedside_vla import policy_server, wire
from bedside_vla.client import PolicyClient, PolicyError


class Fake:
    sha256, wait, shape = "abc", 0.0, (50, 7)

    def __call__(self, img, state, task=""):
        self.task = task
        time.sleep(self.wait)
        self.got = (img.copy(), state)
        return np.full(self.shape, 90.0)


@pytest.fixture
def link():
    f, s = Fake(), socket.create_server(("127.0.0.1", 0))
    def run():
        try:
            policy_server.serve(f, s)
        except OSError:                             # 시험이 끝나 소켓을 닫음
            pass
    threading.Thread(target=run, daemon=True).start()
    yield f, {"host": "127.0.0.1", "port": s.getsockname()[1], "timeout_s": 0.3, "sha256": "abc", "chunk": 50}
    s.close()


def test_units_and_pixels_arrive_unchanged(link):
    f, m = link
    img = np.random.default_rng(0).integers(0, 255, (480, 848, 3), np.uint8)
    path, grip = PolicyClient(m).ask(img, np.radians([1, 2, 3, 4, 5, 6]), 0.05)
    assert np.allclose(path, np.pi / 2) and path.shape == (50, 6) and grip.shape == (50,)
    assert (f.got[0] == img).all() and np.allclose(f.got[1], [1, 2, 3, 4, 5, 6, 0.5])


def test_wrong_model_late_answer_and_wrong_shape_are_errors(link):
    f, m = link
    with pytest.raises(PolicyError, match="다릅니다"):
        PolicyClient({**m, "sha256": "other"})
    c, img = PolicyClient(m), np.zeros((4, 4, 3), np.uint8)
    f.shape = (50, 6)
    with pytest.raises(PolicyError, match="모양"):
        c.ask(img, [0] * 6, 0.1)
    f.shape, f.wait = (50, 7), 0.6
    with pytest.raises(PolicyError):
        c.ask(img, [0] * 6, 0.1)
    with pytest.raises(PolicyError):               # 늦게 온 옛 답을 다음 질문의 답으로 쓰지 않는다
        c.ask(img, [0] * 6, 0.1)


def test_no_server_and_server_death(link):
    with pytest.raises(PolicyError, match="연결"):
        PolicyClient({**link[1], "port": 1})
    a, b = socket.socketpair()
    a.close()
    with pytest.raises(ConnectionError):
        wire.recv(b)


def test_model_error_is_reported_not_hidden(link):
    f, m = link
    f.shape = "bad"
    with pytest.raises(PolicyError, match="답하지 못"):
        PolicyClient(m).ask(np.zeros((4, 4, 3), np.uint8), [0] * 6, 0.1)


def test_model_that_answers_hand_moves(link):
    from pathlib import Path

    from bedside_core.config import config_path, load_config
    from bedside_core.safety import joint_path
    links = load_config(config_path(Path(__file__).resolve().parents[4], "act.yaml"))["limits"]["links"]
    f, m = link
    m = {**m, "answer": "moves", "timeout_s": 2.0}
    with pytest.raises(PolicyError, match="links"):
        PolicyClient(m)
    f.__class__ = type("Down", (Fake,), {"__call__": lambda s, img, state, task="": setattr(s, "got", (img, state)) or np.tile([0, 0, 0.002, 0, 0, 0, 1.0], (50, 1))})
    q, c = np.radians([0, 2.83, 68.06, 0, 109.11, 90]), PolicyClient(m, links)
    path, grip = c.ask(np.zeros((4, 4, 3), np.uint8), q, 0.1)
    assert f.got[1] == [0.0, 1.0] and (grip == 1).all()
    a, b = joint_path.frame(q, links), joint_path.frame(path[-1], links)
    assert np.allclose(b[0], a[0] + a[1] @ [0, 0, 0.1], atol=1e-4) and np.allclose(a[1], b[1], atol=1e-4)      # 손끝이 보는 쪽으로 10cm
    c.ask(np.zeros((4, 4, 3), np.uint8), q, 0.001)
    assert f.got[1] == [1.0, 0.0]


def test_task_words_reach_the_model(link):
    f, m = link
    img = np.zeros((4, 4, 3), np.uint8)
    PolicyClient(m).ask(img, [0] * 6, 0.1)
    assert f.task == ""                            # ACT 설정에는 글이 없다
    PolicyClient({**m, "task": "pull a tissue out of the box"}).ask(img, [0] * 6, 0.1)
    assert f.task == "pull a tissue out of the box"
