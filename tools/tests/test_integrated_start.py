"""tools/integrated/start.sh의 켜는 순서. 모든 프로그램을 가짜로 바꾼 임시 폴더에서 돌린다. 아무것도 켜지 않고 로봇을 움직이지 않는다."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FAKE = {
    "setsid": 'echo "$*" >> "$LOG"\n',
    "ss": 'case "$*" in *8792*) grep -q "port 8792" "$LOG" && echo x;; *8000*) grep -q screen.sh "$LOG" && echo x;; esac; exit 0\n',
    "pgrep": 'case "$*" in *control_node*) grep -q arm_driver "$LOG";; *realsense*|*ealsense*) grep -q camera_topic "$LOG";; *main*) grep -q screen.sh "$LOG";; *) exit 1;; esac\n',
    "ros2": 'echo /dsr01/motion/move_stop\n',
}


@pytest.fixture
def start(tmp_path):
    (tmp_path / "bin").mkdir()
    for name, body in FAKE.items():
        (tmp_path / "bin" / name).write_text("#!/bin/bash\n" + body)
    for d in ("tools/integrated", "tools/robot", "m"):
        (tmp_path / d).mkdir(parents=True)
    shutil.copy(ROOT / "tools/integrated/start.sh", tmp_path / "tools/integrated/start.sh")
    (tmp_path / "m/model.safetensors").touch()
    (tmp_path / "tools/robot/camera_env.sh").touch()
    (tmp_path / "tools/robot/arm_run.sh").write_text('#!/bin/bash\necho "RUN $*" >> "$LOG"\n[[ "$*" != *--check* ]] || exit ${CHECK:-0}\n')
    for f in [*(tmp_path / "bin").iterdir(), *(tmp_path / "tools").rglob("*.sh")]:
        f.chmod(0o755)
    log = tmp_path / "log"
    log.touch()

    def run(args, keys="", check=0):
        env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOG": str(log), "CUP_MODEL": str(tmp_path / "m"), "CHECK": str(check)}
        r = subprocess.run([str(tmp_path / "tools/integrated/start.sh"), *args], input=keys, env=env, capture_output=True, text=True, timeout=50)
        names = {"arm_driver": "드라이버", "camera_topic": "카메라", "port 8792": "모델", "screen.sh": "화면"}
        did = [line if line.startswith("RUN") else next(v for k, v in names.items() if k in line) for line in log.read_text().splitlines()]
        return r, [d.replace("RUN tools/integrated/run.py", "실행") for d in did]
    return run


ALL = ["드라이버", "카메라", "모델", "화면"]


@pytest.mark.parametrize("n", range(7))
def test_steps_waits_for_enter_before_each(start, n):
    """Enter를 n번 누르면 n가지만 한다."""
    r, did = start(["--steps", "--text"], "\n" * n)
    assert did == [*ALL, "실행 --check", "실행"][:n], (r.stdout, r.stderr)


def test_what_is_already_on_is_not_started_again_but_moving_is_still_asked(start):
    start(["--steps"], "\n" * 4)
    r, did = start(["--steps"], "\n" * 4)                         # 드라이버, 카메라, 모델, 재기. 화면은 이미 켜져 있어 묻지 않는다
    assert did == [*ALL, "실행 --check"] and "그만둡니다" in r.stdout


def test_q_stops_and_leaves_the_program_unstarted(start):
    r, did = start(["--steps"], "\n\n\n\n\nq\n")
    assert did == [*ALL, "실행 --check"] and r.returncode == 0 and "그만둡니다" in r.stdout


def test_a_failed_check_is_told_and_still_asks(start):
    r, did = start(["--steps"], "\n" * 6, check=1)
    assert did[-1] == "실행 --voice" and "이유를 보세요" in r.stdout


@pytest.mark.parametrize("args,last", [([], "실행 --voice"), (["--text"], "실행"), (["--check"], "실행 --check")])
def test_without_steps_it_asks_nothing(start, args, last):
    r, did = start(args)
    assert did[-1] == last and sorted(did[:3]) == sorted(ALL[:3]) and ("화면" in did) is (args != ["--check"]) and "다음:" not in r.stdout + r.stderr


def test_prepare_never_starts_the_program(start):
    assert start(["--prepare"])[1] and not any(d.startswith("실행") for d in start(["--steps", "--prepare"], "\n" * 9)[1])


def test_one_job_at_once_still_asks_before_moving(start):
    assert "실행 컵" not in start(["--steps", "컵"], "\n" * 3)[1]
    assert start(["--steps", "컵"], "\n" * 4)[1][-1] == "실행 컵"
