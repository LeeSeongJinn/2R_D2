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
    (tmp_path / "tools/robot/arm_run.sh").write_text('#!/bin/bash\necho "RUN $*" >> "$LOG"\n[[ "$*" != *--check* ]] || exit ${CHECK:-0}\nexit ${RUN:-0}\n')
    for f in [*(tmp_path / "bin").iterdir(), *(tmp_path / "tools").rglob("*.sh")]:
        f.chmod(0o755)
    log = tmp_path / "log"
    log.touch()

    def run(args, keys="", check=0, ends=0):
        env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOG": str(log), "CUP_MODEL": str(tmp_path / "m"), "CHECK": str(check), "RUN": str(ends)}
        r = subprocess.run([str(tmp_path / "tools/integrated/start.sh"), *args], input=keys, env=env, capture_output=True, text=True, timeout=50)
        names = {"arm_driver": "드라이버", "camera_topic": "카메라", "port 8792": "모델", "screen.sh": "화면"}
        did = [line if line.startswith("RUN") else next(v for k, v in names.items() if k in line) for line in log.read_text().splitlines()]
        return r, [d.replace("RUN tools/integrated/run.py", "실행") for d in did]
    return run


ALL = ["드라이버", "카메라", "모델", "화면"]


@pytest.mark.parametrize("n", range(7))
def test_it_waits_for_enter_before_each(start, n):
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
def test_all_at_once_asks_nothing(start, args, last):
    r, did = start([*args, "--all"])
    assert did[-1] == last and sorted(did[:3]) == sorted(ALL[:3]) and ("화면" in did) is (args != ["--check"]) and "다음:" not in r.stdout + r.stderr


def test_prepare_never_starts_the_program(start):
    assert start(["--all", "--prepare"])[1] and not any(d.startswith("실행") for d in start(["--prepare"], "\n" * 9)[1])


def test_one_job_at_once_still_asks_before_moving(start):
    assert "실행 컵" not in start(["컵"])[1]
    assert start(["컵"], "\n")[1][-1] == "실행 컵"


def boards(r) -> list:
    """보인 목록마다의 표시 (한 목록은 1번부터)."""
    out = []
    for line in r.stdout.splitlines():
        if line.startswith("  [") and "]" in line:
            if "] 1. " in line:
                out.append([])
            out[-1].append(line[3])
    return out


def test_the_list_is_ticked_one_by_one(start):
    r, _ = start(["--steps"], "\n" * 6)
    assert ["".join(b) for b in boards(r)] == ["▶     ", "✓▶    ", "✓✓▶   ", "✓✓✓▶  ", "✓✓✓✓▶ ", "✓✓✓✓✓▶"], r.stdout


def test_a_failed_check_is_not_ticked(start):
    r, _ = start(["--steps"], "\n" * 6, check=1)
    assert "".join(boards(r)[-1]) == "✓✓✓✓!▶"


@pytest.mark.parametrize("args,n", [(["--check"], 4), (["컵"], 4), (["--prepare"], 3), (["--steps", "--text"], 6), (["--text", "--steps"], 6)])
def test_the_list_has_only_what_will_be_done(start, args, n):
    assert len(boards(start(args, "\n")[0])[0]) == n


def test_no_list_when_all_at_once(start):
    assert boards(start(["--all"])[0]) == []


@pytest.mark.parametrize("check,ticks", [(0, "✓✓✓✓✓▶"), (1, "✓✓✓✓!▶")])
def test_by_default_it_goes_on_by_itself_and_ticks(start, check, ticks):
    r, did = start([], check=check)
    seen = ["".join(b) for b in boards(r)]
    assert did == [*ALL, "실행 --check", "실행 --voice"] and seen[:3] == ["▶     ", "✓▶    ", "✓✓▶   "] and seen[-1] == ticks
    assert "Enter" not in r.stdout + r.stderr and "비상정지" in r.stdout


def test_what_does_not_get_ready_is_crossed_and_ends_it(start, tmp_path):
    (tmp_path / "bin/ros2").write_text("#!/bin/bash\n")
    f = tmp_path / "tools/integrated/start.sh"
    f.write_text(f.read_text().replace("driver 60 stop_service", "driver 1 stop_service"))
    r, did = start([])
    assert did == ["드라이버"] and r.returncode == 1 and "".join(boards(r)[-1]) == "✗     "


@pytest.fixture
def real(start, tmp_path):
    """켠 것이 진짜로 남아 있는 가짜 프로그램 (sleep). 남은 수를 센다."""
    f = tmp_path / "bin/setsid"
    f.write_text(f.read_text() + "exec /usr/bin/setsid env --default-signal=INT sleep 61.7\n")
    pids = tmp_path / "logs/integrated/pids"

    def left():
        got = [line.split()[0] for line in pids.read_text().splitlines()] if pids.exists() else []
        return sum(Path(f"/proc/{p}").exists() for p in got)
    yield start, left
    start(["--stop"])
    assert left() == 0


def test_when_the_program_ends_the_rest_goes_off_too(real):
    start, left = real
    r, _ = start([])
    assert r.returncode == 0 and left() == 0 and r.stdout.count("끄는 중") == 4 and "모두 껐습니다" in r.stdout


@pytest.mark.parametrize("args,ends,on", [([], 1, 4), (["--check"], 0, 3), (["--prepare"], 0, 3)])
def test_what_is_needed_next_stays_on(real, args, ends, on):
    """팔이 멈춰 선 채 끝나면 홈으로 보낼 드라이버가 있어야 한다."""
    start, left = real
    r, _ = start(args, ends=ends)
    assert left() == on and r.returncode == ends and "--stop" in r.stdout + "--stop" * (args == ["--prepare"])
    assert ("go_home" in r.stdout) is bool(ends)


def test_what_someone_else_started_is_left_and_told(start, tmp_path):
    (tmp_path / "log").write_text("arm_driver\n")
    r, _ = start([])
    assert "그대로 둠 (따로 켠 것): 로봇 드라이버" in r.stdout and "끄는 중: 로봇 드라이버" not in r.stdout
