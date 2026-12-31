"""tools/integrated/start.sh의 켜는 순서. 모든 프로그램을 가짜로 바꾼 임시 폴더에서 돌린다. 아무것도 켜지 않고 로봇을 움직이지 않는다."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FAKE = {
    "setsid": 'echo "$*" >> "$LOG"\n',
    "ss": 'case "$*" in *8792*) grep -q "port 8792" "$LOG" && echo x;; *8000*) grep -q screen.sh "$LOG" && echo x;; *12345*) [ -e "$LOG.lost" ] || echo x;; esac; exit 0\n',
    "pgrep": 'case "$*" in *control_node*) grep -q arm_driver "$LOG" && [ ! -e "$LOG.off" ];; *realsense*|*ealsense*) grep -q camera_topic "$LOG";; *main*) grep -q screen.sh "$LOG";; *) exit 1;; esac\n',
    "ros2": 'case "$*" in *"service call"*) [ -e "$LOG.lost" ] || echo "CheckMotion_Response(status=0, success=True)";; *) echo /dsr01/motion/move_stop;; esac\n',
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
    (tmp_path / "tools/robot/arm_run.sh").write_text('#!/bin/bash\necho "RUN $*" >> "$LOG"\n[[ "$*" != *arm_halt* ]] || exit ${HALT:-0}\n[[ "$*" != *--check* ]] || exit ${CHECK:-0}\nexit ${RUN:-0}\n')
    for f in [*(tmp_path / "bin").iterdir(), *(tmp_path / "tools").rglob("*.sh")]:
        f.chmod(0o755)
    log = tmp_path / "log"
    log.touch()

    def run(args, keys="", check=0, ends=0, halt=0):
        env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOG": str(log), "HOME": str(tmp_path), "CUP_MODEL": str(tmp_path / "m"), "CHECK": str(check), "RUN": str(ends), "HALT": str(halt)}
        r = subprocess.run([str(tmp_path / "tools/integrated/start.sh"), *args], input=keys, env=env, capture_output=True, text=True, timeout=50)
        names = {"arm_driver": "드라이버", "camera_topic": "카메라", "port 8792": "모델", "screen.sh": "화면"}
        did = [line if line.startswith("RUN") else next(v for k, v in names.items() if k in line) for line in log.read_text().splitlines()]
        return r, [d.replace("RUN tools/integrated/run.py", "실행") for d in did]
    return run


ALL = ["드라이버", "카메라", "모델", "화면"]


@pytest.mark.parametrize("n", range(6))
def test_it_waits_for_enter_before_each(start, n):
    """Enter를 n번 누르면 n가지만 한다."""
    r, did = start(["--steps", "--text"], "\n" * n)
    assert did == [*ALL, "실행"][:n], (r.stdout, r.stderr)


def test_what_is_already_on_is_not_started_again_but_moving_is_still_asked(start):
    start(["--steps"], "\n" * 4)
    r, did = start(["--steps"], "\n" * 3)                         # 드라이버, 카메라, 모델. 화면은 이미 켜져 있어 묻지 않는다
    assert did == ALL and "그만둡니다" in r.stdout


def test_q_stops_and_leaves_the_program_unstarted(start):
    r, did = start(["--steps"], "\n\n\n\nq\n")
    assert did == ALL and r.returncode == 0 and "그만둡니다" in r.stdout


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
    assert ["".join(b) for b in boards(r)] == ["▶    ", "✓▶   ", "✓✓▶  ", "✓✓✓▶ ", "✓✓✓✓▶"], r.stdout


@pytest.mark.parametrize("args,n", [(["--check"], 4), (["컵"], 4), (["--prepare"], 3), (["--steps", "--text"], 5), (["--text", "--steps"], 5)])
def test_the_list_has_only_what_will_be_done(start, args, n):
    assert len(boards(start(args, "\n")[0])[0]) == n


def test_no_list_when_all_at_once(start):
    assert boards(start(["--all"])[0]) == []


def test_by_default_it_goes_on_by_itself_and_ticks(start):
    """물건 자리는 통합 프로그램이 켜지면서 한 번만 잰다: 따로 --check를 돌리지 않는다."""
    r, did = start([])
    seen = ["".join(b) for b in boards(r)]
    assert did == [*ALL, "실행 --voice"] and seen[:3] == ["▶    ", "✓▶   ", "✓✓▶  "] and seen[-1] == "✓✓✓✓▶"
    assert "Enter" not in r.stdout + r.stderr and "비상정지" in r.stdout


def test_what_does_not_get_ready_is_crossed_and_ends_it(start, tmp_path):
    (tmp_path / "bin/ros2").write_text("#!/bin/bash\n")
    f = tmp_path / "tools/integrated/start.sh"
    f.write_text(f.read_text().replace("driver 60 driver_ready", "driver 1 driver_ready"))
    r, did = start([])
    assert did == ["드라이버"] and r.returncode == 1 and "".join(boards(r)[-1]) == "✗    "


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


@pytest.mark.parametrize("args", [["--check"], ["--prepare"]])
def test_what_is_needed_next_stays_on(real, args):
    start, left = real
    r, did = start(args)
    assert left() == 3 and r.returncode == 0 and "RUN tools/robot/arm_halt.py" not in did


@pytest.mark.parametrize("ends", [1, 139])
def test_when_the_program_fails_the_arm_is_stopped_and_all_goes_off(real, ends):
    """오류(1)로 끝나든 죽든(139) 정지를 먼저 보내고 모두 끈다 (2026-12-30 사용자)."""
    start, left = real
    r, did = start([], ends=ends)
    assert did[-1] == "RUN tools/robot/arm_halt.py" and left() == 0 and r.returncode == ends
    assert "모두 껐습니다" in r.stdout and "다시 켜면" in r.stdout


def test_the_driver_stays_if_the_arm_may_still_move(real):
    start, left = real
    r, _ = start([], ends=1, halt=1)
    assert left() == 4 and r.returncode == 1 and "비상정지" in r.stdout and "모두 껐습니다" not in r.stdout


def test_a_driver_that_lost_the_robot_goes_off_even_if_not_sure(real, tmp_path):
    start, left = real
    run = tmp_path / "tools/robot/arm_run.sh"
    run.write_text(run.read_text().replace("#!/bin/bash\n", '#!/bin/bash\n[[ "$*" != *run.py* ]] || touch "$LOG.lost"\n'))
    r, _ = start([], ends=1, halt=1)
    assert left() == 0 and "모두 껐습니다" in r.stdout


def test_what_was_just_started_goes_off_when_something_is_not_ready(real, tmp_path):
    start, left = real
    f = tmp_path / "tools/integrated/start.sh"
    f.write_text(f.read_text().replace("model 90 port 8792", "model 1 false"))
    r, _ = start([])
    assert r.returncode == 1 and left() == 0 and "이번에 켠 것을 끕니다" in r.stdout


def test_what_someone_else_started_is_left_and_told(start, tmp_path):
    (tmp_path / "log").write_text("arm_driver\n")
    r, _ = start([])
    assert "그대로 둠 (따로 켠 것): 로봇 드라이버" in r.stdout and "끄는 중: 로봇 드라이버" not in r.stdout


def test_a_driver_that_lost_the_robot_is_never_ready(start, tmp_path):
    """서비스 이름은 보이지만 답이 없다. 남이 켠 것이면 끄지 않고 알린다 (2026-12-30: "준비됨"으로 넘어가 run.py가 죽었다)."""
    (tmp_path / "log").write_text("arm_driver\n")
    (tmp_path / "log.lost").touch()
    r, did = start([])
    assert did == ["드라이버"] and r.returncode == 1 and "끊겼습니다" in r.stdout and "준비됨" not in r.stdout
    assert "끊김  로봇 드라이버" in start(["--status"])[0].stdout


def test_our_driver_that_lost_the_robot_is_restarted(real, tmp_path):
    start, _ = real
    f = tmp_path / "tools/integrated/start.sh"
    f.write_text(f.read_text().replace("gap=10", "gap=0"))
    start(["--prepare"])
    old = (tmp_path / "logs/integrated/pids").read_text().splitlines()[0].split()[0]
    (tmp_path / "log.lost").touch()
    pg, sid = tmp_path / "bin/pgrep", tmp_path / "bin/setsid"         # 드라이버는 처음 켠 것이 살아 있거나 다시 켠 뒤에만 보인다. 다시 켜면 로봇과 이어진다
    pg.write_text(pg.read_text().replace('[ ! -e "$LOG.off" ]', f'{{ kill -0 {old} 2>/dev/null || [ ! -e "$LOG.lost" ]; }}'))
    sid.write_text(sid.read_text().replace("exec ", 'rm -f "$LOG.lost"\nexec ', 1))
    r, did = start(["--prepare"])
    assert did == ["드라이버", "카메라", "모델", "드라이버"] and r.returncode == 0 and "껐다 켭니다" in r.stdout, (r.stdout, r.stderr)
    assert not Path(f"/proc/{old}").exists()


def test_a_slow_driver_still_linked_is_not_killed(real, tmp_path):
    """로봇과 이어져 있으면 답이 없어도 끄지 않는다. 팔이 움직이는 중일 수 있다."""
    start, left = real
    start(["--prepare"])
    (tmp_path / "bin/ros2").write_text("#!/bin/bash\necho /dsr01/motion/move_stop\n")
    f = tmp_path / "tools/integrated/start.sh"
    f.write_text(f.read_text().replace("driver 60 driver_ready", "driver 1 driver_ready"))
    r, _ = start([])
    assert r.returncode == 1 and left() == 3 and "껐다 켭니다" not in r.stdout


def test_mix_turns_on_three_models_and_tells_the_program(start, tmp_path):
    ss = tmp_path / "bin/ss"
    ss.write_text(ss.read_text().replace('case "$*" in', 'case "$*" in *8791*) grep -q "port 8791" "$LOG" && echo x;; *8793*) grep -q "port 8793" "$LOG" && echo x;;', 1))
    for d in ("first/checkpoints/050000", "cup_v1/checkpoints/010000"):
        p = tmp_path / "ros2_ws/src/bedside_robot/handover/data/act/runs" / d / "pretrained_model"
        p.mkdir(parents=True)
        (p / "model.safetensors").touch()
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOG": str(tmp_path / "log"), "HOME": str(tmp_path), "CUP_MODEL": str(tmp_path / "m")}
    r = subprocess.run([str(tmp_path / "tools/integrated/start.sh"), "--all", "--mix", "--text", "--measured"], env=env, capture_output=True, text=True, timeout=50)
    log = (tmp_path / "log").read_text()
    assert all(f"--port {p} --model" in log for p in (8791, 8792, 8793)), (r.stdout, r.stderr)
    assert "first/checkpoints/050000" in log and "cup_v1/checkpoints/010000" in log
    assert "RUN tools/integrated/run.py --measured --mix" in log
