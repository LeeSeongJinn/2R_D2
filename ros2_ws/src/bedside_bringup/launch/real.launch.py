"""실제 로봇용. **사람이 직접 실행한다** (CLAUDE.md 하드웨어 안전 규칙). 저장소 최상위에서:

  1) 로봇 드라이버를 켠다 (docs/HW_SETUP.md, tools/robot/). 손목 카메라는 따로 켜거나 여기서 wrist:=true
  2) python -m bedside_bringup.ready                     무엇이 빠졌는지 (로봇을 움직이지 않는다)
  3) python tools/act/fetch_server.py --real             다른 터미널. 비상정지 확인을 묻는다
  4) ros2 launch bedside_bringup real.launch.py camera:=2

켜는 것만으로 팔이 움직이지 않는다. "물통 줘" → "응"이면 움직인다. 비상정지 옆에 사람이 있어야 한다.
음성과 물체 인식은 pm2가 켠다 (docs/SETUP.md '무엇을 어디서 켜나'). pm2가 없는 PC에서는 voice:=true perception:=true를 붙인다. 둘 다 쓰면 두 개씩 뜬다
다른 PC에서 도는 것은 끈다: human:=false
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {"arm": ("fetch_real", "fetch_real: 집어서 건네기 (로봇 서버). real: 바라보기만"),
        "camera": ("", "사람 감시용 고정 카메라: 번호, 이름 일부, 주소"),
        "llm": ("claude", "claude, gpt, fake"), "store": ("file", "file 또는 neo4j"), "patient_id": ("", "neo4j의 환자"),
        "voice": ("false", "마이크. pm2가 켠다"), "human": ("true", "사람 감시"), "perception": ("false", "물체 인식. pm2가 켠다"),
        "wrist": ("false", "손목 카메라"), "vla": ("", "VLA 모델 폴더. 비우면 켜지 않는다"),
        "watch_people": ("true", "false: 사람 감시 없이 움직인다. 팔 근처를 비운 시험에서만"), "direct": ("false", "true: 휴지는 '드릴까요?'를 묻지 않고 바로 뽑는다")}


def generate_launch_description():
    root = os.getcwd()

    def nodes(context):
        v = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
        if v["arm"] not in ("fetch_real", "real"):
            raise SystemExit("real.launch.py의 arm은 fetch_real 또는 real")
        if v["human"] == "true" and not v["camera"]:
            raise SystemExit("사람 감시용 카메라를 정해 주세요: camera:=번호 (사람 감시를 다른 PC에서 하면 human:=false)")
        py = lambda env: f"{root}/venvs/{env}/bin/python"  # noqa: E731
        db = {"root": root, "store": v["store"], "patient_id": v["patient_id"]}
        neo = py("bedside") if v["store"] == "neo4j" else None
        out = [Node(package="bedside_robot", executable="robot", output="screen", prefix=neo, parameters=[{**db, "arm": v["arm"], "watch_people": v["watch_people"] != "false"}]),
               Node(package="bedside_manager", executable="manager", output="screen", prefix=py("bedside"), parameters=[{**db, "llm": v["llm"], "mode": "real", "direct": v["direct"] == "true"}]),
               Node(package="bedside_gaze", executable="gaze", output="screen", prefix=neo, parameters=[db])]
        side = {"voice": [py("bedside"), "-m", "bedside_voice.voice_node"],
                "human": [py("human"), "-m", "bedside_gaze.human_node", "--ros-args", "-p", f"root:={root}", "-p", f"camera:={v['camera']}"],
                "perception": [py("detect"), "-m", "bedside_perception.perception_node", "--ros-args", "-p", f"root:={root}"],
                "wrist": ["env", "CAM_FPS=30", f"{root}/tools/robot/camera_topic.sh"]}
        if v["vla"]:                                    # 저절로 다시 켜지 않는다: 뽑는 도중에 새로 시작하면 안 된다
            out.append(ExecuteProcess(cmd=["env", "-u", "PYTHONPATH", py("smolvla"), f"{root}/ros2_ws/src/bedside_vla/bedside_vla/policy_server.py", "--port", "8790", "--model", v["vla"]],
                                      cwd=root, output="screen"))
        # 죽으면 robot이 신호 끊김으로 멈춘다. 다시 켜져도 정지는 사람이 풀어야 한다
        return out + [ExecuteProcess(cmd=cmd, cwd=root, output="screen", respawn=True, respawn_delay=2.0) for k, cmd in side.items() if v[k] == "true"]

    return LaunchDescription([DeclareLaunchArgument(k, default_value=d, description=text) for k, (d, text) in ARGS.items()]
                             + [SetEnvironmentVariable("ROS_DOMAIN_ID", "60"), OpaqueFunction(function=nodes)])
