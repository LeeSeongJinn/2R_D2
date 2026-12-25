"""robot(가짜 팔), manager, gaze(시선 입구)를 띄운다. 저장소 최상위에서 실행한다. fake_inputs는 따로 실행한다."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from bedside_bringup.mock_setup import prepare_mock


def generate_launch_description():
    root = os.getcwd()
    prepare_mock(root)

    def nodes(context):
        llm, store, patient_id = (LaunchConfiguration(n).perform(context) for n in ("llm", "store", "patient_id"))
        desk, port = (LaunchConfiguration(n).perform(context) for n in ("desk", "gaze_port"))
        arm = LaunchConfiguration("arm").perform(context)
        if arm not in ("mock", "fetch"):
            raise SystemExit("mock.launch.py의 arm은 mock 또는 fetch")
        # claude(anthropic), gpt(langchain-openai)와 neo4j(드라이버)는 가상환경의 패키지가 필요하다
        venv = f"{root}/venvs/bedside/bin/python"
        db = {"root": root, "store": store, "patient_id": patient_id}
        screen = LaunchConfiguration("screen").perform(context) == "true"
        extra = [ExecuteProcess(cmd=[venv, f"{root}/backend/app/main.py", "--store", store, "--patient", patient_id],
                                output="screen"),
                 ExecuteProcess(cmd=[venv, f"{root}/tools/screen_input.py"], output="screen")] if screen else []
        return extra + [Node(package="bedside_robot", executable="robot", output="screen",
                     prefix=venv if store == "neo4j" else None, parameters=[{**db, "arm": arm}]),
                Node(package="bedside_manager", executable="manager", output="screen",
                     prefix=venv if llm != "fake" or store == "neo4j" else None,
                     parameters=[{**db, "llm": llm}]),
                Node(package="bedside_gaze", executable="gaze", output="screen",
                     prefix=venv if store == "neo4j" else None, parameters=[{**db, "desk": desk, "port": int(port)}])]

    return LaunchDescription([
        DeclareLaunchArgument("llm", default_value="fake", description="fake, claude, gpt"),
        DeclareLaunchArgument("arm", default_value="mock",
                              description="mock: 가짜 팔. fetch: 모의 로봇 서버(python tools/act/fetch_server.py)에 맡긴다"),
        DeclareLaunchArgument("store", default_value="file", description="file 또는 neo4j"),
        DeclareLaunchArgument("patient_id", default_value="", description="neo4j의 환자. 비면 설정값"),
        DeclareLaunchArgument("screen", default_value="false", description="true면 환자 화면(backend, 입력)도 켠다"),
        DeclareLaunchArgument("desk", default_value="logs/gaze/desk_to_robot.json",
                              description="책상 위치 파일. 없으면 시선 직선은 쓰지 않고 물건 이름만"),
        DeclareLaunchArgument("gaze_port", default_value="8766", description="시선 프로그램이 보내는 곳"),
        SetEnvironmentVariable("ROS_DOMAIN_ID", "77"),
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        OpaqueFunction(function=nodes),
    ])
