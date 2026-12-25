"""robot(가짜 팔)과 manager를 띄운다. 저장소 최상위에서 실행한다. fake_inputs는 따로 실행한다."""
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
        # gpt(langchain-openai)와 neo4j(드라이버)는 가상환경의 패키지가 필요하다
        venv = f"{root}/venvs/bedside/bin/python"
        db = {"root": root, "store": store, "patient_id": patient_id}
        screen = LaunchConfiguration("screen").perform(context) == "true"
        extra = [ExecuteProcess(cmd=[venv, f"{root}/backend/app/main.py", "--store", store, "--patient", patient_id],
                                output="screen"),
                 ExecuteProcess(cmd=[venv, f"{root}/tools/screen_input.py"], output="screen")] if screen else []
        return extra + [Node(package="bedside_robot", executable="robot", output="screen",
                     prefix=venv if store == "neo4j" else None, parameters=[{**db, "arm": "mock"}]),
                Node(package="bedside_manager", executable="manager", output="screen",
                     prefix=venv if llm == "gpt" or store == "neo4j" else None,
                     parameters=[{**db, "llm": llm}])]

    return LaunchDescription([
        DeclareLaunchArgument("llm", default_value="fake", description="fake 또는 gpt"),
        DeclareLaunchArgument("store", default_value="file", description="file 또는 neo4j"),
        DeclareLaunchArgument("patient_id", default_value="", description="neo4j의 환자. 비면 설정값"),
        DeclareLaunchArgument("screen", default_value="false", description="true면 환자 화면(backend, 입력)도 켠다"),
        SetEnvironmentVariable("ROS_DOMAIN_ID", "77"),
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        OpaqueFunction(function=nodes),
    ])
