"""robot(가짜 팔)과 manager를 띄운다. 저장소 최상위에서 실행한다. fake_inputs는 따로 실행한다."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from bedside_bringup.mock_setup import prepare_mock


def generate_launch_description():
    root = os.getcwd()
    prepare_mock(root)

    def manager(context):
        llm = LaunchConfiguration("llm").perform(context)
        # gpt는 가상환경의 패키지(langchain-openai)가 필요하다
        prefix = f"{root}/venvs/bedside/bin/python" if llm == "gpt" else None
        return [Node(package="bedside_manager", executable="manager", output="screen", prefix=prefix,
                     parameters=[{"root": root, "llm": llm}])]

    return LaunchDescription([
        DeclareLaunchArgument("llm", default_value="fake", description="fake 또는 gpt"),
        SetEnvironmentVariable("ROS_DOMAIN_ID", "77"),
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        Node(package="bedside_robot", executable="robot", output="screen",
             parameters=[{"root": root, "arm": "mock"}]),
        OpaqueFunction(function=manager),
    ])
