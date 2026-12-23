"""robot(가짜 팔)과 manager를 띄운다. 저장소 최상위에서 실행한다. fake_inputs는 따로 실행한다."""
import os

from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node

from bedside_bringup.mock_setup import prepare_mock


def generate_launch_description():
    root = os.getcwd()
    prepare_mock(root)
    params = [{"root": root}]
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "77"),
        SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST"),
        Node(package="bedside_robot", executable="robot", output="screen",
             parameters=[{"root": root, "arm": "mock"}]),
        Node(package="bedside_manager", executable="manager", output="screen", parameters=params),
    ])
