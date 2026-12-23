from glob import glob

from setuptools import find_packages, setup

setup(
    name="bedside_robot",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_robot"]),
                ("share/bedside_robot", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ['robot = bedside_robot.robot_node:main']},
)
