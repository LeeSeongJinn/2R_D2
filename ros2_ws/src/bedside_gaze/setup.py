from glob import glob

from setuptools import find_packages, setup

setup(
    name="bedside_gaze",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_gaze"]),
                ("share/bedside_gaze", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ['gaze = bedside_gaze.gaze_node:main', 'human = bedside_gaze.human_node:main']},
)
