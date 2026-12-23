from glob import glob

from setuptools import find_packages, setup

setup(
    name="bedside_manager",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_manager"]),
                ("share/bedside_manager", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ['manager = bedside_manager.manager_node:main']},
)
