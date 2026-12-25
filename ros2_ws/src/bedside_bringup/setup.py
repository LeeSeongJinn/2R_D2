from glob import glob

from setuptools import find_packages, setup

setup(
    name="bedside_bringup",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_bringup"]),
                ("share/bedside_bringup", ["package.xml"]), ("share/bedside_bringup/launch", glob("launch/*.launch.py")),
                ("share/bedside_bringup/urdf", glob("urdf/*.urdf")), ("share/bedside_bringup/meshes", glob("meshes/*.stl"))],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ['fake_inputs = bedside_bringup.fake_inputs:main', 'ready = bedside_bringup.ready:main']},
)
