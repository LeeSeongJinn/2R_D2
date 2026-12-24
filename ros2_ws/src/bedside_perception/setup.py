from setuptools import find_packages, setup

setup(
    name="bedside_perception",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_perception"]),
                ("share/bedside_perception", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["perception = bedside_perception.perception_node:main"]},
)
