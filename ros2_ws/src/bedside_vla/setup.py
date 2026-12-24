from setuptools import find_packages, setup

setup(
    name="bedside_vla",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_vla"]),
                ("share/bedside_vla", ["package.xml"])],
    install_requires=["setuptools"],
)
