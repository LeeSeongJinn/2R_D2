from setuptools import find_packages, setup

setup(
    name="bedside_voice",
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    package_data={"bedside_voice": ["models/*"]},
    data_files=[("share/ament_index/resource_index/packages", ["resource/bedside_voice"]),
                ("share/bedside_voice", ["package.xml"])],
    install_requires=["setuptools"],
)
