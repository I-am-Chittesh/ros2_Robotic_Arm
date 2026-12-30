'''
rl pkg
'''

from setuptools import find_packages, setup

package_name = "rlpkg"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Chittesh",
    maintainer_email="iamchitteshd@gmail.com",
    description="Zero-shot MuJoCo-to-Gazebo Residual RL deployment for 6-DOF arm",
    license="MIT",
    entry_points={
        "console_scripts": [
            "policyconv = rlpkg.policyconv:main",
            "ros2nodes = rlpkg.ros2nodes:main",
            "benchmark = rlpkg.benchmark:main",
            "armcontrol = rlpkg.armcontrol:main",
        ],
    },
)
