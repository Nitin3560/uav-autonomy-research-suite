from setuptools import find_packages, setup

package_name = "failure_aware_swarm_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (f"share/{package_name}/launch", ["launch/sim_failure_aware.launch.py"]),
        (f"share/{package_name}/config", ["config/ros2_bridge.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nitin",
    maintainer_email="nitin@example.com",
    description="ROS 2 bridge nodes for the failure-aware PyBullet UAV swarm simulator.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "pybullet_sim_node = failure_aware_swarm_ros2.pybullet_sim_node:main",
        ],
    },
)
