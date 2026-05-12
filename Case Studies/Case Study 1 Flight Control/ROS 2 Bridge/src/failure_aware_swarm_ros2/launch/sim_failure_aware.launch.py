from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution


def generate_launch_description():
    config_file = LaunchConfiguration("bridge_config")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "bridge_config",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("failure_aware_swarm_ros2"), "config", "ros2_bridge.yaml"]
                ),
                description="ROS 2 parameter YAML for the PyBullet bridge.",
            ),
            Node(
                package="failure_aware_swarm_ros2",
                executable="pybullet_sim_node",
                name="pybullet_sim_node",
                output="screen",
                parameters=[config_file],
            ),
        ]
    )
