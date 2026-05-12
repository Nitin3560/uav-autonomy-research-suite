# failure_aware_swarm_ros2

ROS 2 bridge package for the existing failure-aware PyBullet UAV swarm simulator.

## What It Provides

- `/swarm/poses` (`geometry_msgs/PoseArray`): truth poses for all drones.
- `/drone_<i>/odom` (`nav_msgs/Odometry`): truth odometry for each drone.
- `/swarm/diagnostics` (`diagnostic_msgs/DiagnosticArray`): sim time, connectivity, comm scale, and fault counts.
- `/swarm/motor_rpms` (`std_msgs/Float32MultiArray`): optional flattened external RPM command input with `num_drones * 4` values.
- `/drone_<i>/motor_rpms` (`std_msgs/Float32MultiArray`): optional per-drone RPM command input with 4 values.

By default, the node runs the existing PID controller internally against the configured trajectory. Set
`use_internal_pid: false` to drive the simulator from ROS topics.

## Build

ROS 2 is not installed with `pip install ros2`. If `ros2` or `colcon` says
`command not found`, install/source a ROS 2 distro first. On macOS, see the
workspace-level Docker instructions in `ros2_ws/README.md`.

From this repository root:

```bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

If you build from another directory or without `--symlink-install`, set `repo_root` in
`config/ros2_bridge.yaml` to the absolute path of this repository.

## Run

```bash
ros2 launch failure_aware_swarm_ros2 sim_failure_aware.launch.py
```

To inspect topics:

```bash
ros2 topic list
ros2 topic echo /swarm/diagnostics
ros2 topic echo /drone_0/odom
```

## External Command Mode

Set `use_internal_pid: false` in `config/ros2_bridge.yaml`, then publish RPMs:

```bash
ros2 topic pub /drone_0/motor_rpms std_msgs/msg/Float32MultiArray "{data: [0.0, 0.0, 0.0, 0.0]}"
```

Commands time out after `command_timeout_s`; if no fresh command is received, the node sends zero RPMs.
