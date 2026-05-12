# ROS 2 Workspace

This workspace contains the `failure_aware_swarm_ros2` bridge package.

## Important

ROS 2 is not installed with `pip install ros2`. The `ros2` CLI, `rclpy`, message packages,
and `colcon` come from a ROS 2 distribution install.

On macOS, the least painful route is usually Docker with an Ubuntu ROS image. Native macOS
ROS 2 is possible, but the official path is a source build and is much more fragile.

## Docker Route

Install Docker Desktop first, then from this directory:

```bash
docker compose up --build
```

That builds a ROS 2 Jazzy container, builds this workspace with `colcon`, and launches:

```bash
ros2 launch failure_aware_swarm_ros2 sim_failure_aware.launch.py
```

For an interactive shell instead:

```bash
docker compose run --build ros2 bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch failure_aware_swarm_ros2 sim_failure_aware.launch.py
```

## Native macOS Route

Follow the official ROS 2 macOS source-build docs for your target distro, then install
`colcon`, source that ROS install, and build this workspace:

```bash
cd /Users/nitin/Desktop/failure/ros2_ws
colcon build --symlink-install
source install/setup.zsh
ros2 launch failure_aware_swarm_ros2 sim_failure_aware.launch.py
```

If `ros2` or `colcon` says `command not found`, the ROS 2 environment has not been installed
or sourced yet.
