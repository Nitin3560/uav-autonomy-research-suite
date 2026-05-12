from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


def _find_repo_root(repo_root_param: str) -> Path:
    if repo_root_param:
        root = Path(repo_root_param).expanduser().resolve()
        if (root / "src" / "env_factory.py").exists():
            return root
        raise FileNotFoundError(f"repo_root does not look like this repository: {root}")

    candidates = [Path.cwd(), *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / "src" / "env_factory.py").exists():
            return candidate

    raise FileNotFoundError(
        "Could not infer repo_root. Set the 'repo_root' ROS parameter to /Users/nitin/Desktop/failure."
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _pose_from_state(state: np.ndarray) -> Pose:
    pose = Pose()
    pose.position.x = float(state[0])
    pose.position.y = float(state[1])
    pose.position.z = float(state[2])
    pose.orientation.x = float(state[3])
    pose.orientation.y = float(state[4])
    pose.orientation.z = float(state[5])
    pose.orientation.w = float(state[6])
    return pose


class PyBulletSwarmSimNode(Node):
    """ROS 2 facade over the existing PyBullet UAV swarm simulation."""

    def __init__(self) -> None:
        super().__init__("pybullet_sim_node")

        self.declare_parameter("config", "configs/scenario_failure_aware_pybullet.yaml")
        self.declare_parameter("repo_root", "")
        self.declare_parameter("seed", 1)
        self.declare_parameter("use_internal_pid", True)
        self.declare_parameter("command_timeout_s", 0.25)
        self.declare_parameter("publish_rate_hz", 48.0)
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("child_frame_prefix", "drone_")

        self.repo_root = _find_repo_root(str(self.get_parameter("repo_root").value or ""))
        sys.path.insert(0, str(self.repo_root))

        from src.controllers.pid import PIDController
        from src.disturbances import DisturbanceModel
        from src.env_factory import make_env
        from src.faults import FaultInjector
        from src.metrics import connectivity_rate
        from src.trajectories import formation_offsets, p_ref

        self._PIDController = PIDController
        self._DisturbanceModel = DisturbanceModel
        self._FaultInjector = FaultInjector
        self._connectivity_rate = connectivity_rate
        self._formation_offsets = formation_offsets
        self._make_env = make_env
        self._p_ref = p_ref

        config_param = Path(str(self.get_parameter("config").value))
        self.config_path = config_param if config_param.is_absolute() else self.repo_root / config_param
        self.cfg = _load_yaml(self.config_path)
        self.cfg.setdefault("sim", {})
        self.cfg["sim"]["seed"] = int(self.get_parameter("seed").value)

        self.handles = self._make_env(self.cfg)
        self.env = self.handles.env
        self.dt_sim = float(self.handles.dt_sim)
        self.dt_ctrl = float(self.handles.dt_ctrl)
        self.cfg["sim"]["ctrl_hz"] = int(round(1.0 / self.dt_ctrl))

        self.n = int((self.cfg.get("sim", {}) or {}).get("num_drones", 1))
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.child_frame_prefix = str(self.get_parameter("child_frame_prefix").value)
        self.use_internal_pid = bool(self.get_parameter("use_internal_pid").value)
        self.command_timeout_s = float(self.get_parameter("command_timeout_s").value)
        publish_rate_hz = float(self.get_parameter("publish_rate_hz").value)

        self.ctrl_decim = max(1, int(round(self.dt_ctrl / self.dt_sim)))
        self.publish_decim = max(1, int(round((1.0 / max(publish_rate_hz, 1e-6)) / self.dt_sim)))
        self.step_index = 0
        self.t = 0.0

        self.disturbance = self._DisturbanceModel(self.cfg, seed=int(self.cfg["sim"]["seed"]))
        self.fault = self._FaultInjector((self.cfg.get("faults", {}) or {}))
        self.offsets = self._formation_offsets(self.cfg, self.n)
        self.comm_range_m = float((self.cfg.get("sim", {}) or {}).get("comm_range_m", 10.0))

        self.obs, _ = self.env.reset(seed=int(self.cfg["sim"]["seed"]))
        self.action = np.zeros((self.n, 4), dtype=float)
        self.last_external_action = np.zeros((self.n, 4), dtype=float)
        self.last_external_command_time: float | None = None

        self.pid_bank = [self._PIDController(self.cfg, self.env.DRONE_MODEL) for _ in range(self.n)]
        for pid in self.pid_bank:
            if hasattr(pid, "reset"):
                pid.reset()

        self.pose_pub = self.create_publisher(PoseArray, "/swarm/poses", 10)
        self.diag_pub = self.create_publisher(DiagnosticArray, "/swarm/diagnostics", 10)
        self.odom_pubs = [
            self.create_publisher(Odometry, f"/drone_{i}/odom", 10)
            for i in range(self.n)
        ]

        self.command_subs = [
            self.create_subscription(Float32MultiArray, "/swarm/motor_rpms", self._on_swarm_motor_rpms, 10)
        ]
        for i in range(self.n):
            self.command_subs.append(
                self.create_subscription(
                    Float32MultiArray,
                    f"/drone_{i}/motor_rpms",
                    lambda msg, drone_id=i: self._on_drone_motor_rpms(drone_id, msg),
                    10,
                )
            )

        self.timer = self.create_timer(self.dt_sim, self._tick)
        self.get_logger().info(
            "Started PyBullet swarm bridge with "
            f"{self.n} drones, config={self.config_path}, internal_pid={self.use_internal_pid}"
        )

    def destroy_node(self) -> bool:
        try:
            self.env.close()
        except Exception as exc:
            self.get_logger().warn(f"Error while closing PyBullet environment: {exc}")
        return super().destroy_node()

    def _on_swarm_motor_rpms(self, msg: Float32MultiArray) -> None:
        values = np.asarray(msg.data, dtype=float)
        expected = self.n * 4
        if values.size != expected:
            self.get_logger().warn(f"/swarm/motor_rpms expected {expected} floats, got {values.size}")
            return
        self.last_external_action = values.reshape(self.n, 4)
        self.last_external_command_time = self.t

    def _on_drone_motor_rpms(self, drone_id: int, msg: Float32MultiArray) -> None:
        values = np.asarray(msg.data, dtype=float)
        if values.size != 4:
            self.get_logger().warn(f"/drone_{drone_id}/motor_rpms expected 4 floats, got {values.size}")
            return
        self.last_external_action[drone_id] = values
        self.last_external_command_time = self.t

    def _tick(self) -> None:
        self.t = self.step_index * self.dt_sim
        self.disturbance.apply_wind(self.env, self.t)

        if self.step_index % self.ctrl_decim == 0:
            self._update_control()

        self.obs, *_ = self.env.step(self.action)

        if self.step_index % self.publish_decim == 0:
            self._publish_state()

        self.step_index += 1

    def _measured_obs(self) -> list[np.ndarray]:
        measured = []
        for i, raw in enumerate(self.obs):
            state = np.asarray(raw, dtype=float).copy()
            state[0:3] = self.disturbance.gps_measurement(
                true_pos=state[0:3],
                t=self.t,
                dt=self.dt_sim,
            )
            pos, vel = self.fault.apply_sensing(i, state[0:3], state[10:13], self.t)
            state[0:3] = pos
            state[10:13] = vel
            measured.append(state)
        return measured

    def _update_control(self) -> None:
        failed_dist = self.disturbance.failed_drones(self.t, self.n)
        offline_mask = self.fault.offline_mask(self.n, self.t)
        failed = {i: bool(failed_dist.get(i, False) or offline_mask[i]) for i in range(self.n)}

        if self.use_internal_pid:
            measured = self._measured_obs()
            p_now, v_now = self._p_ref(self.cfg, self.t)
            for i in range(self.n):
                if failed.get(i, False):
                    self.action[i] = np.zeros(4, dtype=float)
                    continue
                target_pos = p_now + self.offsets[i]
                self.action[i] = self.pid_bank[i].compute_rpms(
                    measured[i],
                    target_pos=target_pos,
                    target_vel=v_now,
                    integrate_z=False,
                )
        else:
            has_fresh_command = (
                self.last_external_command_time is not None
                and (self.t - self.last_external_command_time) <= self.command_timeout_s
            )
            self.action = self.last_external_action.copy() if has_fresh_command else np.zeros((self.n, 4), dtype=float)

        for i in range(self.n):
            self.action[i], _ = self.fault.apply_control(i, self.action[i], self.t)

    def _publish_state(self) -> None:
        stamp = self.get_clock().now().to_msg()
        states = [np.asarray(o, dtype=float) for o in self.obs]

        poses = PoseArray()
        poses.header.stamp = stamp
        poses.header.frame_id = self.frame_id
        poses.poses = [_pose_from_state(state) for state in states]
        self.pose_pub.publish(poses)

        for i, state in enumerate(states):
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = self.frame_id
            odom.child_frame_id = f"{self.child_frame_prefix}{i}"
            odom.pose.pose = _pose_from_state(state)
            odom.twist.twist.linear.x = float(state[10])
            odom.twist.twist.linear.y = float(state[11])
            odom.twist.twist.linear.z = float(state[12])
            odom.twist.twist.angular.x = float(state[13])
            odom.twist.twist.angular.y = float(state[14])
            odom.twist.twist.angular.z = float(state[15])
            self.odom_pubs[i].publish(odom)

        self.diag_pub.publish(self._diagnostics(states, stamp))

    def _diagnostics(self, states: list[np.ndarray], stamp) -> DiagnosticArray:
        pos = np.stack([state[0:3] for state in states])
        comm_scale = self.fault.comm_range_scale(self.t)
        comm_range_eff = self.comm_range_m * comm_scale
        sensor_mask = self.fault.sensor_corrupt_mask(self.n, self.t)
        offline_mask = self.fault.offline_mask(self.n, self.t)
        try:
            connectivity = float(self._connectivity_rate(pos, comm_range_m=comm_range_eff, use_3d=False))
        except TypeError:
            connectivity = float(self._connectivity_rate(pos, comm_range=comm_range_eff))

        status = DiagnosticStatus()
        status.name = "failure_aware_swarm_ros2/pybullet_sim"
        status.hardware_id = "pybullet"
        status.level = DiagnosticStatus.OK if not np.any(offline_mask) else DiagnosticStatus.WARN
        status.message = "running"
        status.values = [
            KeyValue(key="sim_time_s", value=f"{self.t:.6f}"),
            KeyValue(key="num_drones", value=str(self.n)),
            KeyValue(key="connectivity_rate", value=f"{connectivity:.6f}"),
            KeyValue(key="comm_scale", value=f"{comm_scale:.6f}"),
            KeyValue(key="sensor_fault_count", value=str(int(np.sum(sensor_mask)))),
            KeyValue(key="offline_count", value=str(int(np.sum(offline_mask)))),
            KeyValue(key="control_mode", value="internal_pid" if self.use_internal_pid else "external_rpm"),
        ]

        array = DiagnosticArray()
        array.header.stamp = stamp
        array.status = [status]
        return array


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PyBulletSwarmSimNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
