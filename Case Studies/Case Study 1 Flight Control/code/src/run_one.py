from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml

from .env_factory import make_env
from .disturbances import DisturbanceModel
from .trajectories import p_ref, formation_offsets
from .metrics import (
    connectivity_rate,
    formation_error_relative,
    adjacency_matrix,
    throughput_ratio,
    avg_shortest_path,
    control_overhead_ratio,
)

# Controllers
from .controllers.openloop import OpenLoopController
from .controllers.pid import PIDController
from .controllers.pid_agentic import PIDAgenticController
from .controllers.agentic_supervisor import AgenticSupervisor
from .faults import FaultInjector
from .failure_aware import (
    DiagnosisSnapshot,
    FailureAwareCommand,
    FaultConfidence,
    FaultDiagnoser,
    FailureAwareSupervisor,
)


def _load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _safe_connectivity(pos: np.ndarray, comm_range: float) -> float:
    try:
        return float(connectivity_rate(pos, comm_range=comm_range))
    except TypeError:
        return float(connectivity_rate(pos, comm_range_m=comm_range, use_3d=False))


def _sat_to_frac(x) -> float:
    if x is None:
        return float("nan")
    if isinstance(x, (float, np.floating, int, np.integer)):
        return float(np.clip(float(x), 0.0, 1.0))
    try:
        return 1.0 if bool(x) else 0.0
    except Exception:
        return float("nan")


def _build_demand(n: int, cfg: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    net_cfg = (cfg.get("network", {}) or {})
    demand = np.zeros((n, n), dtype=float)
    pairs = net_cfg.get("traffic_pairs", None)
    if pairs:
        for p in pairs:
            try:
                i, j = int(p[0]), int(p[1])
                w = float(p[2]) if len(p) > 2 else 1.0
                if 0 <= i < n and 0 <= j < n and i != j:
                    demand[i, j] += w
                    demand[j, i] += w
            except Exception:
                continue
        return demand

    # random sparse traffic by default
    num_flows = int(net_cfg.get("num_flows", max(1, n)))
    w_lo, w_hi = net_cfg.get("demand_range", [0.5, 1.5])
    for _ in range(num_flows):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        w = float(rng.uniform(float(w_lo), float(w_hi)))
        demand[i, j] += w
        demand[j, i] += w
    return demand


def _greedy_assignment(cost: np.ndarray) -> list[int]:
    """
    Greedy bipartite assignment. cost is (N,N), returns assignment list of length N.
    """
    n = cost.shape[0]
    assign = [-1] * n
    taken_t = set()
    pairs = []
    for i in range(n):
        for j in range(n):
            pairs.append((cost[i, j], i, j))
    pairs.sort(key=lambda x: x[0])
    for _, i, j in pairs:
        if assign[i] != -1 or j in taken_t:
            continue
        assign[i] = j
        taken_t.add(j)
        if len(taken_t) == n:
            break
    # fill any remaining (degenerate)
    for i in range(n):
        if assign[i] == -1:
            for j in range(n):
                if j not in taken_t:
                    assign[i] = j
                    taken_t.add(j)
                    break
    return assign


def _wind_phase_id(cfg: Dict[str, Any], t: float) -> int:
    dist = cfg.get("disturbance", {}) or {}
    wind = dist.get("wind", {}) or {}
    phases = wind.get("phases", None)
    if not phases:
        return 0
    for idx, ph in enumerate(phases):
        t0 = float(ph.get("t0_s", 0.0))
        t1 = float(ph.get("t1_s", 1e9))
        if t0 <= t < t1:
            return idx
    return len(phases) - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--controller", type=str, required=True, choices=["openloop", "pid", "agentic", "failure_aware"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="outputs/csv")
    parser.add_argument("--fault-output-dir", type=str, default="outputs/faults")
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    cfg.setdefault("sim", {})
    cfg["sim"]["seed"] = int(args.seed)

    handles = make_env(cfg)
    env = handles.env
    dt_sim = float(handles.dt_sim)
    dt_ctrl = float(handles.dt_ctrl)
    cfg["sim"]["ctrl_hz"] = int(round(1.0 / dt_ctrl))

    sim_cfg = cfg.get("sim", {}) or {}
    n = int(sim_cfg.get("num_drones", 1))
    duration = float(sim_cfg["duration_s"])
    steps = int(round(duration / dt_sim))

    offs = formation_offsets(cfg, n)
    dist = DisturbanceModel(cfg, seed=int(args.seed))
    rng = np.random.default_rng(int(args.seed) + 1729)
    # FaultInjector currently uses NumPy's global RNG for injected sensor
    # noise; seed it so PID and failure-aware runs see matched corruptions.
    np.random.seed(int(args.seed) + 31415)

    drone_model = env.DRONE_MODEL

    openloop = OpenLoopController(cfg, drone_model)
    # Each UAV needs its own PID memory. Sharing one PID instance across the
    # swarm leaks derivative/integral state from one vehicle into the next.
    pid_bank = [PIDController(cfg, drone_model) for _ in range(n)]
    agentic = PIDAgenticController(cfg, drone_model) if args.controller == "agentic" else None
    fa_diagnoser = FaultDiagnoser(cfg) if args.controller == "failure_aware" else None
    fa_supervisor = FailureAwareSupervisor(cfg) if args.controller == "failure_aware" else None

    obs, _ = env.reset(seed=int(args.seed))
    if hasattr(openloop, "reset"):
        openloop.reset()
    for pid in pid_bank:
        if hasattr(pid, "reset"):
            pid.reset()
    if agentic and hasattr(agentic, "reset"):
        agentic.reset()

    action = np.zeros((n, 4), dtype=float)
    ctrl_decim = max(1, int(round(dt_ctrl / dt_sim)))

    rows = []
    fault_rows = []
    comm_range = float(sim_cfg.get("comm_range_m", 10.0))

    agentic_cfg = (cfg.get("controllers", {}) or {}).get("agentic", {}) or {}
    lookahead_s = float(agentic_cfg.get("lookahead_s", 0.5))
    authority_conn_gate = float(agentic_cfg.get("authority_connectivity_gate", 0.6))
    authority_conn_scale = float(agentic_cfg.get("authority_connectivity_scale", 0.6))
    authority_untrusted_scale = float(agentic_cfg.get("authority_untrusted_scale", 0.2))

    rng = np.random.default_rng(int(args.seed))
    demand = _build_demand(n, cfg, rng)

    task_cfg = (cfg.get("tasks", {}) or {})
    reassign_margin_m = float(task_cfg.get("reassign_margin_m", 0.5))
    assign_prev = list(range(n))  # mapping drone -> task index
    metrics_cfg = (cfg.get("metrics", {}) or {})
    task_completion_err_thresh_m = float(metrics_cfg.get("task_completion_err_thresh_m", 2.0))
    utility_lambda_form = float(metrics_cfg.get("utility_lambda_form", 1.0))
    utility_bonus_conn = float(metrics_cfg.get("utility_bonus_conn", 5.0))
    utility_penalty_failed = float(metrics_cfg.get("utility_penalty_failed", 5.0))

    # Agentic supervisor (slow, selective, priority modes)
    supervisor = AgenticSupervisor(cfg) if args.controller == "agentic" else None
    ref_shift = np.zeros(3, dtype=float)
    formation_scale = 1.0
    smooth_alpha = 1.0
    int_hold = False
    supervisor_active = 0.0
    supervisor_mode = 0.0
    diagnosis_start_s = float((cfg.get("diagnosis", {}) or {}).get("diagnosis_start_s", 10.0))
    last_sat_mean = 0.0
    fault = FaultInjector(cfg.get("faults", {}))
    prev_true_vel = np.stack([np.array(o, dtype=float)[10:13] for o in obs])
    prev_ref_vel = np.zeros(3, dtype=float)
    filtered_obs = [np.array(o, dtype=float).copy() for o in obs]
    fa_diag_fault = "nominal"
    fa_sensor_conf = 0.0
    fa_wind_conf = 0.0
    fa_comm_conf = 0.0
    fa_sensor_residual = 0.0
    fa_wind_residual = 0.0
    fa_comm_quality = 1.0
    fa_cfg = (cfg.get("failure_aware", {}) or {})
    sensor_predictive_repair = bool(fa_cfg.get("sensor_predictive_repair", False))
    sensor_neighbor_repair = bool(fa_cfg.get("sensor_neighbor_repair", False))
    sensor_repair_alpha = float(fa_cfg.get("sensor_repair_measurement_alpha", 0.03))
    sensor_repair_vel_alpha = float(fa_cfg.get("sensor_repair_velocity_alpha", 0.20))
    sensor_hard_reject = bool(fa_cfg.get("sensor_hard_reject_on_residual", False))
    sensor_alpha_beta_repair = bool(fa_cfg.get("sensor_alpha_beta_repair", False))
    sensor_ab_alpha = float(fa_cfg.get("sensor_ab_alpha", 0.12))
    sensor_ab_beta = float(fa_cfg.get("sensor_ab_beta", 0.02))
    sensor_ab_residual_limit_m = float(fa_cfg.get("sensor_ab_residual_limit_m", 0.12))
    sensor_repair_threshold_m = float(
        fa_cfg.get(
            "sensor_repair_threshold_m",
            (cfg.get("diagnosis", {}) or {}).get("sensor_residual_threshold_m", 0.35),
        )
    )
    wind_accel_ff_gain_s = float(fa_cfg.get("wind_accel_feedforward_gain_s", 0.0))
    wind_accel_ff_limit_mps = float(fa_cfg.get("wind_accel_feedforward_limit_mps", 0.0))
    wind_accel_ref_gain_s2 = float(fa_cfg.get("wind_accel_ref_shift_gain_s2", 0.0))
    wind_accel_ref_limit_m = float(fa_cfg.get("wind_accel_ref_shift_limit_m", 0.0))
    wind_dob_enabled = bool(fa_cfg.get("wind_dob_enabled", False))
    wind_dob_alpha = float(fa_cfg.get("wind_dob_alpha", fa_cfg.get("wind_observer_alpha", 0.15)))
    wind_dob_leak = float(fa_cfg.get("wind_dob_leak", fa_cfg.get("wind_observer_leak", 0.98)))
    wind_dob_deadband_mps2 = float(fa_cfg.get("wind_dob_deadband_mps2", 0.0))
    wind_dob_limit_mps2 = float(fa_cfg.get("wind_dob_limit_mps2", 0.0))
    wind_formation_restore_gain = float(fa_cfg.get("wind_formation_restore_gain", 0.0))
    wind_formation_restore_limit_m = float(fa_cfg.get("wind_formation_restore_limit_m", 0.0))
    wind_observer_alpha = float(fa_cfg.get("wind_observer_alpha", 1.0))
    wind_observer_leak = float(fa_cfg.get("wind_observer_leak", 1.0))
    wind_kp_scale = float(fa_cfg.get("wind_kp_scale", 1.0))
    wind_kd_scale = float(fa_cfg.get("wind_kd_scale", 1.0))
    wind_ki_scale = float(fa_cfg.get("wind_ki_scale", 1.0))
    wind_vmax_scale = float(fa_cfg.get("wind_vmax_scale", 1.0))
    wind_dist_est_xy = np.zeros(2, dtype=float)
    wind_formation_corr_xy = np.zeros((n, 2), dtype=float)
    wind_formation_corr_norm = 0.0
    comm_cfg = (cfg.get("communication_model", {}) or {})
    comm_consensus_enabled = bool(comm_cfg.get("enabled", True))
    comm_consensus_fault_only = bool(comm_cfg.get("consensus_fault_only", False))
    comm_consensus_gain = float(comm_cfg.get("consensus_gain", 0.18))
    comm_correction_limit_m = float(comm_cfg.get("correction_limit_m", 0.25))
    comm_velocity_gain = float(comm_cfg.get("velocity_gain", 0.0))
    comm_velocity_limit_mps = float(comm_cfg.get("velocity_limit_mps", 0.5))
    comm_stale_time_s = float(comm_cfg.get("stale_time_s", 0.75))
    comm_packet_success_scale = float(comm_cfg.get("packet_success_scale", 1.0))
    comm_reference_delay_s = float(comm_cfg.get("reference_delay_s", 0.0))
    comm_fa_delay_compensation = float(comm_cfg.get("failure_aware_delay_compensation", 0.0))
    comm_fa_reference_prediction_gain = float(comm_cfg.get("failure_aware_reference_prediction_gain", 0.0))
    comm_command_hold_enabled = bool(comm_cfg.get("command_hold_enabled", False))
    comm_command_drop_prob_max = float(comm_cfg.get("command_drop_prob_max", 0.0))
    comm_fa_command_drop_compensation = float(comm_cfg.get("failure_aware_command_drop_compensation", 0.0))
    comm_control_hold_enabled = bool(comm_cfg.get("control_hold_enabled", False))
    comm_control_drop_prob_max = float(comm_cfg.get("control_drop_prob_max", 0.0))
    comm_fa_control_drop_compensation = float(comm_cfg.get("failure_aware_control_drop_compensation", 0.0))
    comm_control_drop_mode = str(comm_cfg.get("control_drop_mode", "hold")).lower()
    comm_relative_reference_enabled = bool(comm_cfg.get("relative_reference_enabled", False))
    comm_relative_reference_fault_only = bool(comm_cfg.get("relative_reference_fault_only", True))
    comm_relative_leader_id = int(comm_cfg.get("relative_leader_id", 0))
    comm_fa_relative_fallback = float(comm_cfg.get("failure_aware_relative_fallback", 1.0))
    comm_age_weighted_consensus = bool(comm_cfg.get("age_weighted_consensus", False))
    comm_consensus_age_tau_s = float(comm_cfg.get("consensus_age_tau_s", 0.75))
    comm_fa_consensus_age_tau_s = float(comm_cfg.get("failure_aware_consensus_age_tau_s", comm_consensus_age_tau_s))
    comm_consensus_min_weight = float(comm_cfg.get("consensus_min_weight", 0.05))
    comm_predictive_consensus = bool(comm_cfg.get("predictive_consensus", False))
    comm_prediction_horizon_limit_s = float(comm_cfg.get("prediction_horizon_limit_s", 1.5))
    comm_lawn_link_preserving = bool(comm_cfg.get("lawn_link_preserving", False))
    comm_lawn_target_margin = float(comm_cfg.get("lawn_target_range_margin", 0.85))
    comm_lawn_link_gain = float(comm_cfg.get("lawn_link_gain", 0.8))
    comm_lawn_link_limit_m = float(comm_cfg.get("lawn_link_correction_limit_m", 1.0))
    consensus_scale = 1.0
    comm_last_pos = np.stack([np.array(o, dtype=float)[0:3] for o in obs])
    comm_last_pos = np.repeat(comm_last_pos[None, :, :], n, axis=0)
    comm_last_vel = np.stack([np.array(o, dtype=float)[10:13] for o in obs])
    comm_last_vel = np.repeat(comm_last_vel[None, :, :], n, axis=0)
    comm_last_age = np.zeros((n, n), dtype=float)
    comm_observed_quality = 1.0
    consensus_corr_norm = 0.0
    command_update_quality = 1.0
    control_update_quality = 1.0
    held_p_des_now: np.ndarray | None = None
    held_p_des_ahead: np.ndarray | None = None
    held_v_des_now: np.ndarray | None = None
    held_v_des_ahead: np.ndarray | None = None
    held_action = action.copy()
    base_pid_params = []
    for pid_i in pid_bank:
        pcfg = pid_i.pid.cfg
        base_pid_params.append((pcfg.kp, pcfg.ki, pcfg.kd, pcfg.v_max))

    for k in tqdm(range(steps)):
        t = k * dt_sim
        dist.apply_wind(env, t)
        failed_dist = dist.failed_drones(t, n)
        offline_mask = fault.offline_mask(n, t)
        sensor_corrupt_mask = fault.sensor_corrupt_mask(n, t)
        failed = {i: bool(failed_dist.get(i, False) or offline_mask[i]) for i in range(n)}
        active_mask = np.array([not failed.get(i, False) for i in range(n)], dtype=bool)
        trusted_mask = active_mask & (~sensor_corrupt_mask)
        comm_scale = fault.comm_range_scale(t)
        comm_range_eff = float(comm_range * comm_scale)

        if (k % ctrl_decim) != 0:
            obs, *_ = env.step(action)
            continue

        # Sensing (truth vs GPS)
        pos_true_now = np.stack([np.array(o, dtype=float)[0:3] for o in obs])
        vel_true_now = np.stack([np.array(o, dtype=float)[10:13] for o in obs])
        obs_meas = [np.array(o, dtype=float).copy() for o in obs]
        for i in range(n):
            true_pos = obs[i][0:3]
            obs_meas[i][0:3] = dist.gps_measurement(true_pos=true_pos, t=t, dt=dt_sim)
            pos_used, vel_used = fault.apply_sensing(i, obs_meas[i][0:3], obs_meas[i][10:13], t)
            obs_meas[i][0:3] = pos_used
            obs_meas[i][10:13] = vel_used

        sense_cfg = cfg.get("controllers", {}).get("sensing", {}) or {}
        mode = sense_cfg.get(args.controller, "gps").lower()
        obs_ctrl = obs_meas if mode == "gps" else obs

        # Communication model: each UAV receives neighbor state messages used by
        # a lightweight formation-consensus correction. Under comm degradation,
        # messages can be dropped/delayed, so stale neighbor information can
        # harm the correction unless the supervisor reduces consensus authority.
        comm_success = np.zeros((n, n), dtype=bool)
        comm_attempts = 0
        comm_received = 0
        comm_last_age += dt_ctrl
        pos_for_comm = np.stack([obs_meas[i][0:3] for i in range(n)])
        vel_for_comm = np.stack([obs_meas[i][10:13] for i in range(n)])
        packet_prob = float(np.clip(comm_scale * comm_packet_success_scale, 0.0, 1.0))
        for i in range(n):
            for j in range(n):
                if i == j or failed.get(i, False) or failed.get(j, False):
                    continue
                comm_attempts += 1
                dist_ij = float(np.linalg.norm((pos_true_now[j] - pos_true_now[i])[:2]))
                ok = dist_ij <= comm_range_eff and rng.random() <= packet_prob
                if ok:
                    comm_success[i, j] = True
                    comm_received += 1
                    comm_last_pos[i, j] = pos_for_comm[j]
                    comm_last_vel[i, j] = vel_for_comm[j]
                    comm_last_age[i, j] = 0.0
        comm_observed_quality = float(comm_received / max(1, comm_attempts))

        # If supervisor requests integrator hold, apply to agentic PID only
        if args.controller == "agentic" and agentic is not None:
            leak_override = supervisor.integrator_leak_override() if supervisor is not None else None
            agentic.set_integrator_hold(bool(int_hold), leak_override=leak_override)
            trusted_frac = float(np.sum(trusted_mask)) / float(max(1, np.sum(active_mask)))
            authority_scale = 1.0
            if trusted_frac < 1.0:
                authority_scale *= authority_untrusted_scale
            if np.any(active_mask):
                pos_active = np.stack([obs_ctrl[j][0:3] for j in range(n) if active_mask[j]], axis=0)
                conn_active = _safe_connectivity(pos_active, comm_range_eff) if pos_active.shape[0] > 0 else 0.0
                if conn_active < authority_conn_gate:
                    authority_scale *= authority_conn_scale
            agentic.set_authority_scale(authority_scale)

        # Nominal trajectory (now + lookahead). Communication degradation can
        # make the formation reference stale; the failure-aware path can
        # compensate by predicting back toward the current reference.
        raw_ref_delay = comm_reference_delay_s * max(0.0, 1.0 - comm_scale)
        ref_delay = raw_ref_delay
        ref_prediction = 0.0
        if args.controller == "failure_aware":
            ref_delay *= max(0.0, 1.0 - comm_fa_delay_compensation)
            ref_prediction = raw_ref_delay * fa_comm_conf * comm_fa_reference_prediction_gain
        ref_t = max(0.0, t - ref_delay + ref_prediction)
        p_now, v_now = p_ref(cfg, ref_t)
        p_ahead, v_ahead = p_ref(cfg, ref_t + lookahead_s)
        p_nominal_now, _ = p_ref(cfg, t)

        p_des_now = np.zeros((n, 3), dtype=float)
        v_des_now = np.zeros((n, 3), dtype=float)
        p_des_ahead = np.zeros((n, 3), dtype=float)
        v_des_ahead = np.zeros((n, 3), dtype=float)

        for i in range(n):
            p_des_now[i] = p_now + offs[i]
            v_des_now[i] = v_now
            p_des_ahead[i] = p_ahead + offs[i]
            v_des_ahead[i] = v_ahead

        p_des_nominal_for_metrics = np.zeros_like(p_des_now)
        for i in range(n):
            p_des_nominal_for_metrics[i] = p_nominal_now + offs[i]

        wind_accel_mismatch_xy = np.zeros(2, dtype=float)
        wind_velocity_bias_xy = np.zeros(2, dtype=float)
        wind_accel_ref_bias_xy = np.zeros(2, dtype=float)
        wind_formation_corr_xy = np.zeros((n, 2), dtype=float)
        wind_formation_corr_norm = 0.0

        if args.controller == "failure_aware" and fa_diagnoser is not None and fa_supervisor is not None:
            sensor_residuals = [
                float(np.linalg.norm((obs_meas[i][0:3] - pos_true_now[i])[:2]))
                for i in range(n)
            ]
            group_center_xy = np.mean(pos_true_now[:, :2], axis=0)
            group_error_xy = group_center_xy - p_now[:2]
            group_drift_m = float(np.linalg.norm(group_error_xy))

            observed_accel = (vel_true_now - prev_true_vel) / max(dt_ctrl, 1e-9)
            ref_accel = (v_now - prev_ref_vel) / max(dt_ctrl, 1e-9)
            wind_accel_mismatch_xy = np.mean((observed_accel - ref_accel[None, :])[:, :2], axis=0)
            if wind_dob_enabled:
                mismatch_norm = float(np.linalg.norm(wind_accel_mismatch_xy))
                if wind_dob_deadband_mps2 > 0.0 and mismatch_norm < wind_dob_deadband_mps2:
                    dob_measurement_xy = np.zeros(2, dtype=float)
                else:
                    dob_measurement_xy = wind_accel_mismatch_xy
                wind_dist_est_xy = (
                    wind_dob_leak * wind_dist_est_xy
                    + wind_dob_alpha * (dob_measurement_xy - wind_dist_est_xy)
                )
                est_norm = float(np.linalg.norm(wind_dist_est_xy))
                if wind_dob_limit_mps2 > 0.0 and est_norm > wind_dob_limit_mps2:
                    wind_dist_est_xy *= wind_dob_limit_mps2 / (est_norm + 1e-9)
            else:
                wind_dist_est_xy = (
                    wind_observer_leak * (1.0 - wind_observer_alpha) * wind_dist_est_xy
                    + wind_observer_alpha * wind_accel_mismatch_xy
                )
            accel_mismatch = float(np.mean(np.linalg.norm((observed_accel - ref_accel[None, :])[:, :2], axis=1)))
            fa_wind_residual = max(group_drift_m, accel_mismatch)
            fa_sensor_residual = float(np.max(sensor_residuals))
            fa_comm_quality = float(comm_observed_quality)

            if t >= diagnosis_start_s:
                diagnosis = fa_diagnoser.step(
                    sensor_residual_m=fa_sensor_residual,
                    wind_residual_m=fa_wind_residual,
                    comm_quality=fa_comm_quality,
                )
                fa_cmd = fa_supervisor.step(diagnosis, group_error_xy)
            else:
                diagnosis = DiagnosisSnapshot(
                    confidences=FaultConfidence(),
                    active_fault="nominal",
                    sensor_counter=0,
                    wind_counter=0,
                    comm_counter=0,
                )
                fa_cmd = FailureAwareCommand()
            fa_diag_fault = diagnosis.active_fault
            fa_sensor_conf = diagnosis.confidences.sensor
            fa_wind_conf = diagnosis.confidences.wind
            fa_comm_conf = diagnosis.confidences.comm

            if diagnosis.active_fault == "wind" and fa_wind_conf > 0.0:
                raw_v_bias = -wind_dist_est_xy * wind_accel_ff_gain_s * fa_wind_conf
                norm_v = float(np.linalg.norm(raw_v_bias))
                if wind_accel_ff_limit_mps > 0.0 and norm_v > wind_accel_ff_limit_mps:
                    raw_v_bias *= wind_accel_ff_limit_mps / (norm_v + 1e-9)
                wind_velocity_bias_xy = raw_v_bias

                raw_ref_bias = -wind_dist_est_xy * wind_accel_ref_gain_s2 * fa_wind_conf
                norm_ref = float(np.linalg.norm(raw_ref_bias))
                if wind_accel_ref_limit_m > 0.0 and norm_ref > wind_accel_ref_limit_m:
                    raw_ref_bias *= wind_accel_ref_limit_m / (norm_ref + 1e-9)
                wind_accel_ref_bias_xy = raw_ref_bias

            if mode == "gps":
                for i in range(n):
                    prev_filtered = np.asarray(filtered_obs[i], dtype=float).copy()
                    filtered_obs[i] = np.asarray(obs_meas[i], dtype=float).copy()
                    pred_pos = prev_filtered[0:3] + prev_filtered[10:13] * dt_ctrl
                    pred_vel = prev_filtered[10:13]
                    if sensor_predictive_repair:
                        agent_is_sensor_outlier = (
                            i < len(sensor_residuals)
                            and float(sensor_residuals[i]) > sensor_repair_threshold_m
                        )
                        reject = float(np.clip(fa_cmd.sensor_reject_conf, 0.0, 1.0)) if agent_is_sensor_outlier else 0.0
                        if sensor_hard_reject and agent_is_sensor_outlier:
                            reject = 1.0
                        if sensor_neighbor_repair and agent_is_sensor_outlier:
                            neighbor_pos_est = []
                            neighbor_vel_est = []
                            for j in range(n):
                                if i == j:
                                    continue
                                neighbor_ok = (
                                    j >= len(sensor_residuals)
                                    or float(sensor_residuals[j]) <= sensor_repair_threshold_m
                                )
                                if not neighbor_ok:
                                    continue
                                neighbor_pos_est.append(
                                    np.asarray(obs_meas[j][0:3], dtype=float) - (offs[j] - offs[i])
                                )
                                neighbor_vel_est.append(np.asarray(obs_meas[j][10:13], dtype=float))
                            if neighbor_pos_est:
                                pred_pos = np.mean(np.asarray(neighbor_pos_est), axis=0)
                            if neighbor_vel_est:
                                pred_vel = np.mean(np.asarray(neighbor_vel_est), axis=0)
                        if sensor_alpha_beta_repair and agent_is_sensor_outlier:
                            innovation = np.asarray(obs_meas[i][0:3], dtype=float) - pred_pos
                            innovation[2] = 0.0
                            innovation_norm = float(np.linalg.norm(innovation[:2]))
                            if sensor_ab_residual_limit_m > 0.0 and innovation_norm > sensor_ab_residual_limit_m:
                                innovation *= sensor_ab_residual_limit_m / (innovation_norm + 1e-9)
                            # Gated alpha-beta update: use a small bounded
                            # innovation instead of trusting the corrupted
                            # measurement directly.
                            filtered_obs[i][0:3] = pred_pos + sensor_ab_alpha * innovation
                            filtered_obs[i][10:13] = pred_vel + (sensor_ab_beta / max(dt_ctrl, 1e-9)) * innovation
                            continue
                        pos_alpha = (1.0 - reject) * fa_cmd.smoothing_alpha + reject * sensor_repair_alpha
                        vel_alpha = (1.0 - reject) + reject * sensor_repair_vel_alpha
                    else:
                        pos_alpha = fa_cmd.smoothing_alpha
                        vel_alpha = 1.0
                    filtered_obs[i][0:3] = (
                        pos_alpha * obs_meas[i][0:3]
                        + (1.0 - pos_alpha) * pred_pos
                    )
                    filtered_obs[i][10:13] = (
                        vel_alpha * obs_meas[i][10:13]
                        + (1.0 - vel_alpha) * pred_vel
                    )
                obs_ctrl = filtered_obs

            offs_fa = offs * fa_cmd.formation_scale
            if (
                diagnosis.active_fault == "wind"
                and fa_wind_conf > 0.0
                and wind_formation_restore_gain > 0.0
            ):
                observed_shape_pos = np.stack(
                    [np.asarray(obs_ctrl[i], dtype=float)[0:3] for i in range(n)]
                )
                observed_center_xy = np.mean(observed_shape_pos[:, :2], axis=0)
                for i in range(n):
                    observed_offset_xy = observed_shape_pos[i, :2] - observed_center_xy
                    desired_offset_xy = offs_fa[i, :2]
                    shape_error_xy = observed_offset_xy - desired_offset_xy
                    raw_shape_corr_xy = -shape_error_xy * wind_formation_restore_gain * fa_wind_conf
                    shape_corr_norm = float(np.linalg.norm(raw_shape_corr_xy))
                    if (
                        wind_formation_restore_limit_m > 0.0
                        and shape_corr_norm > wind_formation_restore_limit_m
                    ):
                        raw_shape_corr_xy *= wind_formation_restore_limit_m / (shape_corr_norm + 1e-9)
                    wind_formation_corr_xy[i] = raw_shape_corr_xy
                wind_formation_corr_norm = float(
                    np.mean(np.linalg.norm(wind_formation_corr_xy, axis=1))
                )
            for i in range(n):
                bias = np.zeros(3, dtype=float)
                bias[:2] = fa_cmd.connectivity_bias_xy
                bias[:2] += wind_accel_ref_bias_xy
                bias[:2] += wind_formation_corr_xy[i]
                p_des_now[i] = p_now + bias + offs_fa[i]
                p_des_ahead[i] = p_ahead + bias + offs_fa[i]
                v_des_now[i] = v_now * fa_cmd.speed_scale
                v_des_ahead[i] = v_ahead * fa_cmd.speed_scale
                v_des_now[i][:2] += wind_velocity_bias_xy
                v_des_ahead[i][:2] += wind_velocity_bias_xy

            supervisor_active = 0.0 if fa_diag_fault == "nominal" else 1.0
            supervisor_mode = {"nominal": 0.0, "wind": 1.0, "sensor": 2.0, "comm": 3.0}.get(fa_diag_fault, 0.0)
            ref_shift = np.zeros(3, dtype=float)
            ref_shift[:2] = fa_cmd.connectivity_bias_xy
            formation_scale = fa_cmd.formation_scale
            consensus_scale = fa_cmd.consensus_scale
            smooth_alpha = fa_cmd.smoothing_alpha

        if args.controller != "failure_aware":
            consensus_scale = 1.0

        if comm_relative_reference_enabled and args.controller in {"pid", "failure_aware"}:
            use_relative = (not comm_relative_reference_fault_only) or comm_scale < 0.999
            leader_id = int(np.clip(comm_relative_leader_id, 0, n - 1))
            if use_relative and not failed.get(leader_id, False):
                nominal_p_des_now = p_des_now.copy()
                nominal_p_des_ahead = p_des_ahead.copy()
                nominal_v_des_now = v_des_now.copy()
                nominal_v_des_ahead = v_des_ahead.copy()

                relative_p_des_now = p_des_now.copy()
                relative_p_des_ahead = p_des_ahead.copy()
                relative_v_des_now = v_des_now.copy()
                relative_v_des_ahead = v_des_ahead.copy()

                leader_nom_now = p_now + offs[leader_id] * formation_scale + ref_shift
                leader_nom_ahead = p_ahead + offs[leader_id] * formation_scale + ref_shift
                for i in range(n):
                    if i == leader_id or failed.get(i, False):
                        continue
                    leader_age = float(comm_last_age[i, leader_id])
                    leader_report = np.asarray(comm_last_pos[i, leader_id], dtype=float)
                    if args.controller == "failure_aware" and comm_predictive_consensus and fa_comm_conf > 0.0:
                        pred_dt = min(leader_age, comm_prediction_horizon_limit_s) * fa_comm_conf
                        leader_report = leader_report + np.asarray(comm_last_vel[i, leader_id], dtype=float) * pred_dt
                    rel_offset = (offs[i] - offs[leader_id]) * formation_scale
                    relative_p_des_now[i] = leader_report + rel_offset
                    # With stale communication, lookahead is only a local
                    # extrapolation from the last received leader state.
                    relative_p_des_ahead[i] = leader_report + rel_offset + v_now * lookahead_s
                    relative_v_des_now[i] = v_now * max(0.0, 1.0 - min(1.0, leader_age / max(comm_stale_time_s, dt_ctrl)))
                    relative_v_des_ahead[i] = relative_v_des_now[i]

                if args.controller == "failure_aware":
                    # Once communication confidence is high, the supervisor
                    # shifts away from stale relative messages and falls back
                    # toward the predicted/global reference stream.
                    fallback = float(np.clip(fa_comm_conf * comm_fa_relative_fallback, 0.0, 1.0))
                    p_des_now = (1.0 - fallback) * relative_p_des_now + fallback * nominal_p_des_now
                    p_des_ahead = (1.0 - fallback) * relative_p_des_ahead + fallback * nominal_p_des_ahead
                    v_des_now = (1.0 - fallback) * relative_v_des_now + fallback * nominal_v_des_now
                    v_des_ahead = (1.0 - fallback) * relative_v_des_ahead + fallback * nominal_v_des_ahead
                else:
                    p_des_now = relative_p_des_now
                    p_des_ahead = relative_p_des_ahead
                    v_des_now = relative_v_des_now
                    v_des_ahead = relative_v_des_ahead

        consensus_allowed = comm_consensus_enabled and (
            (not comm_consensus_fault_only) or comm_scale < 0.999
        )
        if consensus_allowed and args.controller in {"pid", "failure_aware"}:
            corr = np.zeros((n, 3), dtype=float)
            vel_corr = np.zeros((n, 3), dtype=float)
            for i in range(n):
                if failed.get(i, False):
                    continue
                samples = []
                weights = []
                own_pos = obs_ctrl[i][0:3]
                for j in range(n):
                    if i == j or failed.get(j, False) or comm_last_age[i, j] > comm_stale_time_s:
                        continue
                    age = float(comm_last_age[i, j])
                    if comm_age_weighted_consensus:
                        tau = comm_consensus_age_tau_s
                        if args.controller == "failure_aware" and fa_comm_conf > 0.0:
                            tau = comm_fa_consensus_age_tau_s
                        weight = float(np.exp(-age / max(tau, 1e-9)))
                        if weight < comm_consensus_min_weight:
                            continue
                    else:
                        weight = 1.0
                    neighbor_pos = np.asarray(comm_last_pos[i, j], dtype=float)
                    if args.controller == "failure_aware" and comm_predictive_consensus and fa_comm_conf > 0.0:
                        pred_dt = min(age, comm_prediction_horizon_limit_s) * fa_comm_conf
                        neighbor_pos = neighbor_pos + np.asarray(comm_last_vel[i, j], dtype=float) * pred_dt
                    estimated_rel = neighbor_pos - own_pos
                    desired_rel = offs[j] - offs[i]
                    samples.append((estimated_rel - desired_rel) * weight)
                    weights.append(weight)
                if samples:
                    if comm_age_weighted_consensus:
                        raw = comm_consensus_gain * np.sum(np.asarray(samples), axis=0) / max(float(np.sum(weights)), 1e-9)
                    else:
                        raw = comm_consensus_gain * np.mean(np.asarray(samples), axis=0)
                    raw[2] = 0.0
                    raw_norm = float(np.linalg.norm(raw[:2]))
                    if raw_norm > comm_correction_limit_m:
                        raw[:2] *= comm_correction_limit_m / (raw_norm + 1e-9)
                    corr[i] = raw * consensus_scale
                    p_des_now[i] += corr[i]
                    p_des_ahead[i] += corr[i]
                    v_raw = comm_velocity_gain * raw
                    v_norm = float(np.linalg.norm(v_raw[:2]))
                    if v_norm > comm_velocity_limit_mps:
                        v_raw[:2] *= comm_velocity_limit_mps / (v_norm + 1e-9)
                    vel_corr[i] = v_raw * consensus_scale
                    v_des_now[i] += vel_corr[i]
                    v_des_ahead[i] += vel_corr[i]
            consensus_corr_norm = float(np.mean(np.linalg.norm(corr[:, :2], axis=1)))
        else:
            consensus_corr_norm = 0.0

        # LAWN-style link-preserving control: when communication confidence is
        # high, use the network traffic graph as a control objective. Required
        # D2D links are kept inside a target range by adding a bounded midpoint
        # correction to the affected UAV references.
        if (
            args.controller == "failure_aware"
            and comm_lawn_link_preserving
            and fa_comm_conf > 0.0
            and comm_range_eff > 1e-9
        ):
            link_corr = np.zeros((n, 3), dtype=float)
            link_counts = np.zeros(n, dtype=float)
            target_range = max(0.1, comm_range_eff * comm_lawn_target_margin)
            for i in range(n):
                if failed.get(i, False):
                    continue
                for j in range(i + 1, n):
                    if failed.get(j, False) or demand[i, j] <= 0.0:
                        continue
                    delta = pos_true_now[j] - pos_true_now[i]
                    delta[2] = 0.0
                    dist_ij = float(np.linalg.norm(delta[:2]))
                    if dist_ij <= target_range or dist_ij <= 1e-9:
                        continue
                    excess = dist_ij - target_range
                    direction = delta / (dist_ij + 1e-9)
                    step = 0.5 * excess * comm_lawn_link_gain * fa_comm_conf
                    step = min(step, comm_lawn_link_limit_m)
                    link_corr[i] += direction * step
                    link_corr[j] -= direction * step
                    link_counts[i] += 1.0
                    link_counts[j] += 1.0
            active_link = link_counts > 0.0
            if np.any(active_link):
                link_corr[active_link] /= link_counts[active_link, None]
                p_des_now += link_corr
                p_des_ahead += link_corr
                consensus_corr_norm = max(
                    consensus_corr_norm,
                    float(np.mean(np.linalg.norm(link_corr[:, :2], axis=1))),
                )

        # Communication faults can also make command/reference updates stale.
        # PID consumes the stale command stream directly. Once the
        # failure-aware supervisor is confident the fault is communication-side,
        # it suppresses the stale-command effect by relying on local prediction.
        if comm_command_hold_enabled and args.controller in {"pid", "failure_aware"}:
            if held_p_des_now is None:
                held_p_des_now = p_des_now.copy()
                held_p_des_ahead = p_des_ahead.copy()
                held_v_des_now = v_des_now.copy()
                held_v_des_ahead = v_des_ahead.copy()

            base_drop_prob = comm_command_drop_prob_max * max(0.0, 1.0 - comm_scale)
            if args.controller == "failure_aware":
                base_drop_prob *= max(0.0, 1.0 - fa_comm_conf * comm_fa_command_drop_compensation)
            base_drop_prob = float(np.clip(base_drop_prob, 0.0, 1.0))

            updates = 0
            for i in range(n):
                if rng.random() < base_drop_prob:
                    p_des_now[i] = held_p_des_now[i]
                    p_des_ahead[i] = held_p_des_ahead[i]
                    v_des_now[i] = held_v_des_now[i]
                    v_des_ahead[i] = held_v_des_ahead[i]
                else:
                    held_p_des_now[i] = p_des_now[i]
                    held_p_des_ahead[i] = p_des_ahead[i]
                    held_v_des_now[i] = v_des_now[i]
                    held_v_des_ahead[i] = v_des_ahead[i]
                    updates += 1
            command_update_quality = float(updates / max(1, n))
        else:
            command_update_quality = 1.0

        # Apply agentic supervisor adjustments (slow, bounded)
        if args.controller == "agentic":
            v_now_eff = smooth_alpha * v_now
            v_ahead_eff = smooth_alpha * v_ahead
            offs_scaled = offs * formation_scale
            for i in range(n):
                shift_i = ref_shift if trusted_mask[i] else np.zeros(3, dtype=float)
                p_now_eff_i = p_now + shift_i
                p_ahead_eff_i = p_now_eff_i + smooth_alpha * (p_ahead - p_now)
                p_des_now[i] = p_now_eff_i + offs_scaled[i]
                v_des_now[i] = v_now_eff
                p_des_ahead[i] = p_ahead_eff_i + offs_scaled[i]
                v_des_ahead[i] = v_ahead_eff

        # -------------------------------
        # Task allocation (agentic only)
        # -------------------------------
        assign_map = list(range(n))
        task_reassign = 0.0
        if args.controller == "agentic":
            alive = [i for i in range(n) if not failed.get(i, False)]
            if alive:
                pos_meas = np.array([obs_ctrl[i][0:3] for i in alive], dtype=float)
                # cost between alive drones and tasks (all n tasks)
                cost = np.zeros((len(alive), n), dtype=float)
                for ii, i in enumerate(alive):
                    for j in range(n):
                        cost[ii, j] = float(np.linalg.norm((pos_meas[ii] - p_des_now[j])[:2]))

                # greedy assignment to tasks (allow unused tasks)
                pairs = []
                for ii in range(cost.shape[0]):
                    for j in range(cost.shape[1]):
                        pairs.append((cost[ii, j], ii, j))
                pairs.sort(key=lambda x: x[0])
                new_assign_alive = [-1] * len(alive)
                used_tasks = set()
                for c, ii, j in pairs:
                    if new_assign_alive[ii] != -1 or j in used_tasks:
                        continue
                    new_assign_alive[ii] = j
                    used_tasks.add(j)
                    if len(used_tasks) == len(alive):
                        break
                for ii in range(len(alive)):
                    if new_assign_alive[ii] == -1:
                        for j in range(n):
                            if j not in used_tasks:
                                new_assign_alive[ii] = j
                                used_tasks.add(j)
                                break

                # hysteresis: keep previous assignment if improvement is small
                prev_cost = 0.0
                prev_ok = True
                used_prev = set()
                for ii, i in enumerate(alive):
                    t_prev = assign_prev[i] if i < len(assign_prev) else -1
                    if t_prev < 0 or t_prev >= n or t_prev in used_prev:
                        prev_ok = False
                        break
                    used_prev.add(t_prev)
                    prev_cost += cost[ii, t_prev]
                new_cost = sum(cost[ii, new_assign_alive[ii]] for ii in range(len(alive)))
                if prev_ok and prev_cost <= new_cost + reassign_margin_m:
                    # keep previous mapping
                    for ii, i in enumerate(alive):
                        assign_map[i] = assign_prev[i]
                else:
                    for ii, i in enumerate(alive):
                        assign_map[i] = new_assign_alive[ii]
                    task_reassign = 1.0

                assign_prev = assign_map.copy()

        p_des_used = np.zeros((n, 3), dtype=float)

        agentic_active_step = 0.0
        agentic_ref_shift_step = 0.0

        sat_fracs: list[float] = []

        # -------------------------------
        # Control
        # -------------------------------
        if args.controller == "openloop":
            for i in range(n):
                if failed.get(i, False):
                    action[i] = np.zeros(4, dtype=float)
                    continue
                t_idx = assign_map[i]
                p_des_used[i] = p_des_now[t_idx]
                action[i] = openloop.compute_rpms(obs_ctrl[i], p_des_used[i], v_des_now[t_idx], yaw_des=0.0)
            # sat_fracs stays empty -> NaN

        elif args.controller == "pid":
            for i in range(n):
                if failed.get(i, False):
                    action[i] = np.zeros(4, dtype=float)
                    continue
                t_idx = assign_map[i]
                p_des_used[i] = p_des_now[t_idx]
                pid_i = pid_bank[i]
                action[i] = pid_i.compute_rpms(
                    obs_ctrl[i],
                    target_pos=p_des_used[i],
                    target_vel=v_des_now[t_idx],
                    integrate_z=False,
                )
                # IMPORTANT: log per-drone sat_frac from PID baseline
                sat_fracs.append(_sat_to_frac(getattr(pid_i, "sat_frac", float("nan"))))

        elif args.controller == "failure_aware":
            for i in range(n):
                if failed.get(i, False):
                    action[i] = np.zeros(4, dtype=float)
                    continue
                t_idx = assign_map[i]
                p_des_used[i] = p_des_now[t_idx]
                pid_i = pid_bank[i]
                pcfg = pid_i.pid.cfg
                base_kp, base_ki, base_kd, base_vmax = base_pid_params[i]
                wind_gain = fa_wind_conf if fa_diag_fault == "wind" else 0.0
                pcfg.kp = base_kp * (1.0 + (wind_kp_scale - 1.0) * wind_gain)
                pcfg.ki = base_ki * (1.0 + (wind_ki_scale - 1.0) * wind_gain)
                pcfg.kd = base_kd * (1.0 + (wind_kd_scale - 1.0) * wind_gain)
                pcfg.v_max = base_vmax * (1.0 + (wind_vmax_scale - 1.0) * wind_gain)
                action[i] = pid_i.compute_rpms(
                    obs_ctrl[i],
                    target_pos=p_des_used[i],
                    target_vel=v_des_now[t_idx],
                    integrate_z=False,
                )
                sat_fracs.append(_sat_to_frac(getattr(pid_i, "sat_frac", float("nan"))))

        else:
            assert agentic is not None
            applied = []
            shifts = []
            if np.any(trusted_mask):
                group_pos_active = np.stack([obs_ctrl[j][0:3] for j in range(n) if trusted_mask[j]], axis=0)
            elif np.any(active_mask):
                group_pos_active = np.stack([obs_ctrl[j][0:3] for j in range(n) if active_mask[j]], axis=0)
            else:
                group_pos_active = None

            for i in range(n):
                if failed.get(i, False):
                    action[i] = np.zeros(4, dtype=float)
                    continue
                t_idx = assign_map[i]
                (
                    rpms,
                    err,
                    sat,  # graded fraction (from pid_agentic)
                    gate_ok,
                    bias_norm,
                    target_pos_adj,
                    apply_bias_float,
                ) = agentic.compute_rpms(
                    state=obs_ctrl[i],
                    p_ref_now=p_des_now[t_idx],
                    v_ref_now=v_des_now[t_idx],
                    p_ref_ahead=p_des_ahead[t_idx],
                    v_ref_ahead=v_des_ahead[t_idx],
                    yaw_des=0.0,
                    group_pos=group_pos_active,
                    comm_range_m=comm_range_eff,
                )

                action[i] = rpms
                p_des_used[i] = np.asarray(target_pos_adj, dtype=float)

                applied.append(float(apply_bias_float))
                delta_xy = (p_des_used[i] - p_des_now[i])[:2]
                shifts.append(float(np.linalg.norm(delta_xy)))

                sat_fracs.append(_sat_to_frac(sat))

            agentic_active_step = float(np.mean(applied)) if applied else 0.0
            agentic_ref_shift_step = float(np.mean(shifts)) if shifts else 0.0

        if comm_control_hold_enabled and args.controller in {"pid", "failure_aware"}:
            base_drop_prob = comm_control_drop_prob_max * max(0.0, 1.0 - comm_scale)
            if args.controller == "failure_aware":
                base_drop_prob *= max(0.0, 1.0 - fa_comm_conf * comm_fa_control_drop_compensation)
            base_drop_prob = float(np.clip(base_drop_prob, 0.0, 1.0))

            updates = 0
            for i in range(n):
                if failed.get(i, False):
                    continue
                if rng.random() < base_drop_prob:
                    if comm_control_drop_mode == "zero":
                        action[i] = np.zeros(4, dtype=float)
                    else:
                        action[i] = held_action[i]
                else:
                    held_action[i] = action[i]
                    updates += 1
            control_update_quality = float(updates / max(1, int(np.sum(active_mask))))
        else:
            held_action = action.copy()
            control_update_quality = 1.0

        # Apply dropout/no-control overrides after controller output
        dropped_agents = []
        sensor_bad_agents = []
        for i in range(n):
            action[i], meta = fault.apply_control(i, action[i], t)
            if meta.get("dropout_active", False):
                dropped_agents.append(i)
            if fault.agent_has_sensor_fault(i, t):
                sensor_bad_agents.append(i)

        # -------------------------------
        # Metrics (truth-based)
        # -------------------------------
        pos_true = np.stack([obs[i][0:3] for i in range(n)])
        alive_mask = np.array([not failed.get(i, False) for i in range(n)])
        alive_idx = np.where(alive_mask)[0]

        p_nom_assigned = np.zeros_like(p_des_now)
        for i in range(n):
            t_idx = assign_map[i]
            p_nom_assigned[i] = p_des_nominal_for_metrics[t_idx]

        err_nom_xy = np.linalg.norm((pos_true - p_nom_assigned)[:, :2], axis=1)
        err_cmd_xy = np.linalg.norm((pos_true - p_des_used)[:, :2], axis=1)

        if alive_idx.size > 0:
            mean_err_nom = float(np.mean(err_nom_xy[alive_idx]))
            max_err_nom = float(np.max(err_nom_xy[alive_idx]))
            mean_err_cmd = float(np.mean(err_cmd_xy[alive_idx]))
            max_err_cmd = float(np.max(err_cmd_xy[alive_idx]))
            task_completion_proxy = float(np.mean(err_nom_xy[alive_idx] <= task_completion_err_thresh_m))
        else:
            mean_err_nom = float("nan")
            max_err_nom = float("nan")
            mean_err_cmd = float("nan")
            max_err_cmd = float("nan")
            task_completion_proxy = float("nan")

        sat_frac_step = float(np.nanmean(sat_fracs)) if len(sat_fracs) else float("nan")
        if np.isfinite(sat_frac_step):
            last_sat_mean = sat_frac_step

        pos_alive = pos_true[alive_idx] if alive_idx.size > 0 else pos_true
        offs_assigned = np.zeros_like(offs)
        for i in range(n):
            offs_assigned[i] = offs[assign_map[i]]
        if args.controller == "agentic":
            offs_assigned = offs_assigned * formation_scale
        offs_alive = offs_assigned[alive_idx] if alive_idx.size > 0 else offs_assigned

        adj = adjacency_matrix(pos_alive, comm_range_m=comm_range_eff, use_3d=False)
        demand_alive = demand[np.ix_(alive_idx, alive_idx)] if alive_idx.size > 0 else demand
        tp_ratio = throughput_ratio(adj, demand_alive) if alive_idx.size > 1 else 0.0
        lat_proxy = avg_shortest_path(adj) if alive_idx.size > 1 else 0.0
        ctrl_over = control_overhead_ratio(adj) if alive_idx.size > 1 else 0.0
        conn_rate = _safe_connectivity(pos_alive, comm_range_eff)
        form_err_rel = float(formation_error_relative(pos_alive, offs_alive))
        alive_ratio = float(np.mean(alive_mask)) if alive_mask.size > 0 else 0.0
        system_utility = (
            -mean_err_nom
            - utility_lambda_form * form_err_rel
            + utility_bonus_conn * conn_rate
            - utility_penalty_failed * (1.0 - alive_ratio)
        )

        row = {
                "t": t,
                "wind_phase": float(_wind_phase_id(cfg, t)),

                # Backward compatible columns (NOW explicitly NOMINAL)
                "mean_err_m": mean_err_nom,
                "max_err_m": max_err_nom,

                # Explicit, paper-safe columns
                "mean_err_nominal_m": mean_err_nom,
                "max_err_nominal_m": max_err_nom,
                "mean_err_cmd_m": mean_err_cmd,
                "max_err_cmd_m": max_err_cmd,

                "formation_err_rel": form_err_rel,
                "connectivity_rate": conn_rate,

                "throughput_ratio": float(tp_ratio),
                "latency_proxy": float(lat_proxy),
                "control_overhead": float(ctrl_over),

                "task_reassign": float(task_reassign),
                "task_cost_mean": float(np.mean(err_nom_xy[alive_idx])) if alive_idx.size > 0 else float("nan"),

                "failed_count": float(np.sum(~alive_mask)),
                "alive_ratio": alive_ratio,
                "task_completion_proxy": task_completion_proxy,
                "system_utility": float(system_utility),
                "fault_comm_scale": float(comm_scale),
                "fault_dropout_count": float(len(dropped_agents)),
                "fault_sensor_count": float(len(sensor_bad_agents)),

                "agentic_active": float(agentic_active_step),
                "agentic_ref_shift": float(agentic_ref_shift_step),
                "supervisor_active": float(supervisor_active),
                "supervisor_mode": float(supervisor_mode),
                "ref_shift_norm": float(np.linalg.norm(ref_shift[:2])),
                "formation_scale": float(formation_scale),
                "consensus_scale": float(consensus_scale),
                "consensus_corr_norm": float(consensus_corr_norm),
                "smooth_alpha": float(smooth_alpha),
                "int_hold": float(1.0 if int_hold else 0.0),
                "fa_diag_fault": fa_diag_fault,
                "fa_sensor_conf": float(fa_sensor_conf),
                "fa_wind_conf": float(fa_wind_conf),
                "fa_comm_conf": float(fa_comm_conf),
                "fa_sensor_residual_m": float(fa_sensor_residual),
                "fa_wind_residual_m": float(fa_wind_residual),
                "fa_comm_quality": float(fa_comm_quality),
                "wind_dist_est_norm": float(np.linalg.norm(wind_dist_est_xy)),
                "wind_velocity_bias_norm": float(np.linalg.norm(wind_velocity_bias_xy)),
                "wind_accel_ref_bias_norm": float(np.linalg.norm(wind_accel_ref_bias_xy)),
                "wind_formation_corr_norm": float(wind_formation_corr_norm),
                "comm_observed_quality": float(comm_observed_quality),
                "command_update_quality": float(command_update_quality),
                "control_update_quality": float(control_update_quality),

                "sat_frac": sat_frac_step,
            }
        for i in range(n):
            row[f"x_{i}"] = float(pos_true[i, 0])
            row[f"y_{i}"] = float(pos_true[i, 1])
            row[f"z_{i}"] = float(pos_true[i, 2])
            row[f"pdes_x_{i}"] = float(p_des_used[i, 0])
            row[f"pdes_y_{i}"] = float(p_des_used[i, 1])
            row[f"pnom_x_{i}"] = float(p_nom_assigned[i, 0])
            row[f"pnom_y_{i}"] = float(p_nom_assigned[i, 1])
        rows.append(row)

        obs, *_ = env.step(action)

        # -------------------------------
        # Supervisor update (slow layer)
        # -------------------------------
        if args.controller == "agentic" and supervisor is not None and supervisor.should_tick(dt_ctrl):
            pos_sup = pos_true[alive_idx] if alive_idx.size > 0 else pos_true
            offs_sup = offs_assigned[alive_idx] if alive_idx.size > 0 else offs_assigned
            state = supervisor.step(
                dt_ctrl=dt_ctrl,
                pos_true=pos_sup,
                p_ref_now=p_now,
                formation_err=float(formation_error_relative(pos_sup, offs_sup)),
                connectivity_rate=float(_safe_connectivity(pos_sup, comm_range_eff)),
                sat_mean=float(last_sat_mean),
                phase_id=int(_wind_phase_id(cfg, t)),
                comm_scale=float(comm_scale),
                active_mask=active_mask[alive_idx] if alive_idx.size > 0 else active_mask,
                trusted_mask=trusted_mask[alive_idx] if alive_idx.size > 0 else trusted_mask,
                sensor_corrupt_mask=sensor_corrupt_mask[alive_idx] if alive_idx.size > 0 else sensor_corrupt_mask,
            )
            ref_shift = state.ref_shift
            formation_scale = state.formation_scale
            smooth_alpha = state.smooth_alpha
            int_hold = bool(state.int_hold)
            supervisor_active = float(state.supervisor_active)
            supervisor_mode = float(state.supervisor_mode)

        active_faults = ",".join([str(ev.get("type", "")) for ev in fault.active_events(t)])
        fault_rows.append(
            {
                "t_s": float(t),
                "active_faults": active_faults,
                "dropout_agent_id": ";".join(str(x) for x in dropped_agents),
                "sensor_bad_agent_id": ";".join(str(x) for x in sensor_bad_agents),
                "comm_scale": float(comm_scale),
            }
        )
        prev_true_vel = vel_true_now.copy()
        prev_ref_vel = v_now.copy()

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.controller}_seed{args.seed}.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    if fault.enabled:
        os.makedirs(args.fault_output_dir, exist_ok=True)
        fault_path = os.path.join(args.fault_output_dir, f"{args.controller}_seed{args.seed}_faults_timeline.csv")
        pd.DataFrame(fault_rows).to_csv(fault_path, index=False)
        print(f"Saved: {fault_path}")
    print(f"Saved: {out_path}")
    env.close()


if __name__ == "__main__":
    main()
