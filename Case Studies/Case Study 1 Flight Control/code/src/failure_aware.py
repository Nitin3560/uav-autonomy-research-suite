from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FaultConfidence:
    sensor: float = 0.0
    wind: float = 0.0
    comm: float = 0.0


@dataclass
class DiagnosisSnapshot:
    confidences: FaultConfidence
    active_fault: str
    sensor_counter: int
    wind_counter: int
    comm_counter: int


class FaultDiagnoser:
    """Transparent residual-threshold diagnosis for the PyBullet validation path."""

    def __init__(self, cfg: dict[str, Any]):
        dcfg = cfg.get("diagnosis", {}) or {}
        self.sensor_threshold = float(dcfg.get("sensor_residual_threshold_m", 0.35))
        self.wind_threshold = float(dcfg.get("wind_residual_threshold_m", 7.91))
        self.comm_threshold = float(dcfg.get("comm_quality_threshold", 0.92))
        self.wind_priority_ratio = float(dcfg.get("wind_priority_ratio", 1.35))
        self.persistence_steps = int(dcfg.get("persistence_steps", 3))
        self.release_steps = int(dcfg.get("release_steps", 8))
        self._sensor_counter = 0
        self._wind_counter = 0
        self._comm_counter = 0
        self._sensor_release = 0
        self._wind_release = 0
        self._comm_release = 0

    def _update(self, active: bool, counter: int, release: int) -> tuple[int, int]:
        if active:
            return min(self.persistence_steps, counter + 1), 0
        release += 1
        if release >= self.release_steps:
            counter = max(0, counter - 1)
        return counter, release

    def step(self, *, sensor_residual_m: float, wind_residual_m: float, comm_quality: float) -> DiagnosisSnapshot:
        self._sensor_counter, self._sensor_release = self._update(
            sensor_residual_m > self.sensor_threshold,
            self._sensor_counter,
            self._sensor_release,
        )
        self._wind_counter, self._wind_release = self._update(
            wind_residual_m > self.wind_threshold,
            self._wind_counter,
            self._wind_release,
        )
        self._comm_counter, self._comm_release = self._update(
            comm_quality < self.comm_threshold,
            self._comm_counter,
            self._comm_release,
        )

        denom = max(1, self.persistence_steps)
        conf = FaultConfidence(
            sensor=float(np.clip(self._sensor_counter / denom, 0.0, 1.0)),
            wind=float(np.clip(self._wind_counter / denom, 0.0, 1.0)),
            comm=float(np.clip(self._comm_counter / denom, 0.0, 1.0)),
        )
        active_fault = "nominal"
        if max(conf.sensor, conf.wind, conf.comm) > 0.0:
            wind_ratio = wind_residual_m / max(self.wind_threshold, 1e-9)
            if sensor_residual_m > self.sensor_threshold and conf.sensor > 0.0:
                active_fault = "sensor"
            elif wind_ratio >= self.wind_priority_ratio and conf.wind > 0.0:
                active_fault = "wind"
            elif comm_quality < self.comm_threshold and conf.comm > 0.0:
                active_fault = "comm"
            elif wind_residual_m > self.wind_threshold and conf.wind > 0.0:
                active_fault = "wind"
            else:
                active_fault = max(
                    [("sensor", conf.sensor), ("wind", conf.wind), ("comm", conf.comm)],
                    key=lambda item: item[1],
                )[0]
        return DiagnosisSnapshot(
            confidences=conf,
            active_fault=active_fault,
            sensor_counter=self._sensor_counter,
            wind_counter=self._wind_counter,
            comm_counter=self._comm_counter,
        )


@dataclass
class FailureAwareCommand:
    speed_scale: float = 1.0
    formation_scale: float = 1.0
    consensus_scale: float = 1.0
    connectivity_bias_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    smoothing_alpha: float = 1.0
    sensor_reject_conf: float = 0.0
    detected_mode: str = "nominal"


class FailureAwareSupervisor:
    """Maps fault confidence to bounded reference adaptations before DSLPIDControl."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg.get("failure_aware", {}) or {}
        self._last_cmd = FailureAwareCommand()

    def step(self, diagnosis: DiagnosisSnapshot, group_error_xy: np.ndarray) -> FailureAwareCommand:
        mode = diagnosis.active_fault
        conf = diagnosis.confidences
        cmd = FailureAwareCommand(detected_mode=mode)

        if mode == "wind":
            wind_conf = conf.wind
            wind_speed_scale = float(self.cfg.get("wind_speed_scale", 0.72))
            wind_formation_scale = float(self.cfg.get("wind_formation_scale", 1.0))
            wind_consensus_scale = float(self.cfg.get("wind_consensus_scale", 1.0))
            wind_bias_gain = float(self.cfg.get("wind_bias_gain", 0.85))
            bias_limit = float(self.cfg.get("wind_ref_shift_limit_m", 0.20))
            cmd.speed_scale = 1.0 - (1.0 - wind_speed_scale) * wind_conf
            cmd.formation_scale = 1.0 - (1.0 - wind_formation_scale) * wind_conf
            cmd.consensus_scale = 1.0 - (1.0 - wind_consensus_scale) * wind_conf
            raw_bias = -np.asarray(group_error_xy, dtype=float) * wind_bias_gain * wind_conf
            norm = float(np.linalg.norm(raw_bias))
            if norm > bias_limit:
                raw_bias *= bias_limit / (norm + 1e-9)
            cmd.connectivity_bias_xy = raw_bias

        elif mode == "sensor":
            sensor_conf = conf.sensor
            sensor_alpha = float(self.cfg.get("sensor_smoothing_alpha", 0.35))
            cmd.smoothing_alpha = 1.0 - (1.0 - sensor_alpha) * sensor_conf
            cmd.sensor_reject_conf = sensor_conf

        elif mode == "comm":
            comm_conf = conf.comm
            comm_speed_scale = float(self.cfg.get("comm_speed_scale", 0.95))
            comm_formation_scale = float(self.cfg.get("comm_formation_scale", 0.78))
            comm_consensus_scale = float(self.cfg.get("comm_consensus_scale", 0.20))
            cmd.speed_scale = 1.0 - (1.0 - comm_speed_scale) * comm_conf
            cmd.formation_scale = 1.0 - (1.0 - comm_formation_scale) * comm_conf
            cmd.consensus_scale = 1.0 - (1.0 - comm_consensus_scale) * comm_conf
            bias_limit = float(self.cfg.get("comm_connectivity_bias_m", 0.20)) * comm_conf
            group_error = np.asarray(group_error_xy, dtype=float)
            norm = float(np.linalg.norm(group_error))
            if norm > 1e-9 and bias_limit > 0.0:
                cmd.connectivity_bias_xy = -group_error / norm * bias_limit

        elif mode == "nominal":
            blend = float(self.cfg.get("recovery_blend_rate", 0.08))
            cmd.speed_scale = blend + (1.0 - blend) * self._last_cmd.speed_scale
            cmd.formation_scale = blend + (1.0 - blend) * self._last_cmd.formation_scale
            cmd.consensus_scale = blend + (1.0 - blend) * self._last_cmd.consensus_scale
            cmd.smoothing_alpha = blend + (1.0 - blend) * self._last_cmd.smoothing_alpha
            cmd.sensor_reject_conf = (1.0 - blend) * self._last_cmd.sensor_reject_conf
            cmd.connectivity_bias_xy = (1.0 - blend) * self._last_cmd.connectivity_bias_xy

        self._last_cmd = cmd
        return cmd
