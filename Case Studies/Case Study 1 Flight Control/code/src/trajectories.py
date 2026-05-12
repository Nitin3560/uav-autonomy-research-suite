from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np


def formation_offsets(cfg: Dict[str, Any], n: int) -> np.ndarray:
    f = cfg.get("formation", None)
    if f is None:
        spacing = float((cfg.get("formation", {}) or {}).get("spacing_m", 0.6))
        f = {"type": "square" if n == 4 else "line", "spacing_m": spacing}

    spacing = float(f.get("spacing_m", 0.6))
    ftype = str(f.get("type", "line")).lower()

    if ftype == "square" and n == 4:
        return np.array([
            [-spacing/2, -spacing/2, 0.0],
            [-spacing/2, +spacing/2, 0.0],
            [+spacing/2, -spacing/2, 0.0],
            [+spacing/2, +spacing/2, 0.0],
        ], dtype=float)

    offs = np.zeros((n, 3), dtype=float)
    for i in range(n):
        offs[i] = np.array([(i - (n - 1) / 2) * spacing, 0.0, 0.0], dtype=float)
    return offs


def p_ref(cfg: Dict[str, Any], t: float) -> Tuple[np.ndarray, np.ndarray]:
    tr = cfg["trajectory"]
    typ = str(tr["type"]).lower()
    if typ in {"line", "forward"}:
        z = float(tr.get("altitude_m", 2.0))
        start_xy = tr.get("start_xy", tr.get("center_xy", [0.0, 0.0]))
        sx, sy = float(start_xy[0]), float(start_xy[1])
        if "velocity_mps" in tr:
            vx, vy = tr["velocity_mps"]
            vx, vy = float(vx), float(vy)
        else:
            speed = float(tr.get("speed_mps", 0.35))
            heading = float(tr.get("heading_rad", 0.0))
            vx = speed * np.cos(heading)
            vy = speed * np.sin(heading)
        return np.array([sx + vx * t, sy + vy * t, z], dtype=float), np.array([vx, vy, 0.0], dtype=float)

    R = float(tr["radius_m"])
    z = float(tr["altitude_m"])
    T = float(tr["period_s"])
    cx, cy = tr["center_xy"]
    w = 2.0 * np.pi / T

    if typ == "circle":
        x = cx + R * np.cos(w * t)
        y = cy + R * np.sin(w * t)
        vx = -R * w * np.sin(w * t)
        vy = +R * w * np.cos(w * t)
        return np.array([x, y, z], dtype=float), np.array([vx, vy, 0.0], dtype=float)

    if typ == "lemniscate":
        x = cx + R * np.sin(w * t)
        y = cy + R * np.sin(w * t) * np.cos(w * t)
        vx = R * w * np.cos(w * t)
        vy = R * w * (np.cos(2 * w * t))
        return np.array([x, y, z], dtype=float), np.array([vx, vy, 0.0], dtype=float)

    if typ == "lawnmower":
        L = 2 * R
        leg_T = T / 4
        speed = L / leg_T
        phase = (t % T) / T
        lane = int(phase * 4)
        if lane > 3:
            lane = 3
        y_levels = np.linspace(-R, R, 4)
        y = cy + y_levels[lane]
        if lane % 2 == 0:
            x = cx - R + speed * (t % leg_T)
            vx = speed
        else:
            x = cx + R - speed * (t % leg_T)
            vx = -speed
        return np.array([x, y, z], dtype=float), np.array([vx, 0.0, 0.0], dtype=float)

    raise ValueError(f"Unknown trajectory type: {typ}")
