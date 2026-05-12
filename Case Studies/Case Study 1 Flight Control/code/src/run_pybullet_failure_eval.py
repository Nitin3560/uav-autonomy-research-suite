from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd


SCENARIOS = {
    "wind": "configs/scenario_failure_aware_wind_pybullet.yaml",
    "wind_stress": "configs/scenario_failure_aware_wind_stress_pybullet.yaml",
    "communication": "configs/scenario_failure_aware_comm_pybullet.yaml",
    "communication_stress": "configs/scenario_failure_aware_comm_stress_pybullet.yaml",
    "sensor": "configs/scenario_failure_aware_sensor_pybullet.yaml",
    "combined": "configs/scenario_failure_aware_pybullet.yaml",
}

CONTROLLERS = {
    "pid": "PID baseline",
    "agentic": "Generic supervisor",
    "failure_aware": "Failure-aware supervisor",
}

WINDOWS = {
    "pre": (10.0, 20.0),
    "fault": (20.0, 30.0),
    "post": (30.0, 40.0),
}


def _rmse(series: pd.Series) -> float:
    return float(math.sqrt(float((series.astype(float) ** 2).mean())))


def _window_summary(df: pd.DataFrame, scenario: str, controller: str, seed: int) -> list[dict[str, float | str | int]]:
    rows: list[dict[str, float | str | int]] = []
    for window, (t0, t1) in WINDOWS.items():
        seg = df[(df["t"] >= t0) & (df["t"] < t1)]
        if seg.empty:
            continue
        rows.append(
            {
                "scenario": scenario,
                "controller": controller,
                "controller_label": CONTROLLERS[controller],
                "seed": seed,
                "window": window,
                "mean_tracking_error_m": float(seg["mean_err_m"].mean()),
                "tracking_rmse_m": _rmse(seg["mean_err_m"]),
                "formation_error_rel": float(seg["formation_err_rel"].mean()),
                "connectivity_rate": float(seg["connectivity_rate"].mean()),
                "supervisor_active_rate": float(seg["supervisor_active"].mean()),
                "sat_frac": float(seg["sat_frac"].mean()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--scenarios", choices=list(SCENARIOS), nargs="+", default=["wind", "communication", "sensor"])
    parser.add_argument("--controllers", choices=list(CONTROLLERS), nargs="+", default=["pid", "agentic", "failure_aware"])
    parser.add_argument("--out-root", type=Path, default=Path("pybullet_failure_aware_validation/results"))
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, float | str | int]] = []

    for scenario in args.scenarios:
        config = SCENARIOS[scenario]
        for controller in args.controllers:
            csv_dir = args.out_root / scenario / "csv"
            fault_dir = args.out_root / scenario / "faults"
            csv_dir.mkdir(parents=True, exist_ok=True)
            fault_dir.mkdir(parents=True, exist_ok=True)
            for seed in args.seeds:
                cmd = [
                    sys.executable,
                    "-m",
                    "src.run_one",
                    "--config",
                    config,
                    "--controller",
                    controller,
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(csv_dir),
                    "--fault-output-dir",
                    str(fault_dir),
                ]
                print("Running:", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
                csv_path = csv_dir / f"{controller}_seed{seed}.csv"
                df = pd.read_csv(csv_path)
                summary_rows.extend(_window_summary(df, scenario, controller, seed))

    summary = pd.DataFrame(summary_rows)
    summary_path = args.out_root / "window_summary_by_seed.csv"
    summary.to_csv(summary_path, index=False)

    aggregate = (
        summary.groupby(["scenario", "controller", "controller_label", "window"], as_index=False)
        .agg(
            mean_tracking_error_m=("mean_tracking_error_m", "mean"),
            tracking_rmse_m=("tracking_rmse_m", "mean"),
            formation_error_rel=("formation_error_rel", "mean"),
            connectivity_rate=("connectivity_rate", "mean"),
            supervisor_active_rate=("supervisor_active_rate", "mean"),
            sat_frac=("sat_frac", "mean"),
        )
    )
    aggregate_path = args.out_root / "window_summary_aggregate.csv"
    aggregate.to_csv(aggregate_path, index=False)
    print("Saved:", summary_path)
    print("Saved:", aggregate_path)


if __name__ == "__main__":
    main()
