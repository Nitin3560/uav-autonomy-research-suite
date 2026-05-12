from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass
class Exp2Config:
    # Sweep
    swarm_sizes: list[int]
    # Common normalization/operating assumptions
    duration_s: float = 120.0
    ctrl_period_s: float = 0.5
    phy_capacity_bps: float = 1_000_000.0
    # Scenario descriptors (stored for traceability)
    traffic_load_per_uav_bps: float = 50_000.0
    mobility_model: str = "lawnmower_constant_speed"
    # Centralized overhead model (shared coordinator control plane)
    central_state_uplink_bytes_per_uav: int = 96
    central_decision_downlink_bytes_per_uav: int = 64
    # Bounded-local agentic model
    agentic_k_neighbors: int = 3
    agentic_neighbor_msg_bytes: int = 16


def _periods(cfg: Exp2Config) -> int:
    return int(round(cfg.duration_s / cfg.ctrl_period_s))


def _centralized_coord_bytes_total(n: int, cfg: Exp2Config) -> int:
    # Each period: every UAV uploads state, controller sends per-UAV decision bytes.
    per_period = n * (
        int(cfg.central_state_uplink_bytes_per_uav) + int(cfg.central_decision_downlink_bytes_per_uav)
    )
    return int(_periods(cfg) * per_period)


def _agentic_coord_bytes_total(n: int, cfg: Exp2Config) -> int:
    # Each UAV exchanges one bounded-size summary with K neighbors per control period.
    # Count sender-side bytes only; this is standard for total emitted control bytes.
    per_period = n * int(cfg.agentic_k_neighbors) * int(cfg.agentic_neighbor_msg_bytes)
    return int(_periods(cfg) * per_period)


def _overhead_pct(coord_bytes_total: int, cfg: Exp2Config) -> float:
    return float(8.0 * float(coord_bytes_total) / (cfg.phy_capacity_bps * cfg.duration_s) * 100.0)


def _write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["N", "method", "coord_bytes_total", "overhead_pct"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _plot(rows: list[dict], cfg: Exp2Config, out_png: str) -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    order = ["Centralized", "AgenticLocal"]
    colors = {"Centralized": "#4e79a7", "AgenticLocal": "#e15759"}
    markers = {"Centralized": "s", "AgenticLocal": "o"}

    for method in order:
        sub = sorted([r for r in rows if r["method"] == method], key=lambda x: x["N"])
        xs = [r["N"] for r in sub]
        ys = [r["overhead_pct"] for r in sub]
        ax.plot(xs, ys, marker=markers[method], linewidth=2.2, markersize=5.5, color=colors[method], label=method)

    ax.set_xlabel("Number of UAVs (N)")
    ax.set_ylabel("Coordination Overhead (% of nominal link capacity)")
    ax.set_title("Experiment 2: Scalability of Coordination Overhead")
    ax.set_xticks(cfg.swarm_sizes)
    ax.grid(alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=240)
    plt.close(fig)


def main() -> None:
    root = _repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.path.join(root, "outputs", "experiment2_scalability_overhead"))
    ap.add_argument("--sizes", default="5,10,15,20,25,30", help="Comma-separated N values")
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--ctrl-period-s", type=float, default=0.5)
    ap.add_argument("--phy-capacity-bps", type=float, default=1_000_000.0)
    ap.add_argument("--traffic-load-per-uav-bps", type=float, default=50_000.0)
    ap.add_argument("--central-uplink-bytes", type=int, default=96)
    ap.add_argument("--central-downlink-bytes", type=int, default=64)
    ap.add_argument("--agentic-k", type=int, default=3)
    ap.add_argument("--agentic-neighbor-msg-bytes", type=int, default=16)
    args = ap.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    cfg = Exp2Config(
        swarm_sizes=sizes,
        duration_s=float(args.duration_s),
        ctrl_period_s=float(args.ctrl_period_s),
        phy_capacity_bps=float(args.phy_capacity_bps),
        traffic_load_per_uav_bps=float(args.traffic_load_per_uav_bps),
        central_state_uplink_bytes_per_uav=int(args.central_uplink_bytes),
        central_decision_downlink_bytes_per_uav=int(args.central_downlink_bytes),
        agentic_k_neighbors=int(args.agentic_k),
        agentic_neighbor_msg_bytes=int(args.agentic_neighbor_msg_bytes),
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out_root, ts)
    os.makedirs(out_dir, exist_ok=True)

    rows: list[dict] = []
    for n in cfg.swarm_sizes:
        c_bytes = _centralized_coord_bytes_total(n, cfg)
        a_bytes = _agentic_coord_bytes_total(n, cfg)
        rows.append({
            "N": int(n),
            "method": "Centralized",
            "coord_bytes_total": int(c_bytes),
            "overhead_pct": _overhead_pct(c_bytes, cfg),
        })
        rows.append({
            "N": int(n),
            "method": "AgenticLocal",
            "coord_bytes_total": int(a_bytes),
            "overhead_pct": _overhead_pct(a_bytes, cfg),
        })

    csv_path = os.path.join(out_dir, "scalability_overhead.csv")
    fig_path = os.path.join(out_dir, "fig_scalability.png")
    meta_path = os.path.join(out_dir, "run_meta.json")

    _write_csv(rows, csv_path)
    _plot(rows, cfg, fig_path)

    meta = {
        "out_dir": out_dir,
        "csv": csv_path,
        "figure": fig_path,
        "config": asdict(cfg),
        "notes": [
            "Centralized model counts per-period uplink state reports from all UAVs plus downlink coordination decisions from a central node.",
            "AgenticLocal model counts bounded-size neighbor exchanges with fixed K-nearest coordination (K constant across N).",
            "Overhead normalized by nominal PHY capacity and run duration: 8*coord_bytes_total/(C*T)*100.",
        ],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
