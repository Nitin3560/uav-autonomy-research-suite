from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import yaml

from case_study_2.evaluation.eval_runner import run_one
from case_study_2.utils.config_loader import load_yaml


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _safe_copy_tree(src: str, dst: str) -> None:
    if not os.path.exists(src):
        return
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _stress_yaml(base: dict, alpha: float, range_scale: float, buffer_scale: float) -> dict:
    y = json.loads(json.dumps(base))
    env = y["env"]

    env["sensing"]["bytes_per_update"] = int(round(float(env["sensing"]["bytes_per_update"]) * alpha))
    env["users"]["bytes_per_step"] = int(round(float(env["users"]["bytes_per_step"]) * alpha))

    env["comm"]["comm_range_m"] = float(env["comm"]["comm_range_m"]) * float(range_scale)
    env["comm"]["base_range_m"] = float(env["comm"]["base_range_m"]) * float(range_scale)

    env["comm"]["buffer_bytes_max"] = max(1, int(round(float(env["comm"]["buffer_bytes_max"]) * float(buffer_scale))))
    return y


def _write_yaml(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _policy_label(method: str) -> str:
    if method == "mappo_full":
        return "Agentic"
    if method == "static":
        return "Static"
    if method == "greedy":
        return "Greedy"
    return method


def _mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def _std(vals: list[float]) -> float:
    return float(np.std(vals)) if vals else 0.0


def _plot_high_stress_bar(rows: list[dict], out_png: str) -> None:
    plt.rcParams["font.family"] = "Times New Roman"

    s2 = [r for r in rows if r["stress_level"] == "S2"]
    by_policy = defaultdict(list)
    for r in s2:
        by_policy[r["policy"]].append(r)

    policies = [p for p in ["Static", "Greedy", "Agentic"] if p in by_policy]
    delivery_means = [_mean([x["delivery_rate_pct"] for x in by_policy[p]]) for p in policies]
    delivery_stds = [_std([x["delivery_rate_pct"] for x in by_policy[p]]) for p in policies]
    loss_means = [_mean([x["packet_loss_pct"] for x in by_policy[p]]) for p in policies]
    loss_stds = [_std([x["packet_loss_pct"] for x in by_policy[p]]) for p in policies]

    x = np.arange(len(policies))
    w = 0.38

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.8))
    ax.bar(x - w / 2, delivery_means, w, yerr=delivery_stds, label="Delivery Rate (%)")
    ax.bar(x + w / 2, loss_means, w, yerr=loss_stds, label="Packet Loss (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(policies)
    ax.set_ylabel("Percent")
    ax.set_title("Experiment 1 (S2 High Stress): Delivery vs Loss")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    root = _repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-env", default=os.path.join(root, "configs", "env_easy.yaml"))
    ap.add_argument("--agentic-ckpt", default=os.path.join(root, "outputs", "checkpoints", "mappo.pt"))
    ap.add_argument("--out-root", default=os.path.join(root, "outputs", "experiment1_stress_resilience"))
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out_root, ts)
    cfg_dir = os.path.join(out_dir, "configs")
    os.makedirs(cfg_dir, exist_ok=True)

    # Save previous key result folders before this experiment.
    snapshot_dir = os.path.join(out_dir, "previous_results_snapshot")
    os.makedirs(snapshot_dir, exist_ok=True)
    _safe_copy_tree(
        os.path.join(root, "outputs", "case3_qos_rllib_10seed_easy"),
        os.path.join(snapshot_dir, "case3_qos_rllib_10seed_easy"),
    )
    _safe_copy_tree(
        os.path.join(root, "outputs", "fault_cs2_10seed"),
        os.path.join(snapshot_dir, "fault_cs2_10seed"),
    )

    base_yaml = load_yaml(args.base_env)
    stress_points = {
        "S0": {"alpha": 1.0, "range_scale": 1.0, "buffer_scale": 1.0, "seeds": [1]},
        "S1": {"alpha": 2.0, "range_scale": 0.75, "buffer_scale": 1.0, "seeds": [1]},
        "S2": {"alpha": 3.0, "range_scale": 0.5, "buffer_scale": 0.5, "seeds": [1, 2, 3]},
    }

    methods = ["static", "greedy", "mappo_full"]

    all_rows: list[dict] = []
    for level, spec in stress_points.items():
        y = _stress_yaml(base_yaml, spec["alpha"], spec["range_scale"], spec["buffer_scale"])
        cfg_path = os.path.join(cfg_dir, f"{level}.yaml")
        _write_yaml(cfg_path, y)

        for seed in spec["seeds"]:
            for method in methods:
                r = run_one(
                    seed=seed,
                    method=method,
                    cfg_path_env=cfg_path,
                    ckpt_path=args.agentic_ckpt if method == "mappo_full" else None,
                )
                generated = float(r.get("bytes_generated_total", 0.0))
                delivered = float(r.get("total_bytes_delivered", 0.0))
                dropped = float(r.get("bytes_dropped_total", 0.0))
                row = {
                    "stress_level": level,
                    "seed": seed,
                    "policy": _policy_label(method),
                    "method": method,
                    "alpha": spec["alpha"],
                    "range_scale": spec["range_scale"],
                    "buffer_scale": spec["buffer_scale"],
                    "generated": generated,
                    "delivered": delivered,
                    "dropped": dropped,
                    "throughput_bps": float(r.get("throughput_bps", 0.0)),
                    "delivery_rate_pct": (100.0 * delivered / generated) if generated > 0 else 0.0,
                    "packet_loss_pct": (100.0 * dropped / generated) if generated > 0 else 0.0,
                }
                all_rows.append(row)

    csv_path = os.path.join(out_dir, "stress_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "stress_level",
                "seed",
                "policy",
                "method",
                "alpha",
                "range_scale",
                "buffer_scale",
                "delivered",
                "dropped",
                "generated",
                "throughput_bps",
                "delivery_rate_pct",
                "packet_loss_pct",
            ],
        )
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    agg = defaultdict(lambda: defaultdict(list))
    for r in all_rows:
        k = (r["stress_level"], r["policy"])
        agg[k]["delivery_rate_pct"].append(r["delivery_rate_pct"])
        agg[k]["packet_loss_pct"].append(r["packet_loss_pct"])
        agg[k]["throughput_bps"].append(r["throughput_bps"])

    agg_rows = []
    for (stress, policy), m in sorted(agg.items()):
        agg_rows.append(
            {
                "stress_level": stress,
                "policy": policy,
                "delivery_rate_mean": _mean(m["delivery_rate_pct"]),
                "delivery_rate_std": _std(m["delivery_rate_pct"]),
                "packet_loss_mean": _mean(m["packet_loss_pct"]),
                "packet_loss_std": _std(m["packet_loss_pct"]),
                "throughput_mean_bps": _mean(m["throughput_bps"]),
                "throughput_std_bps": _std(m["throughput_bps"]),
            }
        )

    agg_path = os.path.join(out_dir, "stress_results_aggregate.csv")
    with open(agg_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "stress_level",
                "policy",
                "delivery_rate_mean",
                "delivery_rate_std",
                "packet_loss_mean",
                "packet_loss_std",
                "throughput_mean_bps",
                "throughput_std_bps",
            ],
        )
        w.writeheader()
        for r in agg_rows:
            w.writerow(r)

    fig_path = os.path.join(out_dir, "fig_stress.png")
    _plot_high_stress_bar(all_rows, fig_path)

    meta = {
        "out_dir": out_dir,
        "csv": csv_path,
        "aggregate_csv": agg_path,
        "figure": fig_path,
        "stress_points": stress_points,
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
