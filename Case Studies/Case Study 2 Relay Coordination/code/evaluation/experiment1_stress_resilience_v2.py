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
from case_study_2.evaluation.fault_injector import FaultConfig, FaultInjector
from case_study_2.utils.config_loader import load_yaml, build_env_cfg

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _safe_copy_tree(src: str, dst: str) -> None:
    if not os.path.exists(src):
        return
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _stress_yaml(base: dict, alpha: float, buffer_scale: float) -> dict:
    y = json.loads(json.dumps(base))
    env = y["env"]

    env["sensing"]["bytes_per_update"] = int(round(float(env["sensing"]["bytes_per_update"]) * alpha))
    env["users"]["bytes_per_step"] = int(round(float(env["users"]["bytes_per_step"]) * alpha))
    env["comm"]["buffer_bytes_max"] = max(1, int(round(float(env["comm"]["buffer_bytes_max"]) * float(buffer_scale))))
    return y


def _write_yaml(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _policy_label(method: str) -> str:
    return {
        "mappo_full": "Agentic",
        "static": "Static",
        "greedy": "Greedy",
        "fixed_relay": "FixedRelay",
    }.get(method, method)


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _std(xs: list[float]) -> float:
    return float(np.std(xs)) if xs else 0.0


def _read_ts(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _recovery_time_s(ts_rows: list[dict], t0: int, duration: int, dt_s: float, pre_window: int = 30) -> float:
    if not ts_rows:
        return -1.0
    te = t0 + duration
    pre_vals = [float(r.get("throughput_bps_now", 0.0)) for r in ts_rows if (t0 - pre_window) <= int(r.get("step", -1)) < t0]
    if not pre_vals:
        return -1.0
    thr = 0.9 * float(np.mean(pre_vals))
    post = [r for r in ts_rows if int(r.get("step", -1)) >= te]
    for r in post:
        if float(r.get("throughput_bps_now", 0.0)) >= thr:
            return float((int(r.get("step", te)) - te) * dt_s)
    return -1.0


def _plot_high_stress_bar(rows: list[dict], out_png: str) -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    s2 = [r for r in rows if r["stress_level"] == "S2"]
    by_policy = defaultdict(list)
    for r in s2:
        by_policy[r["policy"]].append(r)

    # Primary IEEE Network figure: only Static, Greedy, Agentic as requested.
    policies = [p for p in ["Static", "Greedy", "Agentic"] if p in by_policy]
    delivery = [_mean([x["delivery_rate_pct"] for x in by_policy[p]]) for p in policies]
    delivery_sd = [_std([x["delivery_rate_pct"] for x in by_policy[p]]) for p in policies]
    undel = [_mean([x["undelivered_pct"] for x in by_policy[p]]) for p in policies]
    undel_sd = [_std([x["undelivered_pct"] for x in by_policy[p]]) for p in policies]

    x = np.arange(len(policies))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(x - w / 2, delivery, w, yerr=delivery_sd, label="Delivery Rate (%)")
    ax.bar(x + w / 2, undel, w, yerr=undel_sd, label="Undelivered (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(policies)
    ax.set_ylabel("Percent")
    ax.set_title("Experiment 1 (S2 High Stress): Delivery vs Undelivered")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _plot_stress_curve(rows: list[dict], out_png: str) -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    order = ["S0", "S1", "S2"]
    policies = ["Static", "Greedy", "Agentic"]
    grouped = defaultdict(list)
    for r in rows:
        if r["policy"] in policies:
            grouped[(r["stress_level"], r["policy"])].append(float(r["delivery_rate_pct"]))

    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for p in policies:
        y = []
        yerr = []
        for s in order:
            vals = grouped.get((s, p), [])
            y.append(_mean(vals))
            yerr.append(_std(vals))
        ax.errorbar(x, y, yerr=yerr, marker="o", linewidth=2, capsize=3, label=p)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Delivery Rate (%)")
    ax.set_xlabel("Stress Level")
    ax.set_title("Experiment 1: Stress Intensity vs Delivery Rate")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def _p_wilcoxon(x: list[float], y: list[float], alt: str) -> float:
    if wilcoxon is None or len(x) != len(y) or len(x) < 3:
        return -1.0
    try:
        return float(wilcoxon(x, y, alternative=alt).pvalue)
    except Exception:
        return -1.0


def main() -> None:
    root = _repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-env", default=os.path.join(root, "configs", "env_easy.yaml"))
    ap.add_argument("--agentic-ckpt", default=os.path.join(root, "outputs", "checkpoints", "mappo.pt"))
    ap.add_argument("--out-root", default=os.path.join(root, "outputs", "experiment1_stress_resilience_v2"))
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out_root, ts)
    cfg_dir = os.path.join(out_dir, "configs")
    ts_dir = os.path.join(out_dir, "timeseries")
    os.makedirs(cfg_dir, exist_ok=True)
    os.makedirs(ts_dir, exist_ok=True)

    snapshot_dir = os.path.join(out_dir, "previous_results_snapshot")
    os.makedirs(snapshot_dir, exist_ok=True)
    _safe_copy_tree(os.path.join(root, "outputs", "experiment1_stress_resilience"), os.path.join(snapshot_dir, "experiment1_stress_resilience"))
    _safe_copy_tree(os.path.join(root, "outputs", "case3_qos_rllib_10seed_easy"), os.path.join(snapshot_dir, "case3_qos_rllib_10seed_easy"))

    base_yaml = load_yaml(args.base_env)
    stress_points = {
        "S0": {"alpha": 1.0, "range_scale": 1.0, "buffer_scale": 1.0, "seeds": [1, 2, 3]},
        "S1": {"alpha": 2.0, "range_scale": 0.75, "buffer_scale": 1.0, "seeds": [1, 2, 3]},
        "S2": {"alpha": 3.0, "range_scale": 0.5, "buffer_scale": 0.5, "seeds": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
    }

    methods = ["static", "fixed_relay", "greedy", "mappo_full"]
    all_rows: list[dict] = []

    for level, spec in stress_points.items():
        y = _stress_yaml(base_yaml, alpha=spec["alpha"], buffer_scale=spec["buffer_scale"])
        cfg_path = os.path.join(cfg_dir, f"{level}.yaml")
        _write_yaml(cfg_path, y)

        for seed in spec["seeds"]:
            cfg = build_env_cfg(y, seed=seed)
            t0 = int(0.30 * cfg.horizon_steps)
            duration = int(0.40 * cfg.horizon_steps)
            severity = 1.0 - float(spec["range_scale"])
            fault = None
            if severity > 0:
                fault = FaultInjector(FaultConfig(
                    num_agents=cfg.num_agents,
                    horizon_steps=cfg.horizon_steps,
                    fault_type="comm",
                    t0=t0,
                    duration=duration,
                    severity=severity,
                    seed=seed,
                ))

            for method in methods:
                run_ts_dir = os.path.join(ts_dir, level, method)
                os.makedirs(run_ts_dir, exist_ok=True)
                r = run_one(
                    seed=seed,
                    method=method,
                    cfg_path_env=cfg_path,
                    ckpt_path=args.agentic_ckpt if method == "mappo_full" else None,
                    log_timeseries=True,
                    timeseries_dir=run_ts_dir,
                    fault_injector=fault,
                    fault_log_steps=False,
                )

                ts_file = os.path.join(run_ts_dir, f"timeseries_{method}_seed{seed}.jsonl")
                ts_rows = _read_ts(ts_file)

                generated = float(r.get("bytes_generated_total", 0.0))
                delivered = float(r.get("total_bytes_delivered", 0.0))
                dropped = float(r.get("bytes_dropped_total", 0.0))
                undelivered = max(0.0, generated - delivered)

                row = {
                    "stress_level": level,
                    "seed": seed,
                    "policy": _policy_label(method),
                    "method": method,
                    "alpha": spec["alpha"],
                    "range_scale": spec["range_scale"],
                    "buffer_scale": spec["buffer_scale"],
                    "delivered": delivered,
                    "dropped": dropped,
                    "generated": generated,
                    "throughput_bps": float(r.get("throughput_bps", 0.0)),
                    "delivery_rate_pct": (100.0 * delivered / generated) if generated > 0 else 0.0,
                    "packet_loss_pct": (100.0 * dropped / generated) if generated > 0 else 0.0,
                    "undelivered_pct": (100.0 * undelivered / generated) if generated > 0 else 0.0,
                    "recovery_time_s": _recovery_time_s(ts_rows, t0=t0, duration=duration, dt_s=cfg.dt_s),
                }
                all_rows.append(row)

    raw_csv = os.path.join(out_dir, "stress_results.csv")
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    # Minimal deliverable CSV requested in the prompt.
    minimal_csv = os.path.join(out_dir, "stress_results_minimal.csv")
    with open(minimal_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["stress_level", "policy", "delivered", "dropped", "generated", "throughput_bps"],
        )
        w.writeheader()
        for r in all_rows:
            w.writerow(
                {
                    "stress_level": r["stress_level"],
                    "policy": r["policy"],
                    "delivered": r["delivered"],
                    "dropped": r["dropped"],
                    "generated": r["generated"],
                    "throughput_bps": r["throughput_bps"],
                }
            )

    agg = defaultdict(lambda: defaultdict(list))
    for r in all_rows:
        k = (r["stress_level"], r["policy"])
        for m in ["delivery_rate_pct", "packet_loss_pct", "undelivered_pct", "throughput_bps", "recovery_time_s"]:
            agg[k][m].append(float(r[m]))

    agg_rows = []
    for (stress, policy), d in sorted(agg.items()):
        agg_rows.append({
            "stress_level": stress,
            "policy": policy,
            "delivery_rate_mean": _mean(d["delivery_rate_pct"]),
            "delivery_rate_std": _std(d["delivery_rate_pct"]),
            "packet_loss_mean": _mean(d["packet_loss_pct"]),
            "packet_loss_std": _std(d["packet_loss_pct"]),
            "undelivered_mean": _mean(d["undelivered_pct"]),
            "undelivered_std": _std(d["undelivered_pct"]),
            "throughput_mean_bps": _mean(d["throughput_bps"]),
            "throughput_std_bps": _std(d["throughput_bps"]),
            "recovery_time_mean_s": _mean([x for x in d["recovery_time_s"] if x >= 0]),
            "recovery_time_std_s": _std([x for x in d["recovery_time_s"] if x >= 0]),
        })

    agg_csv = os.path.join(out_dir, "stress_results_aggregate.csv")
    with open(agg_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        for r in agg_rows:
            w.writerow(r)

    # S2 significance checks
    s2 = [r for r in all_rows if r["stress_level"] == "S2"]
    by_pol = defaultdict(list)
    for r in s2:
        by_pol[r["policy"]].append(r)

    stats = {}
    if "Agentic" in by_pol and "Static" in by_pol:
        a = sorted(by_pol["Agentic"], key=lambda x: x["seed"])
        b = sorted(by_pol["Static"], key=lambda x: x["seed"])
        stats["Agentic_vs_Static_S2"] = {
            "n": len(a),
            "p_delivery_greater": _p_wilcoxon([x["delivery_rate_pct"] for x in a], [x["delivery_rate_pct"] for x in b], "greater"),
            "p_undelivered_less": _p_wilcoxon([x["undelivered_pct"] for x in a], [x["undelivered_pct"] for x in b], "less"),
            "p_throughput_greater": _p_wilcoxon([x["throughput_bps"] for x in a], [x["throughput_bps"] for x in b], "greater"),
        }
    if "Agentic" in by_pol and "Greedy" in by_pol:
        a = sorted(by_pol["Agentic"], key=lambda x: x["seed"])
        b = sorted(by_pol["Greedy"], key=lambda x: x["seed"])
        stats["Agentic_vs_Greedy_S2"] = {
            "n": len(a),
            "p_delivery_greater": _p_wilcoxon([x["delivery_rate_pct"] for x in a], [x["delivery_rate_pct"] for x in b], "greater"),
            "p_undelivered_less": _p_wilcoxon([x["undelivered_pct"] for x in a], [x["undelivered_pct"] for x in b], "less"),
            "p_throughput_greater": _p_wilcoxon([x["throughput_bps"] for x in a], [x["throughput_bps"] for x in b], "greater"),
        }

    stats_json = os.path.join(out_dir, "stress_significance_S2.json")
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    fig_path = os.path.join(out_dir, "fig_stress.png")
    _plot_high_stress_bar(all_rows, fig_path)
    fig_curve_path = os.path.join(out_dir, "fig_stress_curve.png")
    _plot_stress_curve(all_rows, fig_curve_path)

    meta = {
        "out_dir": out_dir,
        "raw_csv": raw_csv,
        "minimal_csv": minimal_csv,
        "aggregate_csv": agg_csv,
        "significance_json": stats_json,
        "figure": fig_path,
        "figure_curve": fig_curve_path,
        "stress_points": stress_points,
        "methods": methods,
        "notes": "Dynamic comm degradation applied as stress window via FaultInjector; load and buffer via config.",
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
