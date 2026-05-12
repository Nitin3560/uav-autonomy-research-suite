# Results Index

This file points to the curated result folders kept in the public release.

## Case Study 1: Failure Aware Quadrotor Formation Control

Path: [`../Case Studies/Case Study 1 Flight Control/results`](<../Case Studies/Case Study 1 Flight Control/results>)

Key folders:
- `pybullet_validation/results/`: base PyBullet validation summaries.
- `pybullet_validation/results_wind_20seed_791/`: wind fault multi seed validation.
- `pybullet_validation/results_comm_T90_final_20seed/`: communication fault multi seed validation.
- `pybullet_validation/results_sensor_5seed/`: sensor fault validation.
- `pybullet_validation/results_wind_stress_5seed/`: wind stress validation.

Common files:
- `window_summary_aggregate.csv`
- `window_summary_by_seed.csv`

## Case Study 2: Adaptive UAV Relay Coordination

Path: [`../Case Studies/Case Study 2 Relay Coordination/results`](<../Case Studies/Case Study 2 Relay Coordination/results>)

Key folders:
- `camera_ready/`: summarized case study tables and reports.
- `qos_10seed/`: latency, throughput, and QoS summaries/figures.
- `fault_stress/`: communication, dropout, and sensor fault stress summaries.

Common files:
- `case2_summary.json`
- `baselines_summary.json`
- `case3_qos_summary.json`
- `case3_qos_table.csv`
- fault degradation CSVs and timeline figures.

## Case Study 3: Lightweight Fault Study Simulator

Path: [`../Case Studies/Case Study 3 Fault Study/results`](<../Case Studies/Case Study 3 Fault Study/results>)

Key folders:
- `final_hybrid_10seed/`: final nominal, wind, sensor, and communication summaries.
- `final_ablation_5seed/`: ablation summaries for communication and sensor conditions.

Common files:
- `aggregate_summary.csv`
- `aggregate_concise_summary.csv`
- `degradation_bar.png`
- `recovery_bar.png`
- `figure7_fault_window_summary.csv`
- `results_option_sweep_summary.csv`
