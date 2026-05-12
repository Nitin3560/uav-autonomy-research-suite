# UAV Autonomy Research Suite

Clean public release of local research code for UAV swarm control, fault recovery, and low altitude wireless network coordination.

This repository combines three connected case studies into one organized codebase. Each case study keeps its **development code and curated results together** so the work is easy to review, reproduce, and discuss.

## Case Studies

### 1. Failure Aware Quadrotor Formation Control

Path: [`Case Studies/Case Study 1 Flight Control`](<Case Studies/Case Study 1 Flight Control>)

PyBullet and Gym PyBullet Drones simulation for multi UAV formation tracking under degraded conditions.

Highlights:
- Crazyflie style quadrotor swarm simulation.
- PID/DSLPID baseline controller.
- Fault injection for wind, sensor corruption, communication degradation, dropout, and offline agents.
- Failure aware supervisory logic for bounded recovery behavior.
- ROS 2 bridge for odometry, swarm pose, diagnostics, and RPM command topics.

### 2. Adaptive UAV Relay Coordination

Path: [`Case Studies/Case Study 2 Relay Coordination`](<Case Studies/Case Study 2 Relay Coordination>)

UAV relay and task communication simulator for low altitude wireless network experiments.

Highlights:
- Multi agent UAV task and relay environment.
- Static, greedy, fixed relay, and learning oriented coordination baselines.
- Metrics for task completion, throughput, latency, packet delivery, Age of Information, and energy.
- QoS, fault stress, and scalability evaluation scripts.

### 3. Lightweight Fault Study Simulator

Path: [`Case Studies/Case Study 3 Fault Study`](<Case Studies/Case Study 3 Fault Study>)

Lightweight simulator for fast paper style sweeps, ablations, and robustness summaries.

Highlights:
- Fast scenario runner for wind, sensor, communication, and nominal cases.
- Fault diagnosis and recovery modules.
- Aggregate summaries, concise result tables, and final comparison figures.

## Results

Curated results are stored inside each case study:

```text
Case Studies/<case study>/results/
```

For a guided index, see [`Docs/RESULTS_INDEX.md`](Docs/RESULTS_INDEX.md).

## Development History

This is a cleaned public release of research code developed locally across multiple experiment phases. The public GitHub history starts from the cleanup and release point.

See [`Docs/DEVELOPMENT_HISTORY.md`](Docs/DEVELOPMENT_HISTORY.md).

## Repository Layout

```text
Case Studies/
  Case Study 1 Flight Control/
    code/
    results/
    ROS 2 Bridge/

  Case Study 2 Relay Coordination/
    code/
    results/

  Case Study 3 Fault Study/
    code/
    results/

Docs/
  DEVELOPMENT_HISTORY.md
  RESULTS_INDEX.md

sync to github.sh
```

## Notes

The original working directory contained virtual environments, debug runs, temporary sweeps, raw outputs, thesis build artifacts, nested Git folders, and local drafting files. This repository keeps the code, configs, selected result summaries, figures, and reproducibility docs needed for review.
