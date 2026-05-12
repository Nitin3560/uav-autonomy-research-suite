# Case Study 1: Failure Aware Quadrotor Formation Control

This case study focuses on fault-tolerant multi-UAV flight control.

## What Is Inside

```text
code/          Python source, configs, controllers, fault models, metrics
results/       Curated PyBullet validation summaries
ros2_bridge/   Experimental ROS 2 bridge and Docker setup
```

## Engineering Focus

- Multi-UAV formation tracking.
- PID and DSLPID baseline control.
- Fault injection for wind, sensor, communication, dropout, and offline failures.
- Failure aware supervisory recovery.
- Physics-based PyBullet validation.

## Quick Start

```bash
cd code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.run_one \
  --config configs/scenario_failure_aware_pybullet.yaml \
  --controller failure_aware \
  --seed 1
```

## Results

Curated summaries are under:

```text
results/pybullet_validation/
```
