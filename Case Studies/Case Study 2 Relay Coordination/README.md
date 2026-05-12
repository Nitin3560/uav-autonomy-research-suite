# Case Study 2: Adaptive UAV Relay Coordination

This case study focuses on UAV task/communication coordination for low-altitude wireless networks.

## What Is Inside

```text
code/      Environment, controllers, baselines, training, evaluation, metrics
results/   Curated task/relay, QoS, and fault-stress outputs
```

## Engineering Focus

- UAV relay and task coordination.
- Static, greedy, fixed relay, and learning oriented baselines.
- Throughput, latency, delivery rate, Age of Information, task completion, and energy metrics.
- QoS evaluation and fault stress testing.

## Example Commands

```bash
cd code
python evaluation/eval_case2_summary.py
python evaluation/eval_case3_qos.py
```

Some training paths require optional RL/RLlib dependencies.
