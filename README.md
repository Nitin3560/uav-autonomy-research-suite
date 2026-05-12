# UAV Autonomy Research Suite

A UAV swarm simulation and validation system where multiple drones 
keep formation and track trajectories while the system injects faults 
like wind disturbance, sensor corruption, and communication degradation 
to test how well the swarm recovers under bad conditions.

Built as part of my MS thesis at UT Arlington on cross-layer supervisory 
control for low-altitude UAV swarm networks.

---

## Why I built it this way

I used PyBullet because I wanted something lightweight, reproducible, 
and easy to experiment with quickly for multi-UAV simulations without 
needing a full heavy robotics stack. Gym-PyBullet-Drones already had a 
solid UAV base to build on.

For the controller, I intentionally kept PID as the low-level 
stabilizing controller instead of replacing it. PID works really well 
inside its normal operating range. The actual problem starts when faults 
push the system outside that range. So instead of replacing PID with 
something fully learned or black-box, I added a supervisory layer on top 
that tries to figure out what kind of fault is happening and applies 
bounded corrections while still letting PID handle stabilization 
underneath.

---

## The hardest part

Getting the supervisory layer to help without destabilizing the 
controller itself. Early on, if the supervisor reacted too aggressively, 
it would fight the PID loop and actually make tracking worse. A lot of 
the work became figuring out how to add recovery logic gradually using 
persistence checks, bounded updates, and fault confidence instead of 
reacting instantly to every noisy signal or packet drop.

---

## What I'm most proud of

Honestly the evaluation and fault injection side. The controller logic 
is important, but building a setup where I can repeatedly inject faults, 
run multi-seed experiments, log telemetry, compare controllers, and 
actually measure recovery behavior — that made this feel like a real 
validation system instead of just a simulation demo.

30 randomized seeds. Controlled fault windows. Per-seed CSV outputs. 
Ablation support. That's the part that made the results credible.

---

## Key results

| Metric | PID Baseline | Failure-Aware | Improvement |
|--------|-------------|---------------|-------------|
| Wind-fault tracking error | baseline | — | 61.5% lower |
| Wind-fault RMSE | baseline | — | 49.8% lower |
| Recovery time under comm faults | 11.4s | 5.3s | 53.8% faster |
| Throughput (relay coordination) | ~800 bps | ~1300 bps | +62.5% |
| Delivery reliability | 76.3% | 92.4% | +16 pp |
| Packet loss | 23.7% | 7.6% | -68% |

---

## Start here

If you want to see the difference between the baseline and the 
supervisory controller, run a communication degradation or wind 
disturbance fault injection scenario during formation tracking. That's 
where it becomes obvious — you can actually see the swarm drift, 
recover, or destabilize depending on the fault and controller setup.

```bash
git clone https://github.com/Nitin3560/uav-autonomy-research-suite
cd uav-autonomy-research-suite
pip install -r requirements.txt

cd "Case Studies/Case Study 1 Flight Control/code"
python main.py --scenario wind --seeds 5
```

---

## What's in here

Three connected case studies, each with code and results together:

**Case Study 1 — Fault-Aware Formation Control**
PyBullet simulation with Crazyflie 2.x dynamics, DSLPIDControl, 
failure-aware supervisory layer, fault injection across wind, sensor, 
and communication conditions, and a ROS2 bridge for live telemetry.

**Case Study 2 — Adaptive UAV Relay Coordination**
Multi-agent UAV task and relay environment. Trained and evaluated 
CTDE-MAPPO coordination policies using RLlib for 6-UAV task allocation 
under degraded communication conditions.

**Case Study 3 — Lightweight Fault Study**
Fast scenario runner for ablations, robustness sweeps, and 
paper-ready result generation without running the full PyBullet stack.

---

## ROS2 and Docker

The simulator wraps into a ROS2 rclpy bridge node publishing swarm 
pose, odometry, actuator commands, and fault-state streams as live 
topics. The whole stack is containerized with Docker and ROS2 Jazzy 
for reproducible multi-machine experiments.

```bash
docker compose up --build
ros2 launch failure_aware_swarm_ros2 swarm_bridge.launch.py
```

---

## Fault injection

Wind disturbance, sensor corruption, communication degradation, 
communication dropout, and full agent offline — all with time-windowed 
injection and per-agent failure masks so experiments are controlled 
and repeatable.

---

## About

MS thesis research at UT Arlington, supervised by Dr. Md Salik Parwez.
Related paper submitted to IEEE Network Magazine, 2026.

nxr3560@mavs.uta.edu · nitinsinghrathore.us
