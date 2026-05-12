# Development History

This repository is a cleaned public release of local UAV autonomy research code. The work was developed across multiple phases before being organized into this GitHub ready structure.

## Phase 1: Multi UAV Tracking and Baseline Control

- Built Python simulation code for multi UAV trajectory tracking.
- Added configurable scenarios for nominal flight, disturbance levels, precision tracking, and formation behavior.
- Implemented PID style tracking controllers and baseline evaluation scripts.

## Phase 2: Fault Injection and Supervisory Recovery

- Added wind disturbance, sensor corruption, communication degradation, dropout, and offline agent fault models.
- Built failure aware supervisory logic above the low level controller.
- Added recovery behaviors including bounded reference adaptation, sensor filtering and repair, and communication aware consensus support.

## Phase 3: PyBullet Validation

- Integrated the control stack with PyBullet and Gym PyBullet Drones.
- Ran physics based Crazyflie style quadrotor experiments.
- Added multi seed validation and windowed summaries for pre fault, fault, and post fault intervals.

## Phase 4: UAV Relay and Low Altitude Network Coordination

- Built a UAV task and communication environment for relay coordination and low altitude wireless network experiments.
- Added static, greedy, fixed relay, and learning oriented baselines.
- Evaluated throughput, latency, delivery rate, packet loss, Age of Information, task completion, and energy.

## Phase 5: Lightweight Experiment and Ablation Pipeline

- Built a faster simulation path for paper style sweeps and ablations.
- Grouped final summaries and figures for wind, sensor, communication, nominal, and ablation studies.

## Phase 6: Public Release Cleanup

- Combined the case studies into one organized repository.
- Grouped code and curated results together.
- Added a ROS 2 bridge and Docker based ROS 2 setup for the PyBullet swarm simulator.
- Removed local only artifacts, debug outputs, temporary sweeps, and generated build files.
