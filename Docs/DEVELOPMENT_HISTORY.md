## Development History

The work was developed across multiple phases before being organized into this GitHub ready structure. It went through six distinct phases:

Phase 1 — got multi-UAV trajectory tracking working with configurable 
scenarios for nominal flight, disturbance levels, and formation behavior.

Phase 2 — added fault injection and the supervisory recovery layer. 
Wind disturbance, sensor corruption, communication degradation, dropout, 
offline agents. Built the bounded recovery logic, sensor filtering, and 
communication-aware consensus support.

Phase 3 — integrated everything with PyBullet and Gym-PyBullet-Drones 
for physics-based Crazyflie-style experiments. Added multi-seed 
validation and windowed summaries for pre-fault, fault, and post-fault 
intervals.

Phase 4 — built the UAV relay and low-altitude wireless network 
coordination environment. Static, greedy, fixed relay, and learning-
oriented baselines. Full QoS evaluation stack.

Phase 5 — built a faster simulation path for paper-style sweeps and 
ablations without running the full PyBullet stack every time.

Phase 6 — cleaned everything up for public release. Combined the case 
studies, added the ROS2 bridge and Docker setup, removed local artifacts 
and debug outputs.
