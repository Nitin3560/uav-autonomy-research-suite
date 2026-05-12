FROM ros:jazzy-ros-base

SHELL ["/bin/bash", "-lc"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions \
    python3-matplotlib \
    python3-numpy \
    python3-pandas \
    python3-pip \
    python3-tqdm \
    python3-yaml \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages \
    pybullet \
    gym-pybullet-drones

WORKDIR /workspace/failure/ros2_ws

CMD ["bash"]
