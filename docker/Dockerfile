# syntax=docker/dockerfile:1.7
# Ubuntu 24.04 + CUDA 12.8 (toolkit + cuDNN) + ROS 2 Jazzy (headless) for the stack_bc /
# Diffusion Policy workspace. Build context is the repo root (see compose.yaml).
#
# Stages:
#   base  - OS, ROS 2 + MoveIt/MuJoCo apt packages, ROS/MuJoCo venv, robodiff conda env,
#           diffusion_policy at the validated commit
#   deps  - vendor ROS packages from dependencies.repos built as an underlay in /opt/deps_ws
#   dev   - default; the repo is bind-mounted and built by the user (compose.yaml)
#   repro - self-contained: repo source copied in and built (paper reproduction / CI)
#
# Pins: the base image by digest, the ros-apt-source and Miniforge releases by version, all pip
# packages through docker/requirements-*.txt (frozen from the container the reported results came
# from). apt packages follow the ROS/Ubuntu repos; docker/apt-lock.txt records the versions that
# were installed when the results were produced.

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04@sha256:24c8e3581ea6330038b0d374920721983312627f8adbfcf390bdb4b399d280ed

FROM ${CUDA_IMAGE} AS base

ARG ROS_DISTRO=jazzy
ARG ROS_APT_SOURCE_VERSION=1.3.0
ARG MINIFORGE_VERSION=26.9.4-1
ARG ROBODIFF_PYTHON=3.10.22
ARG DIFFUSION_POLICY_COMMIT=5ba07ac6661db573af695b419a7947ecb704690f
ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    ROS_DISTRO=${ROS_DISTRO} \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Base tools + locale
RUN apt-get update && apt-get install -y --no-install-recommends \
        locales tzdata ca-certificates curl wget gnupg \
        software-properties-common \
    && locale-gen en_US en_US.UTF-8 \
    && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
    && add-apt-repository -y universe \
    && rm -rf /var/lib/apt/lists/*

# ROS 2 apt source (official ros2-apt-source package, pinned release)
RUN curl -fL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo $VERSION_CODENAME)_all.deb" \
    && dpkg -i /tmp/ros2-apt-source.deb \
    && rm /tmp/ros2-apt-source.deb

# ROS 2 Jazzy (headless) + dev tools + general utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-ros-base \
        ros-${ROS_DISTRO}-demo-nodes-cpp \
        ros-${ROS_DISTRO}-demo-nodes-py \
        ros-dev-tools \
        python3-pip python3-venv python3-dev \
        build-essential cmake git sudo \
        nano vim bash-completion openssh-client tmux \
    && rm -rf /var/lib/apt/lists/*

RUN rosdep init || true

# MuJoCo sim + MoveIt + controllers. Headless: rviz2 and the Gazebo packages (exec-only deps of
# the gz backend) are left out on purpose. GL/GLFW/Qt shared libs still arrive as link
# dependencies but are never used.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pykdl python3-matplotlib python3-scipy \
        ros-${ROS_DISTRO}-mujoco-ros2-control \
        ros-${ROS_DISTRO}-mujoco-ros2-control-plugins \
        ros-${ROS_DISTRO}-mujoco-ros2-control-msgs \
        ros-${ROS_DISTRO}-moveit-py \
        ros-${ROS_DISTRO}-moveit-planners-ompl \
        ros-${ROS_DISTRO}-moveit-planners-stomp \
        ros-${ROS_DISTRO}-pilz-industrial-motion-planner \
        ros-${ROS_DISTRO}-moveit-configs-utils \
        ros-${ROS_DISTRO}-moveit-kinematics \
        ros-${ROS_DISTRO}-moveit-ros-move-group \
        ros-${ROS_DISTRO}-moveit-simple-controller-manager \
        ros-${ROS_DISTRO}-controller-interface \
        ros-${ROS_DISTRO}-controller-manager \
        ros-${ROS_DISTRO}-controller-manager-msgs \
        ros-${ROS_DISTRO}-control-msgs \
        ros-${ROS_DISTRO}-effort-controllers \
        ros-${ROS_DISTRO}-force-torque-sensor-broadcaster \
        ros-${ROS_DISTRO}-forward-command-controller \
        ros-${ROS_DISTRO}-hardware-interface \
        ros-${ROS_DISTRO}-interactive-markers \
        ros-${ROS_DISTRO}-joint-state-broadcaster \
        ros-${ROS_DISTRO}-joint-trajectory-controller \
        ros-${ROS_DISTRO}-position-controllers \
        ros-${ROS_DISTRO}-realtime-tools \
        ros-${ROS_DISTRO}-realsense2-description \
        ros-${ROS_DISTRO}-robotiq-description \
        ros-${ROS_DISTRO}-ur-dashboard-msgs \
        ros-${ROS_DISTRO}-ur-description \
        ros-${ROS_DISTRO}-ur-msgs \
        ros-${ROS_DISTRO}-ur-moveit-config \
        ros-${ROS_DISTRO}-urdfdom-py \
        ros-${ROS_DISTRO}-xacro \
        ros-${ROS_DISTRO}-moveit-ros-perception \
        ros-${ROS_DISTRO}-vision-msgs \
    && rm -rf /var/lib/apt/lists/*

# Headless offscreen rendering for RGB data. There is no GPU OpenGL path in WSL2 containers, so
# Mesa renders on the CPU: OSMesa for MuJoCo's Python renderer (stack_bc.replay,
# MUJOCO_GL=osmesa) and an in-memory Xvfb server for mujoco_ros2_control's GLFW camera plugin.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libosmesa6 xvfb xauth \
    && rm -rf /var/lib/apt/lists/*
ENV MUJOCO_GL=osmesa

# Non-root user (Ubuntu 24.04 images ship a 'ubuntu' user with UID 1000 - remove it)
RUN if id ubuntu >/dev/null 2>&1; then userdel -r ubuntu; fi \
    && groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /home/${USERNAME}/ros2_ws/src /home/${USERNAME}/ros2_ws/build \
                /home/${USERNAME}/ros2_ws/install /home/${USERNAME}/ros2_ws/log \
                /home/${USERNAME}/.cache /home/${USERNAME}/data /opt/deps_ws/src \
    && chown -R ${USERNAME}:${USERNAME} /home/${USERNAME} /opt/deps_ws

USER ${USERNAME}
RUN rosdep update --rosdistro ${ROS_DISTRO}

# ROS/MuJoCo venv. The path ~/venvs/ros-jazzy is the default MUJOCO_VENV in
# robot_mujoco.launch.py and stack_bc/scene.py.
COPY --chown=${USERNAME}:${USERNAME} docker/requirements-ros.txt /tmp/requirements-ros.txt
RUN python3 -m venv /home/${USERNAME}/venvs/ros-jazzy \
    && /home/${USERNAME}/venvs/ros-jazzy/bin/python3 -m pip install --no-cache-dir --no-deps \
        -r /tmp/requirements-ros.txt \
    && cp /usr/lib/python3/dist-packages/PyKDL.cpython-312-x86_64-linux-gnu.so \
        /home/${USERNAME}/venvs/ros-jazzy/lib/python3.12/site-packages/

# Miniforge + robodiff env for Diffusion Policy training / policy_server.py.
# The requirements file is a complete freeze, so it is installed with --no-deps.
COPY --chown=${USERNAME}:${USERNAME} docker/requirements-robodiff.txt /tmp/requirements-robodiff.txt
RUN curl -fsSL -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
    && bash /tmp/miniforge.sh -b -p /home/${USERNAME}/miniforge3 \
    && rm /tmp/miniforge.sh \
    && /home/${USERNAME}/miniforge3/bin/conda create -y -n robodiff python=${ROBODIFF_PYTHON} \
    && /home/${USERNAME}/miniforge3/bin/conda clean -afy \
    && /home/${USERNAME}/miniforge3/envs/robodiff/bin/pip install --no-cache-dir --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        -r /tmp/requirements-robodiff.txt \
    && /home/${USERNAME}/miniforge3/bin/conda init bash \
    && echo 'conda deactivate 2>/dev/null || true' >> /home/${USERNAME}/.bashrc

# diffusion_policy at the validated commit (policy_server.py defaults to ~/diffusion_policy)
RUN git clone https://github.com/real-stanford/diffusion_policy.git /home/${USERNAME}/diffusion_policy \
    && git -C /home/${USERNAME}/diffusion_policy checkout ${DIFFUSION_POLICY_COMMIT}

# ---------------------------------------------------------------------------------------------
FROM base AS deps

# Vendor packages (ur_python_utilities, cartesian_controllers) at the SHAs pinned in
# dependencies.repos, built once as an underlay so the repo workspace only builds its own code.
COPY --chown=ros:ros dependencies.repos /opt/deps_ws/dependencies.repos
RUN cd /opt/deps_ws \
    && vcs import --input dependencies.repos src \
    && . /opt/ros/${ROS_DISTRO}/setup.sh \
    && colcon build --packages-skip cartesian_controller_simulation cartesian_controller_tests \
    && rm -rf build log

RUN echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >> /home/ros/.bashrc \
    && echo 'source /opt/deps_ws/install/setup.bash' >> /home/ros/.bashrc \
    && echo '[ -f ~/ros2_ws/install/setup.bash ] && source ~/ros2_ws/install/setup.bash' >> /home/ros/.bashrc \
    && echo 'source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash 2>/dev/null || true' >> /home/ros/.bashrc

COPY --chmod=755 docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
WORKDIR /home/ros/ros2_ws

# ---------------------------------------------------------------------------------------------
FROM deps AS repro

ARG REPO_DIR=/home/ros/ros2_ws/src/Robotic-Manipulation-with-UR-robots
COPY --chown=ros:ros . ${REPO_DIR}
RUN . /opt/ros/${ROS_DISTRO}/setup.sh \
    && . /opt/deps_ws/install/setup.sh \
    && cd /home/ros/ros2_ws \
    && colcon build --symlink-install
CMD ["bash"]

# ---------------------------------------------------------------------------------------------
# Default target: dev. The repo is bind-mounted (compose.yaml) and built inside the container.
FROM deps AS dev
CMD ["sleep", "infinity"]
