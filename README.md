# Setup

## Quick start (Docker, recommended)

The repo includes the full environment: Ubuntu 24.04, CUDA 12.8, ROS 2 Jazzy, the MuJoCo/MoveIt stack, the `~/venvs/ros-jazzy` venv, the `robodiff` conda env and `diffusion_policy` at its pinned commit. Vendor packages from `dependencies.repos` are built into the image at `/opt/deps_ws`, so nothing outside this clone is needed.

```bash
git clone https://github.com/ananya-ac/Robotic-Manipulation-with-UR-robots.git
cd Robotic-Manipulation-with-UR-robots
cp .env.example .env               # optional: DATA_DIR, USER_UID/GID
docker compose up -d --build       # build image + start the dev container
docker compose exec ros2 bash      # shell; then, inside:
colcon build --symlink-install     # from ~/ros2_ws, builds this repo's packages
```

Details are in [docker/README.md](docker/README.md): headless sim flags, RGB recording, the self-contained `repro` image, and Windows/WSL2 notes. Version pins are in `docker/` (`requirements-*.txt`, `apt-lock.txt`) and in `dependencies.repos`.

## Native install

For the MuJoCo simulation, `stack_bc` data collection, and Diffusion Policy training (extra apt
packages, Python venv, conda env) without Docker, follow [SETUP.md](SETUP.md). The steps below cover the base
workspace and the Gazebo bringup.

## Third-party dependencies

```bash
mkdir -p ur_ws_jazzy/src
cd ur_ws_jazzy
vcs import src < dependencies.repos
```

## D435 camera meshes

```bash
cd ur_ws_jazzy/src/ur_camera_sim/meshes
./fetch_meshes.sh
```

## Build

```bash
cd ur_ws_jazzy
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install \
  --packages-skip cartesian_controller_simulation cartesian_controller_tests
source install/setup.bash
```

## Run

```bash
ros2 launch ur_bringup_sim robot_gz.launch.py gripper:=2f85
ros2 launch ur_gripper_sim_moveit_config ur_moveit.launch.py ur_type:=ur5e gripper:=robotiq_2f85
```

## Acknowledgments

- [cambel/ur3](https://github.com/cambel/ur3) (`ros2-jazzy` branch) — UR control library, gripper gz-sim bringup, MoveIt config
- [omron-sinicx/cartesian_controllers](https://github.com/omron-sinicx/cartesian_controllers) (`ros2-jazzy` branch) — Cartesian compliance controller
- [UniversalRobots/Universal_Robots_ROS2_GZ_Simulation](https://github.com/UniversalRobots/Universal_Robots_ROS2_GZ_Simulation) — source of the `ur_simulation_gz` apt package
- [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`realsense_d435i`) — D435 wrist camera visual meshes, fetched by `fetch_meshes.sh`; license preserved at `src/ur_camera_sim/meshes/d435i/LICENSE` (Apache-2.0)
- [OpenRobotics industrial-warehouse](https://fuel.gazebosim.org/1.0/OpenRobotics/worlds/industrial-warehouse) on Gazebo Fuel — warehouse world scene
