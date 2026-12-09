# Docker environment

Ubuntu 24.04 · ROS 2 Jazzy (ros-base, headless) · CUDA 12.8 + cuDNN (devel). Everything here is
built from files in this repo.

## Layout

| File | Purpose |
|---|---|
| `docker/Dockerfile` | Multi-stage image: `base` → `deps` → `dev` (default) / `repro` |
| `docker/entrypoint.sh` | Sources ROS, the `/opt/deps_ws` underlay and the workspace overlay |
| `docker/requirements-ros.txt` | Full pip freeze of `~/venvs/ros-jazzy` (installed with `--no-deps`) |
| `docker/requirements-robodiff.txt` | Full pip freeze of the `robodiff` conda env (installed with `--no-deps`) |
| `docker/apt-lock.txt` | `dpkg` versions from the container the reported results came from, for reference |
| `compose.yaml` (repo root) | `ros2` dev service plus the `repro` profile |
| `.env.example` (repo root) | `DATA_DIR`, `USER_UID`/`USER_GID`, `IMAGE_TAG` |

Pinned: the CUDA base image (digest), the `ros-apt-source` release, the Miniforge release, Python
3.10.22 for `robodiff`, every pip package, `diffusion_policy` (commit `5ba07ac`), and the vendor
repos (`dependencies.repos` SHAs). apt packages come from the live ROS/Ubuntu repos. If a rebuild
behaves differently, compare against `apt-lock.txt`.

## Prerequisites
- **Linux:** Docker Engine + the NVIDIA Container Toolkit.
- **Windows:** Docker Desktop with the WSL2 backend and a recent NVIDIA driver. You don't need CUDA on Windows.
- **Optional:** host networking (Docker Desktop: *Settings → Resources → Network*), so ROS 2 DDS discovery can reach other machines.

## Images

| Target | How | Source code | Use |
|---|---|---|---|
| `dev` | `docker compose up -d --build` | repo bind-mounted at `~/ros2_ws/src/Robotic-Manipulation-with-UR-robots` | day-to-day work |
| `repro` | `docker compose --profile repro build repro` | copied in and built at image build time | paper reproduction, CI |

In `dev`, the colcon `build/`, `install/` and `log/` directories live in named volumes, which keeps them off the slow Windows bind mount and out of the repo. `DATA_DIR` (default `./data`, gitignored) is mounted at `~/data`. The `~/.cache` volume holds the pip, torch hub and HF caches.

```bash
docker compose up -d --build       # build + start
docker compose exec ros2 bash      # shell (repeat for more terminals)
docker compose stop                # stop (keeps container state)
docker compose down                # remove container (named volumes + DATA_DIR persist)
docker compose down -v             # also drop build/install/log/cache volumes
```

> **Existing checkouts:** if `src/ur_python_utilities/` or `src/cartesian_controllers/` still exist
> from a manual `vcs import`, delete them or add a `COLCON_IGNORE` file to each. Otherwise colcon
> builds them again on top of the `/opt/deps_ws` underlay.

## Environments in the image

| Environment | Location | Used for |
|---|---|---|
| ROS 2 Jazzy + MuJoCo sim + MoveIt (apt) | `/opt/ros/jazzy` | sim, controllers, MoveIt |
| Vendor packages (`dependencies.repos`) | `/opt/deps_ws/install` | `ur_control`, `ur_pykdl`, cartesian controllers |
| ROS/MuJoCo venv | `~/venvs/ros-jazzy` (override with `MUJOCO_VENV`) | MJCF conversion, `stack_bc` collect/evaluate |
| `robodiff` conda env (Python 3.10, torch 2.5.1+cu124) | `~/miniforge3/envs/robodiff` | training and `policy_server.py` |

```bash
# ROS side (sim, collect, evaluate)
source ~/ros2_ws/install/setup.bash && source ~/venvs/ros-jazzy/bin/activate
# Training side
conda activate robodiff
```

## Headless sim
Always launch the sim with:
```bash
ros2 launch ur_bringup_sim robot_mujoco.launch.py headless:=true rviz:=false camera_sensor:=false pointcloud:=false
```

**Recording RGB (`collect --wrist-images`).** The camera has to render, and the container has no GPU OpenGL. Mesa therefore renders on the CPU inside an in-memory X server. This can't keep up in real time, so run the sim at quarter speed. Data is stamped in sim time, so the episodes are unaffected.
```bash
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1280x1024x24" \
  ros2 launch ur_bringup_sim robot_mujoco.launch.py headless:=true rviz:=false \
  camera_sensor:=true pointcloud:=false sim_speed_factor:=0.25
python3 -m stack_bc.collect --out ~/data/stack_bc/rgb.zarr --episodes 1 --wrist-images --transit ompl
```
`stack_bc.replay` renders through OSMesa (`MUJOCO_GL=osmesa` is set in the image).

## Known issues
- `rviz2` and Gazebo are not installed. This is intentional, since the image is headless.
- At launch, `ft_filter` crashes with `No module named 'quaternion'`. This is harmless.
- **Windows checkouts:** set `git config core.fileMode false`. Otherwise the bind mount shows every script as mode-changed. `.gitattributes` forces LF for shell, Python and YAML files.

## Updating pins
After a deliberate environment change inside a working container:
```bash
~/venvs/ros-jazzy/bin/pip freeze | grep -v -E '^(pip|PyKDL)[=@ ]' > docker/requirements-ros.txt
~/miniforge3/envs/robodiff/bin/pip freeze | grep -v ' @ file://' > docker/requirements-robodiff.txt
dpkg-query -W -f '${Package}=${Version}\n' | sort > docker/apt-lock.txt
```
Rebuild with `--no-cache` and re-run a smoke eval before committing.

## Sanity checks (inside the container)
```bash
nvidia-smi                  # GPU visible
nvcc --version              # CUDA 12.8
printenv ROS_DISTRO         # jazzy
ros2 pkg list | grep -E 'stack_bc|ur_control'
```
