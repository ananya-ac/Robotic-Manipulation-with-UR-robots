# Robotic Manipulation with UR robots: multi-expert DAgger (branch `multi_expert_dagger`)

A simulated UR5e with a Robotiq 2F-85 gripper stacks three cubes. The arm is controlled by a Diffusion Policy that sees a front camera and a wrist camera.

**This branch reproduces the multi-expert DAgger study.** When the policy fails during DAgger, a scripted expert takes over and labels the corrective actions. The study asks whether it helps to have *several* experts with different styles (speed, planner) and to choose which one labels each takeover:
- by always using one expert
- by picking an expert at random
- by picking the expert with the lowest expected cost

The study covers two settings: the plain station (expert pool: `nominal` + `fast`) and a cluttered table (expert pool: STOMP + LazyPRM\* motion planners).

**The code is identical to `main`; only `scripts/` and this README differ.** You can check that with `bash scripts/multi_expert/check_branch.sh`. The continual-learning study (LoRA / guidance in clutter) is reproduced from [the `main` branch](https://github.com/ananya-ac/Robotic-Manipulation-with-UR-robots/tree/main). Package details are in [SETUP.md](SETUP.md) and [src/stack_bc/dp/README.md](src/stack_bc/dp/README.md).

## 1. Set up the environment (Docker)

**Requirements:**
- an x86-64 host with an NVIDIA GPU (8 GB or more; the results were produced on an RTX 4070)
- Docker with GPU support: on Linux, Docker Engine plus the NVIDIA Container Toolkit; on Windows, Docker Desktop with WSL2
- enough RAM to hold one decoded dataset (~19 GB) plus the data loader workers. The results were produced with 62 GB available to the container.

The image contains everything else, pinned:
- Ubuntu 24.04, CUDA 12.8 and ROS 2 Jazzy
- the MuJoCo/MoveIt stack
- the `~/venvs/ros-jazzy` venv (sim side)
- the `robodiff` conda env (training side)
- `diffusion_policy` at commit `5ba07ac`
- the vendor packages from `dependencies.repos`

```bash
git clone https://github.com/ananya-ac/Robotic-Manipulation-with-UR-robots.git
cd Robotic-Manipulation-with-UR-robots
cp .env.example .env                 # set DATA_DIR = host folder for datasets/checkpoints (default ./data)
docker compose up -d --build         # build image + start the dev container
docker compose exec ros2 bash        # open a shell (repeat for more terminals)

# inside the container, once:
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

Inside the container, the paths are:

| Path | What |
|---|---|
| `~/ros2_ws/src/Robotic-Manipulation-with-UR-robots` | this repo (bind-mounted; below: `$REPO`) |
| `~/data` | `DATA_DIR` on the host: raw datasets `~/data/stack_bc/`, runs `~/data/outputs/`, evals `~/data/eval/` |
| `~/.cache/stack_bc` | decoded (LZ4) training copies of the datasets (Docker volume) |
| `~/diffusion_policy` | upstream Diffusion Policy clone, the trainer |

There are two Python environments (the stage scripts pick the right one themselves):
```bash
export REPO=~/ros2_ws/src/Robotic-Manipulation-with-UR-robots
# [sim]   collection, evaluation, DAgger:
source ~/ros2_ws/install/setup.bash && source ~/venvs/ros-jazzy/bin/activate
# [train] training, LoRA merging:
conda activate robodiff && cd ~/diffusion_policy
```

Check the setup with `nvidia-smi`, then `ros2 pkg list | grep stack_bc`. To check the sim, launch it headless and confirm it publishes `/joint_states`:
`ros2 launch ur_bringup_sim robot_mujoco.launch.py headless:=true rviz:=false camera_sensor:=false pointcloud:=false`.
More container details, including the self-contained `repro` image and Windows notes, are in [docker/README.md](docker/README.md).

## 2. Reproduce the multi-expert DAgger study

### Prerequisites from the base pipeline
These come from [the README on `main`, section 2](https://github.com/ananya-ac/Robotic-Manipulation-with-UR-robots/blob/main/README.md#2-reproduce-the-results). They use the same code, and their commands work unchanged on this branch.

| Needed by | What | `main` README step |
|---|---|---|
| station stages 2–4 | v2 station demos `~/data/stack_bc/expert_300_station_v2.zarr` | 1 |
| station stages 2–4 | station policy `~/data/outputs/expert_300_station_v2_rel` (epoch 599): the init of every station DAgger variant | 2–3 |
| station table | DAgger iteration 1 eval `~/data/eval/val_dagger1_epoch0050`: the single-expert DAgger reference | 4 + 6 |
| clutter stage 7 | Base = DAgger iteration 2, epoch 35 (`~/data/outputs/expert_300_station_v2_rel_dagger2`) | 4 |

### Running it
Everything runs inside the container, from `scripts/multi_expert/`. Each stage script:
- loads `env.sh`, which holds the paths, the Python environments and the helpers
- starts its own sims and policy servers
- **skips work whose outputs already exist**

That makes every stage safe to rerun after an interruption, and with the reference data in place the whole study replays in seconds.

```bash
cd ~/ros2_ws/src/Robotic-Manipulation-with-UR-robots
bash scripts/multi_expert/run_all.sh                      # everything, in order (or: run_all.sh station | clutter)
bash scripts/multi_expert/03_dagger_station.sh random     # or any single stage
```

> **Rules that matter for reproducing the numbers:**
> - Run one training at a time. Each holds a ~19 GB dataset in RAM.
> - Run one sim per ROS domain. The DAgger and eval runners use domains 7–8, and the collection stages use 9.
> - Seeds, expert pools and every DAgger setting are fixed in the stage scripts. They are copied from the settings recorded in the reference datasets' zarr attributes.
>
> **Smoke tests:** set `SUFFIX=_smoke` (writes every new dataset, run and eval under suffixed names), `N_EPISODES=3`, and for stage 3 `UNTIL=collect|decode|train`.

| Stage | Script | What it does | Output (default names) |
|---|---|---|---|
| 1 | `01_collect_fast.sh` | 150 demos of the `fast` expert on v2's seeds 150–301 (~5 h) | `stack_bc/expert_150_station_fast.zarr` |
| 2 | `02_mixed_bc.sh` | Mixed-expert BC: mixes 150 nominal + 150 fast demos, trains 600 epochs, evaluates epoch 599 | `outputs/expert_300_station_multiexpert_rel`, `eval/val_multiexpert_epoch0599` |
| 3 | `03_dagger_station.sh nominal\|random\|mincost` | One DAgger variant: collect 100 episodes, fine-tune, evaluate on the 30 val layouts | `stack_bc/mx_dagger_{A,B,C}.zarr`, `outputs/…_mx{A,B,C}`, `eval/val_mx{A,B,C}_epoch00NN` |
| 4 | `04_station_table.sh` | Station table with paired sign tests against v2_rel | `eval/multi_expert_station_table.md` |
| 5 | `05_collect_clutter.sh` | 200 STOMP + 200 LazyPRM\* demos in the cluttered station (skip it if `main` step 1 made them) | `stack_bc/clutter_200_{stomp,lazyprmstar}.zarr` |
| 6 | `06_clutter_expert_analysis.sh` | Do the two clutter experts differ? Segment statistics and a paired planning check | `eval/expert_clutter_analysis.json`, `eval/paired_pool_check*.json` |
| 7 | `07_dagger_clutter.sh` | Multi-expert DAgger in clutter: collect 100 episodes and analyse them (no training) | `stack_bc/mx_dagger_clutter_bal2.zarr` + `.analysis.json` |

### Station: the two experts
- **`nominal`** is the expert behind the v2 demos.
- **`fast`** has quicker transits, a 6 cm hover instead of 10 cm, and faster descents. Its segments take about half the time, and its paths run about 20 mm from nominal's.

`config/expert_pfail.json` holds both experts' failure rates per sub-goal, taken from the collection logs. The `mincost` variant uses them to price takeovers.

**Stage 2: Mixed-expert BC.**
- **Setup:** v2_rel's exact recipe on a 50/50 mix of the two experts. `mix_datasets.py --val-like` keeps v2's 30 held-out layouts held out (13 nominal + 17 fast), so the eval replays the same layouts as v2_rel.
- **Reference:** **11/30** against v2_rel's 23/30 (sign test p = 0.008).
- **Why it fails:** at the first approach, the policy's wrist yaw falls between the two face-aligned grasps, which are 90° apart.

**Stage 3: DAgger variants.**
- **Setup:**
  - All three variants start from v2_rel epoch 599 on the same layouts (seeds 2100–2199), with the same pool and the same scoring.
  - Only the labelling expert differs.
  - Fine-tuning uses DAgger iteration 1's recipe: 51 epochs, DAgger ticks oversampled 10×, normalizer frozen.

| Variant | Who labels a takeover | Expert choices (nominal / fast) | Val success (30 layouts) |
|---|---|---|---|
| Nominal-DAgger | always `nominal` | 96 / 0 | **26/30** (epoch 40†) |
| Random-DAgger | a random expert | 40 / 45 | 21/30 |
| MinCost-DAgger | the cheapest expert (time + 30 s × p_fail) | 1 / 88 | 24/30 |
| *DAgger iteration 1 (single expert, same recipe)* | `nominal` | — | 25/30 |
| *v2_rel epoch 599 (the init)* | — | — | 23/30 |

† Nominal-DAgger's fine-tune was interrupted at epoch 45, so it is reported at epoch 40. `EPOCH=50 03_dagger_station.sh nominal` evaluates it at epoch 50 like the others.

**Conclusion:** none of the multi-expert variants beats single-expert DAgger. The differences are within noise (`04_station_table.sh` prints the paired sign tests). The variants also get different label volumes, because `fast` segments are about 40% shorter. That is a confounder.

### Clutter: the two planners
The cluttered station adds a wall and two posts. The two experts plan transits with **STOMP** and with **LazyPRM\***. Demos are kept only on layouts that both experts can plan, and are rejected if they disturb an obstacle.

**Stage 6: expert analysis.**
- **Route styles:** where an obstacle blocks the path, STOMP mostly goes over it (18% go around), while LazyPRM\* goes around in 66% of cases.
- **Failure rates:** the per-stage rates feed `config/expert_pfail_clutter.json`.
- **Paired planning check:** on 4,430 demo states, only one expert can plan in 2.1% of states. On 121 policy takeover states from the clutter evals, that happens in 0 (`CVAL_RUNS="cval_base cval_base_guidance …"` adds these, using the eval folders of `main`'s step 6). Durations tie.
- **Conclusion:** the pool behaves almost like one expert. Expert selection could only matter if the experts differed in their *recovery* behaviour.

**Stage 7: clutter DAgger.**
- **Setup:**
  - init Base, seeds 3000–3099, 90 s per episode (~6.6 h)
  - near-ties shared between the experts per stage (`--select min_cost_balanced --balance-by stage`)
  - recovery fixes: 1 cm descent padding, 5/10 cm back-off lift, hand-back to the policy when no expert plans
- **Reference:** **8/100** by the DAgger success check, **0/100** by the clutter-eval criterion. Base topples an obstacle in every episode, 76 of 87 times before the first takeover. So only 4.3% of ticks get labels (1,848), and 65% of those come after the disturbance.
- **Status:** the run was judged unusable for fine-tuning, so the stage stops after the analysis. Making it work needs an obstacle-aware gate and/or a different init policy. That is still open.

### Caveats
- **STOMP depends on run order:** a process's first STOMP plan fixes which held-cube state STOMP sees. The code works around this with `motion.warm_up_stomp`, so start new tools through the existing planners.
- **Gate checks** (`gate.txt`, the "gate-clean" counts) need the ROS side sourced. The stage scripts take care of this.
- **Run-to-run variation:** closed-loop results vary by a few episodes per 30 layouts. Compare variants with the paired sign tests, not raw counts.
- **Old labels in file names:** the files keep their original labels (`mx_dagger_A/B/C` = Nominal/Random/MinCost-DAgger), so existing results stay valid outputs of the stage scripts.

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
