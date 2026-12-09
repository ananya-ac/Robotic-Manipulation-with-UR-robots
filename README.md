# Robotic Manipulation with UR robots: Diffusion Policy cube stacking

A simulated UR5e with a Robotiq 2F-85 gripper stacks three cubes, controlled by a Diffusion Policy that sees a front camera and a wrist camera. The pipeline has three stages:
1. Train a station policy from scripted-expert demos and refine it with DAgger.
2. Adapt it to a cluttered table with LoRA and/or clearance guidance at inference time.
3. Evaluate everything closed-loop in a headless MuJoCo + ROS 2 sim.

This README covers two things: setting up the environment, and running every stage. Package details are in [SETUP.md](SETUP.md) and [src/stack_bc/dp/README.md](src/stack_bc/dp/README.md).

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

There are two Python environments, and every command below says which one it needs:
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

## 2. Reproduce the results

The pipeline runs in six steps. Steps 2 to 6 each need the output of the step before. To evaluate a published checkpoint instead, put it under `~/data/outputs/` and go straight to step 6.

| Step | Output |
|---|---|
| 1. Collect expert demos (station + clutter) | `~/data/stack_bc/*.zarr`. Each episode takes about 3 min of wall time at 0.25× sim speed, so the 300 station demos take about 15 h. |
| 2. Decode to LZ4 | `~/.cache/stack_bc/*_lz4.zarr` |
| 3. Train the station policy | `~/data/outputs/expert_300_station_v2_rel` |
| 4. DAgger, 2 iterations | `..._dagger1`, `..._dagger2`. Collection takes about 5–7 h per 100 episodes. |
| 5. Continual learning: LoRA on clutter | `clutter_lora_unet_r16`, `clutter_lora_unet_enc_r16` |
| 6. Closed-loop evaluation | `~/data/eval/<run>/` |

Steps 3–5 share one `[train]` shell, because they use the `PYTHONPATH` and `DPCFG` variables that step 3 sets.

> **Rules that matter for reproducing the numbers:**
> - Run only **one training at a time.** Each image run holds its ~19 GB LZ4 dataset in RAM.
> - Sim jobs run at `sim_speed_factor:=0.25`, because the cameras render on the CPU. The `scripts/run_*.sh` runners set this for you, and each one puts its sim on its own `ROS_DOMAIN_ID`.
> - Hydra overrides whose values contain `=` (checkpoint paths) must be quoted: `'training.init_ckpt="…/epoch=0035-….ckpt"'`.

### Step 1: Collect expert demos [sim]

Start a headless sim with cameras in one terminal, then run the collector in a second terminal. Interrupted runs resume when you re-run the same `--out`.

```bash
# terminal A: station world (use world:=dp_station_clutter_mujoco.xml for the clutter sets)
xvfb-run -a -s "-screen 0 1280x1024x24" ros2 launch ur_bringup_sim robot_mujoco.launch.py \
  world:=dp_station_mujoco.xml headless:=true rviz:=false camera_sensor:=true pointcloud:=false sim_speed_factor:=0.25

# terminal B
F="--transit ompl --wrist-images --front-images --uniform-cubes --exec interp --order nearest_marker --no-dwell"
# station demos: 300 episodes, seeds from 0, DART-style noise
python3 -m stack_bc.collect --out ~/data/stack_bc/expert_300_station_v2.zarr --episodes 300 --seed 0 $F --noise
# clutter demos (clutter world). Only layouts that both planners can solve are kept:
python3 -m stack_bc.collect --out ~/data/stack_bc/clutter_200_stomp.zarr --episodes 200 --seed 0 $F \
  --expert nominal_stomp --check-experts nominal_stomp,nominal_lazyprmstar          # training data
python3 -m stack_bc.collect --out ~/data/stack_bc/clutter_200_lazyprmstar.zarr --episodes 200 --seed 300 $F \
  --expert nominal_lazyprmstar --check-experts nominal_stomp,nominal_lazyprmstar    # validation layouts only
```

Each dataset records its settings in its zarr attributes, so you can check a reproduction against them. For example, `expert_300_station_v2` has `noise: on, order: nearest_marker, exec: interp`, and the clutter sets have `noise: off` plus their `expert` name.

### Step 2: Decode to LZ4 [train]

Training reads LZ4-compressed images held in RAM. Decode each dataset once:
```bash
python $REPO/src/stack_bc/scripts/decode_images.py ~/data/stack_bc/expert_300_station_v2.zarr ~/.cache/stack_bc/expert_300_station_v2_lz4.zarr
python $REPO/src/stack_bc/scripts/decode_images.py ~/data/stack_bc/clutter_200_stomp.zarr     ~/.cache/stack_bc/clutter_200_stomp_lz4.zarr
```

### Step 3: Train the station policy [train]

```bash
export PYTHONPATH=$REPO/src/stack_bc/dp
DPCFG="--config-dir=$REPO/src/stack_bc/dp/config"
python train.py $DPCFG --config-name=train_stack_wrist_paper.yaml task=stack_station_image \
  task.dataset.zarr_path=$HOME/.cache/stack_bc/expert_300_station_v2_lz4.zarr \
  task.dataset.relative_action=True training.num_epochs=600 \
  hydra.run.dir=$HOME/data/outputs/expert_300_station_v2_rel
```
Re-running with the same `hydra.run.dir` resumes from `latest.ckpt`. The run used for the results is `epoch=0599.ckpt`.

### Step 4: DAgger, 2 iterations [sim] then [train]

Each iteration has four parts:
1. Roll out the current policy with automatic expert takeovers.
2. Decode the rollouts.
3. Fine-tune on the demos plus all DAgger data so far.
4. Evaluate (step 6).

```bash
BASE=$HOME/data/outputs/expert_300_station_v2_rel/checkpoints/epoch=0599.ckpt
# iteration 1 [sim]: 100 episodes on fresh layouts (seeds 1000+)
bash $REPO/scripts/run_dagger.sh "$BASE" ~/data/stack_bc/dagger_iter1.zarr 100 --seed 1000 --max-time 90
# [train]
python $REPO/src/stack_bc/scripts/decode_images.py ~/data/stack_bc/dagger_iter1.zarr ~/.cache/stack_bc/dagger_iter1_lz4.zarr
python train.py $DPCFG --config-name=train_stack_station_dagger.yaml \
  "task.dataset.extra_zarr_paths=[$HOME/.cache/stack_bc/dagger_iter1_lz4.zarr]" task.dataset.extra_repeat=10 \
  "training.init_ckpt=\"$BASE\"" training.num_epochs=51 training.checkpoint_every=5 \
  checkpoint.topk.monitor_key=epoch checkpoint.topk.mode=max checkpoint.topk.k=11 \
  hydra.run.dir=$HOME/data/outputs/expert_300_station_v2_rel_dagger1

# iteration 2: collect with dagger1 epoch 50, seeds 1100+; train on both DAgger sets
D1=$(ls $HOME/data/outputs/expert_300_station_v2_rel_dagger1/checkpoints/epoch=0050-*.ckpt)
bash $REPO/scripts/run_dagger.sh "$D1" ~/data/stack_bc/dagger_iter2.zarr 100 --seed 1100 --max-time 90
python $REPO/src/stack_bc/scripts/decode_images.py ~/data/stack_bc/dagger_iter2.zarr ~/.cache/stack_bc/dagger_iter2_lz4.zarr
python train.py $DPCFG --config-name=train_stack_station_dagger.yaml \
  "task.dataset.extra_zarr_paths=[$HOME/.cache/stack_bc/dagger_iter1_lz4.zarr,$HOME/.cache/stack_bc/dagger_iter2_lz4.zarr]" \
  task.dataset.extra_repeat=7 "training.init_ckpt=\"$D1\"" training.num_epochs=36 training.checkpoint_every=5 \
  checkpoint.topk.monitor_key=epoch checkpoint.topk.mode=max checkpoint.topk.k=8 \
  hydra.run.dir=$HOME/data/outputs/expert_300_station_v2_rel_dagger2
```
The thresholds for when the expert takes over are in `scripts/gate_config.json`. The **base policy for continual learning** is DAgger iteration 2, epoch 35.

### Step 5: Continual learning on clutter (LoRA) [train]

LoRA adapters are trained on the 200 STOMP clutter demos while the base model stays frozen, including its normalizer.

```bash
DAG2=$(ls $HOME/data/outputs/expert_300_station_v2_rel_dagger2/checkpoints/epoch=0035-*.ckpt)
# LoRA-UNet (rank 16, UNet only)
python train.py $DPCFG --config-name=train_stack_station_lora.yaml "training.init_ckpt=\"$DAG2\"" \
  task.dataset.zarr_path=$HOME/.cache/stack_bc/clutter_200_stomp_lz4.zarr \
  hydra.run.dir=$HOME/data/outputs/clutter_lora_unet_r16
# LoRA-UNet+Encoder (also adapts the two ResNet-18 image encoders)
python train.py $DPCFG --config-name=train_stack_station_lora.yaml "training.init_ckpt=\"$DAG2\"" \
  task.dataset.zarr_path=$HOME/.cache/stack_bc/clutter_200_stomp_lz4.zarr \
  'lora.targets=[unet,encoder]' lora.train_norm=encoder \
  hydra.run.dir=$HOME/data/outputs/clutter_lora_unet_enc_r16
# merge epoch 50 into a plain checkpoint (writes merged_epoch=0050-....ckpt next to it)
for r in clutter_lora_unet_r16 clutter_lora_unet_enc_r16; do
  python $REPO/src/stack_bc/scripts/merge_lora.py --ckpt $(ls $HOME/data/outputs/$r/checkpoints/epoch=0050-*.ckpt)
done
```

### Step 6: Evaluate closed loop [sim]

Each runner does the whole evaluation:
1. Starts its own headless sim and the policy server (the `robodiff` env).
2. Replays the held-out layouts.
3. Writes `eval.log`, `rollouts.zarr`, `gate.txt` and one video per episode.

Policy-server options, such as guidance, go in `SERVER_ARGS`. All runs use `--exec interp`.

```bash
# clutter validation: 40 held-out layouts (20 STOMP + the same 20 indices of LazyPRM*)
bash $REPO/scripts/run_clutter_val.sh "$DAG2" ~/data/eval/cval_base "Base" --exec interp
SERVER_ARGS="--guide clearance" bash $REPO/scripts/run_clutter_val.sh "$DAG2" ~/data/eval/cval_base_guidance "Base + Guidance" --exec interp
LORA_U=$(ls $HOME/data/outputs/clutter_lora_unet_r16/checkpoints/merged_epoch=0050-*.ckpt)
LORA_UE=$(ls $HOME/data/outputs/clutter_lora_unet_enc_r16/checkpoints/merged_epoch=0050-*.ckpt)
bash $REPO/scripts/run_clutter_val.sh "$LORA_U" ~/data/eval/cval_lora_unet "LoRA-UNet" --exec interp
bash $REPO/scripts/run_clutter_val.sh "$LORA_UE" ~/data/eval/cval_lora_unet_enc "LoRA-UNet+Encoder" --exec interp
SERVER_ARGS="--guide clearance" bash $REPO/scripts/run_clutter_val.sh "$LORA_U" ~/data/eval/cval_lora_unet_guidance "LoRA-UNet + Guidance" --exec interp

# station validation: 30 held-out demo layouts (forgetting check, and steps 3-4)
bash $REPO/scripts/run_station_val.sh "$DAG2" ~/data/eval/val_dagger2 ~/data/stack_bc/expert_300_station_v2.zarr "DAgger 2 e35" --exec interp

# comparison table with paired sign tests (no sim needed)
python3 $REPO/scripts/continual_table.py Base:clutter:$HOME/data/eval/cval_base "Base + Guidance":clutter:$HOME/data/eval/cval_base_guidance \
  LoRA-UNet:clutter:$HOME/data/eval/cval_lora_unet LoRA-UNet+Encoder:clutter:$HOME/data/eval/cval_lora_unet_enc \
  "LoRA-UNet + Guidance":clutter:$HOME/data/eval/cval_lora_unet_guidance --ref-clutter Base
```

To try a run on 3 layouts first: `VAL_EPISODES="16 17 25" SETS=stomp bash $REPO/scripts/run_clutter_val.sh …`.

### Reference results

| Policy | Eval set | Success |
|---|---|---|
| Station policy (step 3, epoch 599) | station val (30) | 23/30 |
| DAgger iteration 1, epoch 50 | station val (30) | 25/30 |
| DAgger iteration 2, epoch 35 (**Base**) | station val (30) | 27/30 |
| Base | clutter val (40) | 0/40 |
| Base + Guidance | clutter val (40) | 28/40 |
| LoRA-UNet, epoch 50 | clutter val (40) / station val (30) | 22/40 / 24/30 |
| LoRA-UNet+Encoder, epoch 50 | clutter val (40) / station val (30) | 21/40 / 23/30 |
| LoRA-UNet + Guidance | clutter val (40) | 33/40 |

These numbers come from single runs. Closed-loop rollouts depend on timing (CPU rendering, inference latency), so a re-run can differ by a few episodes per layout set. Compare variants with the paired sign tests from `continual_table.py`, not by raw counts alone.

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
