#!/bin/bash
# Closed-loop eval of one checkpoint on the whole validation split (the 30 episodes held out by
# get_val_mask(seed=42, ratio=0.1) - none of them were trained on), on a second station-world sim
# isolated on its own ROS domain (like run_station_final.sh), then one video per rollout.
# Usage: run_station_val.sh CKPT OUT_DIR DATASET "LABEL" [evaluate options]
#   e.g. run_station_val.sh .../epoch=0599.ckpt ~/data/eval/val_interp_epoch0599 \
#        ~/data/stack_bc/expert_300_station_interp.zarr "interp demos, epoch 599" --exec interp
# Policy server options via env SERVER_ARGS (none = paper settings).
VAL_EPISODES=${VAL_EPISODES:-"23 24 26 36 53 56 108 119 120 130 133 145 147 163 178 190 193 204 208 210 216 224 230 236 242 245 272 275 286 296"}
ckpt=$1 out=$2 dataset=$3 label=$4; shift 4
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this scripts/ dir (helpers + gate_config.json)
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID_EVAL:-7}
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash && source ~/venvs/ros-jazzy/bin/activate

mkdir -p $out
setsid xvfb-run -a -s "-screen 0 1280x1024x24" ros2 launch ur_bringup_sim robot_mujoco.launch.py \
    world:=dp_station_mujoco.xml headless:=true rviz:=false camera_sensor:=true pointcloud:=false \
    sim_speed_factor:=0.25 > $out/sim.log 2>&1 &
sim=$!
trap 'kill -- -$sim 2>/dev/null' EXIT
for i in $(seq 1 60); do
    ros2 topic list 2>/dev/null | grep -q /front_camera/color/image_raw && ros2 topic echo --once /joint_states >/dev/null 2>&1 && break
    sleep 5
done
sleep 10
echo "sim up on domain $ROS_DOMAIN_ID; $(echo $VAL_EPISODES | wc -w) episodes"

DATASET=$dataset bash $E/run_eval.sh "$ckpt" "$out" $VAL_EPISODES "$@"
(cd ~ && MUJOCO_GL=osmesa python3 $E/eval_videos.py $out/rollouts.zarr ~/.cache/stack_bc/scene_dp_station/scene.xml \
    $out/videos "$label | val set | $*" 2>&1 | grep -v -i -E "deprecat|warn" | tail -3)
echo "DONE $(date -u +%H:%M:%S)"
