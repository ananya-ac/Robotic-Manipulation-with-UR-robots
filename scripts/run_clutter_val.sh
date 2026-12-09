#!/bin/bash
# Closed-loop eval of one checkpoint on the clutter val set (notes/continual.md 3): the 20 episodes
# get_val_mask(200, ratio=0.1, seed=42) holds out of the STOMP clutter demos (never trained on),
# plus the same 20 indices of the LazyPRM* clutter demos (other seeds, so layouts no variant trains
# on) = 40 layouts, on a cluttered-station sim on its own ROS domain, then one video per rollout.
# Usage: run_clutter_val.sh CKPT OUT_DIR "LABEL" [evaluate options, e.g. --exec interp]
#   -> OUT_DIR/{stomp,lazy}/{eval,server}.log, rollouts.zarr, gate.txt (dagger_gate.py check), videos/
# Policy server options via env SERVER_ARGS (e.g. SERVER_ARGS="--guide clearance").
# Env: VAL_EPISODES (indices), SETS ("stomp lazy"), MAX_TIME (s sim per rollout, default 75: the
# LazyPRM* demos are ~20% longer than the station's), ROS_DOMAIN_ID_EVAL (default 8),
# STOMP_DATASET / LAZY_DATASET (the two layout sources).
VAL_EPISODES=${VAL_EPISODES:-"16 17 25 38 80 90 100 101 119 131 139 140 142 147 154 159 167 184 186 187"}
SETS=${SETS:-"stomp lazy"}
ckpt=$1 out=$2 label=$3; shift 3
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this scripts/ dir (helpers + gate_config.json)
declare -A DS=([stomp]=${STOMP_DATASET:-~/data/stack_bc/clutter_200_stomp.zarr} [lazy]=${LAZY_DATASET:-~/data/stack_bc/clutter_200_lazyprmstar.zarr})
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID_EVAL:-8}
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash && source ~/venvs/ros-jazzy/bin/activate

mkdir -p $out
setsid xvfb-run -a -s "-screen 0 1280x1024x24" ros2 launch ur_bringup_sim robot_mujoco.launch.py \
    world:=dp_station_clutter_mujoco.xml headless:=true rviz:=false camera_sensor:=true pointcloud:=false \
    sim_speed_factor:=0.25 > $out/sim.log 2>&1 &
sim=$!
trap 'kill -- -$sim 2>/dev/null; pkill -f "world:=dp_station_clutter" 2>/dev/null' EXIT
for i in $(seq 1 60); do
    ros2 topic list 2>/dev/null | grep -q /front_camera/color/image_raw && ros2 topic echo --once /joint_states >/dev/null 2>&1 && break
    sleep 5
done
sleep 10
echo "sim up on domain $ROS_DOMAIN_ID; sets: $SETS x $(echo $VAL_EPISODES | wc -w) episodes"

for s in $SETS; do
    echo "=== $s (${DS[$s]})"
    DATASET=${DS[$s]} bash $E/run_eval.sh "$ckpt" "$out/$s" $VAL_EPISODES --max-time ${MAX_TIME:-75} "$@"
    (cd ~ && python3 $E/dagger_gate.py check $out/$s/rollouts.zarr --config $E/gate_config.json > $out/$s/gate.txt 2>&1)
    tail -3 $out/$s/gate.txt
    (cd ~ && MUJOCO_GL=osmesa python3 $E/eval_videos.py $out/$s/rollouts.zarr \
        ~/.cache/stack_bc/scene_dp_station_clutter/scene.xml $out/$s/videos "$label | clutter val ($s) | $*" \
        2>&1 | grep -v -i -E "deprecat|warn" | tail -3)
done
echo "DONE $(date -u +%H:%M:%S)"
