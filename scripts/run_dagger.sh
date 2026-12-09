#!/bin/bash
# One DAgger collection iteration: station sim on its own ROS domain + policy server + stack_bc.dagger.
#   run_dagger.sh CKPT OUT_ZARR N_EPISODES [dagger options, e.g. --seed 1000 --max-time 90]
# Gate thresholds: scripts/gate_config.json (dagger_gate.py calibrate) unless GATE_CONFIG is set.
# Logs next to OUT_ZARR: <out>.{sim,server,dagger}.log. Policy server options via env SERVER_ARGS.
# World via env WORLD (default dp_station_mujoco.xml; clutter: WORLD=dp_station_clutter_mujoco.xml),
# sim speed via env SIM_SPEED (default 0.25).
# Afterwards: decode to LZ4 (decode_images.py) before training on it (train_stack_station_dagger.yaml).
# (no `set -u`: ROS's setup.bash reads unset variables)
ckpt=$1 out=$2 n=$3; shift 3
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this scripts/ dir (helpers + gate_config.json)
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../src/stack_bc" && pwd)
GATE_CONFIG=${GATE_CONFIG:-$E/gate_config.json}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID_DAGGER:-8}
log=${out%.zarr}
mkdir -p "$(dirname "$out")"
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash && source ~/venvs/ros-jazzy/bin/activate

setsid xvfb-run -a -s "-screen 0 1280x1024x24" ros2 launch ur_bringup_sim robot_mujoco.launch.py \
    world:=${WORLD:-dp_station_mujoco.xml} headless:=true rviz:=false camera_sensor:=true pointcloud:=false \
    sim_speed_factor:=${SIM_SPEED:-0.25} > $log.sim.log 2>&1 &
sim=$!
(source ~/miniforge3/etc/profile.d/conda.sh && conda activate robodiff && \
 exec ~/miniforge3/envs/robodiff/bin/python $SRC/scripts/policy_server.py --ckpt "$ckpt" $SERVER_ARGS) > $log.server.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; kill -- -$sim 2>/dev/null; pkill -f "world:=${WORLD:-dp_station_mujoco.xml}" 2>/dev/null' EXIT
for i in $(seq 1 60); do
    ros2 topic list 2>/dev/null | grep -q /front_camera/color/image_raw && ros2 topic echo --once /joint_states >/dev/null 2>&1 && break
    sleep 5
done
for i in $(seq 1 120); do
    grep -q "ready" $log.server.log && break
    if ! kill -0 $server 2>/dev/null; then echo "policy server died:"; tail -5 $log.server.log; exit 1; fi
    sleep 2
done
sleep 10
echo "sim up on domain $ROS_DOMAIN_ID; server: $(grep ready $log.server.log)"
cd ~
python3 -m stack_bc.dagger --out "$out" --episodes $n --gate-config "$GATE_CONFIG" "$@" 2>&1 \
    | grep --line-buffered -v -E "^\[(INFO|WARN)|moveit|Unknown tag" | tee $log.dagger.log
echo "DONE $(date -u +%H:%M:%S)"
