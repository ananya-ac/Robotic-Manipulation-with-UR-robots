#!/bin/bash
# Run a command next to a headless camera sim on its own ROS domain, then shut the sim down.
#   with_sim.sh WORLD DOMAIN LOG -- CMD [ARGS...]
#   e.g. with_sim.sh dp_station_mujoco.xml 9 /tmp/sim.log -- python3 -m stack_bc.collect ...
# Same sim launch as scripts/run_dagger.sh: cameras rendered on the CPU under Xvfb, 0.25x speed
# (SIM_SPEED overrides), waits for the front camera + joint states before running CMD.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
world=$1 domain=$2 simlog=$3; shift 3
[ "$1" = "--" ] && shift
[ $# -gt 0 ] || die "usage: with_sim.sh WORLD DOMAIN LOG -- CMD..."
ros_env
export ROS_DOMAIN_ID=$domain
mkdir -p "$(dirname "$simlog")"

setsid xvfb-run -a -s "-screen 0 1280x1024x24" ros2 launch ur_bringup_sim robot_mujoco.launch.py \
    world:="$world" headless:=true rviz:=false camera_sensor:=true pointcloud:=false \
    sim_speed_factor:=${SIM_SPEED:-0.25} > "$simlog" 2>&1 &
sim=$!
trap 'kill -- -$sim 2>/dev/null; pkill -f "world:=$world" 2>/dev/null' EXIT
for i in $(seq 1 60); do
    ros2 topic list 2>/dev/null | grep -q /front_camera/color/image_raw && ros2 topic echo --once /joint_states >/dev/null 2>&1 && break
    sleep 5
done
sleep 10
log "sim up ($world) on domain $ROS_DOMAIN_ID"
cd ~ && "$@"
