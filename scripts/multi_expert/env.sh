#!/bin/bash
# Shared settings + helpers for the multi-expert DAgger reproduction stages. Source it:
#   source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# Runs inside the Docker image (paths below are the container's). Override any variable by exporting
# it first. SUFFIX=_x writes every NEW dataset / run / eval under a suffixed name (smoke tests), so
# the original outputs are never touched.
# (no `set -u`: ROS's setup.bash reads unset variables)

MX=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)          # scripts/multi_expert
SCRIPTS=$(dirname "$MX")                                    # scripts/ (shared runners)
REPO=$(dirname "$SCRIPTS")
B=$REPO/src/stack_bc
D=${D:-$HOME/data/stack_bc}                                 # raw datasets
C=${C:-$HOME/.cache/stack_bc}                               # LZ4-decoded training copies
O=${O:-$HOME/data/outputs}                                  # training runs
EV=${EV:-$HOME/data/eval}                                   # evaluations
DP_ROOT=${DP_ROOT:-$HOME/diffusion_policy}
RD_PY=${RD_PY:-$HOME/miniforge3/envs/robodiff/bin/python}   # robodiff env (training, decoding)
SUFFIX=${SUFFIX:-}
export EVAL_DIR=$EV STOMP_DATASET=${STOMP_DATASET:-$D/clutter_200_stomp.zarr} \
       LAZY_DATASET=${LAZY_DATASET:-$D/clutter_200_lazyprmstar.zarr}
export PYTHONPATH=$SCRIPTS:$MX/lib${PYTHONPATH:+:$PYTHONPATH}   # dagger_gate, paired_pool_check, ...

# Station demo flags shared by the v2 demos and the fast expert (README of main, step 1).
STATION_FLAGS="--transit ompl --wrist-images --front-images --uniform-cubes --exec interp --order nearest_marker --no-dwell"

log()  { echo "[$(date -u +%H:%M:%S)] $*"; }
die()  { echo "ERROR: $*" >&2; exit 1; }
need() { [ -e "$1" ] || die "missing input: $1${2:+ ($2)}"; }

ros_env() {   # sim side: ROS + workspace + MuJoCo venv
    source /opt/ros/jazzy/setup.bash
    [ -f /opt/deps_ws/install/setup.bash ] && source /opt/deps_ws/install/setup.bash
    source "$HOME/ros2_ws/install/setup.bash" || die "build the workspace first (colcon build)"
    source "$HOME/venvs/ros-jazzy/bin/activate"
}

# ckpt RUN EPOCH -> path of RUN's checkpoint for that epoch (epoch=0599.ckpt or epoch=0050-val_loss=...ckpt)
ckpt() {
    local f
    f=$(ls "$O/$1/checkpoints/epoch=$(printf %04d "$2")"*.ckpt 2>/dev/null | grep -v merged | head -1)
    [ -n "$f" ] && echo "$f"
}

# n_episodes ZARR -> number of recorded episodes (0 if missing)
n_episodes() {
    [ -e "$1" ] || { echo 0; return; }
    "$RD_PY" -c "import zarr,sys; print(len(zarr.open(sys.argv[1],'r')['meta/episode_ends']))" "$1" 2>/dev/null || echo 0
}

# decode SRC DST: LZ4 training copy of a raw dataset (skipped if DST exists)
decode() {
    if [ -e "$2" ]; then log "decode: $2 exists, skipping"; return; fi
    need "$1"
    log "decode: $1 -> $2"
    "$RD_PY" "$B/scripts/decode_images.py" "$1" "$2" || die "decode failed: $1"
}

# train RUN_DIR CONFIG [hydra overrides...]: diffusion_policy train.py (resumes from latest.ckpt)
train() {
    local run=$1 cfg=$2; shift 2
    log "train: $cfg -> $run"
    (cd "$DP_ROOT" && PYTHONPATH=$B/dp "$RD_PY" train.py --config-dir="$B/dp/config" --config-name="$cfg" \
        "$@" hydra.run.dir="$run") || die "training failed: $run"
}

# evaluated DIR -> true if a finished eval (run_station_val.sh) is in DIR
evaluated() { grep -q -E "^success" "$1/eval.log" 2>/dev/null; }

# gate_check DIR: DIR/gate.txt = the DAgger gate replayed over DIR/rollouts.zarr ("gate-clean" =
# succeeded without the gate ever firing; read by continual_table.py). Needs the ROS side.
gate_check() {
    (ros_env && cd ~ && python3 "$SCRIPTS/dagger_gate.py" check "$1/rollouts.zarr" \
        --config "$SCRIPTS/gate_config.json" > "$1/gate.txt" 2>&1) || log "gate check failed, see $1/gate.txt"
}

# Reference checkpoints from the base pipeline (README of main, steps 3-4)
V2_RUN=expert_300_station_v2_rel
BASE_RUN=expert_300_station_v2_rel_dagger2          # Base = DAgger iteration 2, epoch 35
V2_DEMOS=$D/expert_300_station_v2.zarr              # station demos + val layouts
