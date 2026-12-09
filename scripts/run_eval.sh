#!/bin/bash
# Closed-loop eval of one checkpoint on given dataset episodes (sim must already be running).
#   [DATASET=...zarr] run_eval.sh CKPT OUT_DIR EPISODE... [evaluate options]
# Starts policy_server.py (robodiff, default 16-step DDIM, EMA weights; extra server options via env
# SERVER_ARGS, e.g. SERVER_ARGS="--warm-start 0.5"), runs stack_bc.evaluate with
# --record OUT_DIR/rollouts.zarr, then stops the server. Logs: OUT_DIR/{server,eval}.log.
# (no `set -u`: ROS's setup.bash reads unset variables)
ckpt=$1; out=$2; shift 2
mkdir -p "$out"
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../src/stack_bc" && pwd)

(source ~/miniforge3/etc/profile.d/conda.sh && conda activate robodiff && \
 exec ~/miniforge3/envs/robodiff/bin/python $SRC/scripts/policy_server.py --ckpt "$ckpt" $SERVER_ARGS) > "$out/server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null' EXIT    # never leave a server holding the port
for i in $(seq 1 120); do
    grep -q "ready" "$out/server.log" && break
    if ! kill -0 $server 2>/dev/null; then echo "policy server died:"; tail -5 "$out/server.log"; exit 1; fi
    sleep 2
done
grep "ready" "$out/server.log"

source ~/ros2_ws/install/setup.bash && source ~/venvs/ros-jazzy/bin/activate
cd ~
python3 -m stack_bc.evaluate --dataset ${DATASET:-~/data/stack_bc/expert_300_rgb.zarr} --episode "$@" \
    --record "$out/rollouts.zarr" > "$out/eval.log" 2>&1
code=$?
kill $server; wait $server 2>/dev/null
grep -E "^episode|^success|Traceback|Error" "$out/eval.log"
exit $code
