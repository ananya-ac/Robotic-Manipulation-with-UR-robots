#!/bin/bash
# Stage 1: demos of the second station expert, `fast` (quick transits, 6 cm hover, fast descents).
# Same flags as the v2 (nominal) demos plus --expert fast, on v2's seeds 150-301 so that the mixed set
# of stage 2 covers the same layouts: 150 episodes (the reference run needed 152 attempts).
# Output: $D/expert_150_station_fast.zarr. Skipped once it holds 150 episodes; reruns resume.
# Wall time: ~118 s per episode at 0.25x (~5 h).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
OUT=$D/expert_150_station_fast$SUFFIX.zarr
N=${N_EPISODES:-150}

if [ "$(n_episodes "$OUT")" -ge "$N" ]; then log "stage 1: $OUT has $N episodes, skipping"; exit 0; fi
bash "$MX/with_sim.sh" dp_station_mujoco.xml ${ROS_DOMAIN_ID_COLLECT:-9} "${OUT%.zarr}.sim.log" -- \
    python3 -m stack_bc.collect --out "$OUT" --seed 150 --episodes "$N" $STATION_FLAGS --noise --expert fast
