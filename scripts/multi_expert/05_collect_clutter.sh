#!/bin/bash
# Stage 5: demos of the two clutter experts, in the cluttered station (a wall + two posts).
#   STOMP     (nominal_stomp)        seeds 0+    -> $D/clutter_200_stomp.zarr        (reference: 200 eps / 251 attempts)
#   LazyPRM*  (nominal_lazyprmstar)  seeds 300+  -> $D/clutter_200_lazyprmstar.zarr  (reference: 200 eps / 253 attempts)
# --check-experts keeps only layouts BOTH experts can plan end to end, and demos that disturb an
# obstacle are rejected. No --noise (3 cm noise hits obstacles). Same commands as the README of main,
# step 1 - skip this stage if those datasets exist already. Reruns resume.
# Env: N_EPISODES (200), SETS ("stomp lazy").
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
N=${N_EPISODES:-200}
POOL=nominal_stomp,nominal_lazyprmstar
declare -A EXPERT=([stomp]=nominal_stomp [lazy]=nominal_lazyprmstar)
declare -A SEED=([stomp]=0 [lazy]=300)
declare -A OUT=([stomp]=$D/clutter_200_stomp$SUFFIX.zarr [lazy]=$D/clutter_200_lazyprmstar$SUFFIX.zarr)

for s in ${SETS:-stomp lazy}; do
    o=${OUT[$s]}
    if [ "$(n_episodes "$o")" -ge "$N" ]; then log "stage 5: $o has $N episodes, skipping"; continue; fi
    bash "$MX/with_sim.sh" dp_station_clutter_mujoco.xml ${ROS_DOMAIN_ID_COLLECT:-9} "${o%.zarr}.sim.log" -- \
        python3 -m stack_bc.collect --out "$o" --seed ${SEED[$s]} --episodes "$N" $STATION_FLAGS \
        --expert ${EXPERT[$s]} --check-experts $POOL || die "collection failed: $o"
done
