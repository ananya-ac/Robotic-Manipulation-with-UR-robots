#!/bin/bash
# Stage 7: multi-expert DAgger in clutter (collection + analysis; NO training - see below).
# Init: Base (DAgger iteration 2, epoch 35). Expert pool STOMP + LazyPRM*, label shares balanced per
# stage among near-ties (--select min_cost_balanced --balance-by stage, switch margin 0.1), per-stage
# p_fail from stage 6, recovery fixes on: 1 cm descent padding, 5/10 cm back-off lift, hand back to
# the policy when no expert plans. Seeds 3000-3099, 90 s per episode (~6.6 h wall).
# All settings are the ones recorded in the reference run's zarr attributes (mx_dagger_clutter_bal2).
# Reference result: 8/100 by the DAgger success check, 0/100 by the clutter-eval criterion: Base
# topples an obstacle in every episode, 76 of 87 times before the first takeover, so only 4.3% of
# ticks get labels and 65% of those come after the disturbance. Judged unusable for fine-tuning;
# fixing it needs an obstacle-aware gate and/or another init policy (open question).
# Env: N_EPISODES (100), DAGGER_EXTRA (extra stack_bc.dagger options).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
N=${N_EPISODES:-100}
ZARR=$D/mx_dagger_clutter_bal2$SUFFIX.zarr
INIT=$(ckpt "$BASE_RUN" 35) || die "no $BASE_RUN epoch 35 checkpoint (README of main, step 4)"

if [ "$(n_episodes "$ZARR")" -ge "$N" ]; then log "collect: $ZARR has $N episodes, skipping"; else
    WORLD=dp_station_clutter_mujoco.xml bash "$SCRIPTS/run_dagger.sh" "$INIT" "$ZARR" "$N" \
        --seed 3000 --max-time 90 \
        --expert-pool nominal_stomp,nominal_lazyprmstar --select min_cost_balanced --balance-by stage \
        --switch-margin 0.1 --fail-cost 30 --p-fail "$MX/config/expert_pfail_clutter.json" \
        --descent-padding 0.01 --back-off 0.05,0.10 $DAGGER_EXTRA
fi

# outcomes, takeovers, labels per expert x stage, obstacle disturbance vs takeover timing
(ros_env && cd ~ && python3 "$MX/lib/dagger_run_analysis.py" "$ZARR") || die "analysis failed"
log "analysis: ${ZARR%.zarr}.analysis.json"
