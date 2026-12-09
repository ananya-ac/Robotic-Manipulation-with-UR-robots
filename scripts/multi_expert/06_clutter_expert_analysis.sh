#!/bin/bash
# Stage 6: do the two clutter experts actually differ? (no sim, ROS side)
#  a. expert_clutter_analysis.py - per demo segment: duration, route (over vs around an obstacle), tool
#     tilt, clearance; plus per-stage failure rates p_fail from the collection logs
#     (the source of config/expert_pfail_clutter.json).
#  b. paired_pool_check.py - both experts planned from the same recorded demo states, exactly as at a
#     DAgger takeover: how often only one of them can plan, and cost gaps when both can.
#  c. (optional) the same check on policy states from clutter evaluations: CVAL_RUNS="cval_base ..."
#     (folders under $EV made by scripts/run_clutter_val.sh, i.e. the continual-learning evals).
# Reference conclusion: one-sided feasibility in ~2% of demo states and 0 of 121 policy takeover
# states, durations tie -> the STOMP + LazyPRM* pool behaves almost like one expert.
# Outputs: $EV/expert_clutter_analysis.json, paired_pool_check.json, paired_pool_check_cval.json
# (skipped if present; FORCE=1 recomputes).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ros_env
need "$STOMP_DATASET" "stage 5"; need "$LAZY_DATASET" "stage 5"
run() {   # run OUT_JSON SCRIPT [ARGS...]
    local out=$1; shift
    if [ -e "$out" ] && [ -z "$FORCE" ]; then log "$(basename "$out") exists, skipping (FORCE=1 to redo)"; return; fi
    log "$(basename "$1") -> $out"
    (cd ~ && python3 "$MX/lib/$@" --out "$out") || die "$1 failed"
}
run "$EV/expert_clutter_analysis$SUFFIX.json" expert_clutter_analysis.py
run "$EV/paired_pool_check$SUFFIX.json"       paired_pool_check.py ${EPISODES:+--episodes $EPISODES}
if [ -n "$CVAL_RUNS" ]; then
    run "$EV/paired_pool_check_cval$SUFFIX.json" paired_pool_check.py --cval "$(echo $CVAL_RUNS | tr ' ' ,)"
fi
