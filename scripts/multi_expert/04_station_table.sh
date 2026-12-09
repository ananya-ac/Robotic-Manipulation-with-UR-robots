#!/bin/bash
# Stage 4: station comparison table (no sim). Success, gate-clean count, mean time, and an exact
# two-sided sign test against the reference on the paired val layouts (continual_table.py; its
# "forgetting" column is simply success minus the reference's here).
# Reference = v2_rel epoch 599 (the policy every DAgger variant starts from); DAgger iteration 1
# (single nominal expert, same recipe) is the like-for-like single-expert DAgger row.
# Eval folders of missing rows are skipped with a note.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
rows=()
add() {   # add LABEL DIR
    if evaluated "$2"; then rows+=("$1:station:$2"); else log "table: no finished eval in $2 ($1), skipped"; fi
}
add v2_rel              "$EV/val_v2_rel_epoch0599"
add DAgger-iter1        "$EV/val_dagger1_epoch0050"
add Mixed-expert-BC     "$EV/val_multiexpert${SUFFIX}_epoch0599"
add Nominal-DAgger      "$EV/val_mxA${SUFFIX}_epoch$(printf %04d "${EPOCH_NOMINAL:-40}")"
add Random-DAgger       "$EV/val_mxB${SUFFIX}_epoch0050"
add MinCost-DAgger      "$EV/val_mxC${SUFFIX}_epoch0050"
[ ${#rows[@]} -gt 0 ] || die "no finished station evals under $EV"
python3 "$SCRIPTS/continual_table.py" "${rows[@]}" --ref-station v2_rel | tee "$EV/multi_expert_station_table${SUFFIX}.md"
