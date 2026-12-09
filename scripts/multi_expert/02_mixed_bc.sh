#!/bin/bash
# Stage 2: Mixed-expert BC. One policy trained from scratch on 300 demos from two experts:
# v2 (nominal) episodes 0-149 + the 150 fast demos of stage 1, with exactly v2_rel's recipe
# (train_stack_station_multiexpert.yaml differs from v2_rel's composed config only in zarr_path).
# --val-like orders the mix so its held-out indices are v2's held-out layouts (13 nominal + 17 fast),
# so the eval replays the same 30 layouts as v2_rel. Reference: 11/30 at epoch 599 (v2_rel 23/30).
#   decode -> mix -> train 600 epochs -> eval epoch 599 on the 30 val layouts
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
FAST=$D/expert_150_station_fast$SUFFIX.zarr
MIX=$C/expert_300_station_multiexpert${SUFFIX}_lz4.zarr
RUN=$O/expert_300_station_multiexpert_rel$SUFFIX
EPOCH=${EPOCH:-599}
OUT=$EV/val_multiexpert${SUFFIX}_epoch$(printf %04d "$EPOCH")

need "$V2_DEMOS" "v2 demos: README of main, step 1"
decode "$V2_DEMOS" "$C/expert_300_station_v2_lz4.zarr"
decode "$FAST" "$C/expert_150_station_fast${SUFFIX}_lz4.zarr"

if [ -e "$MIX" ]; then log "mix: $MIX exists, skipping"; else
    log "mix: v2 episodes 0-149 + fast -> $MIX"
    "$RD_PY" "$B/scripts/mix_datasets.py" "$MIX" \
        --src "$C/expert_300_station_v2_lz4.zarr:150" --src "$C/expert_150_station_fast${SUFFIX}_lz4.zarr" \
        --val-like "$C/expert_300_station_v2_lz4.zarr" || die "mix failed"
fi

if [ -n "$(ckpt "${RUN#$O/}" "$EPOCH")" ]; then log "train: $RUN has epoch $EPOCH, skipping"; else
    train "$RUN" train_stack_station_multiexpert.yaml task.dataset.zarr_path="$MIX" \
        ${NUM_EPOCHS:+training.num_epochs=$NUM_EPOCHS}
fi

if evaluated "$OUT"; then log "eval: $OUT done, skipping"; else
    CK=$(ckpt "${RUN#$O/}" "$EPOCH") || die "no epoch $EPOCH checkpoint in $RUN"
    bash "$SCRIPTS/run_station_val.sh" "$CK" "$OUT" "$V2_DEMOS" "Mixed-expert BC, epoch $EPOCH" --exec interp
    gate_check "$OUT"
fi
tail -1 "$OUT/eval.log"
