#!/bin/bash
# Stage 3: max-expert DAgger on the station, one variant per call:
#   03_dagger_station.sh nominal|random|mincost
# Every variant starts from the same policy (v2_rel epoch 599) on the same layouts (seeds 2100-2199),
# uses the same expert pool (nominal + fast, so all go through the same scoring path), and differs
# only in which expert labels a takeover:
#   nominal  Nominal-DAgger  --select fixed:nominal   files mx_dagger_A / _mxA / val_mxA_*   ref 26/30 (epoch 40)
#   random   Random-DAgger   --select random          files mx_dagger_B / _mxB / val_mxB_*   ref 21/30 (epoch 50)
#   mincost  MinCost-DAgger  --select min_cost        files mx_dagger_C / _mxC / val_mxC_*   ref 24/30 (epoch 50)
# Then decode -> fine-tune with DAgger iteration 1's recipe (51 epochs, extra_repeat 10, every 5th ckpt)
# -> eval on the 30 val layouts. Nominal-DAgger is evaluated at epoch 40 like the reference (its run was
# interrupted at 45); EPOCH=50 evaluates it like the others.
# Env: N_EPISODES (100), DAGGER_EXTRA (extra stack_bc.dagger options, e.g. "--force-takeover-at 6"),
#      UNTIL=collect|decode|train to stop after that step (smoke tests).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
case "$1" in
    nominal) L=A; SELECT=fixed:nominal; NAME=Nominal-DAgger; EPOCH=${EPOCH:-40} ;;
    random)  L=B; SELECT=random;        NAME=Random-DAgger;  EPOCH=${EPOCH:-50} ;;
    mincost) L=C; SELECT=min_cost;      NAME=MinCost-DAgger; EPOCH=${EPOCH:-50} ;;
    *) die "usage: 03_dagger_station.sh nominal|random|mincost" ;;
esac
N=${N_EPISODES:-100}
ZARR=$D/mx_dagger_$L$SUFFIX.zarr
LZ4=$C/mx_dagger_$L${SUFFIX}_lz4.zarr
RUN=$O/expert_300_station_v2_rel_mx$L$SUFFIX
OUT=$EV/val_mx$L${SUFFIX}_epoch$(printf %04d "$EPOCH")
INIT=$(ckpt "$V2_RUN" 599) || die "no $V2_RUN epoch 599 checkpoint (README of main, step 3)"

# 1. collect (station sim + policy server + stack_bc.dagger; reruns on the same zarr resume)
if [ "$(n_episodes "$ZARR")" -ge "$N" ]; then log "collect: $ZARR has $N episodes, skipping"; else
    bash "$SCRIPTS/run_dagger.sh" "$INIT" "$ZARR" "$N" --seed 2100 --max-time 90 \
        --expert-pool nominal,fast --select "$SELECT" --p-fail "$MX/config/expert_pfail.json" $DAGGER_EXTRA
fi
[ "$UNTIL" = collect ] && exit 0

# 2. decode, 3. fine-tune from v2_rel epoch 599 (frozen normalizer; DAgger ticks oversampled 10x)
decode "$ZARR" "$LZ4"
[ "$UNTIL" = decode ] && exit 0
if [ -n "$(ckpt "${RUN#$O/}" "$EPOCH")" ]; then log "train: $RUN has epoch $EPOCH, skipping"; else
    train "$RUN" train_stack_station_dagger.yaml \
        "task.dataset.extra_zarr_paths=[$LZ4]" task.dataset.extra_repeat=10 \
        training.num_epochs=${NUM_EPOCHS:-51} training.checkpoint_every=5 \
        checkpoint.topk.monitor_key=epoch checkpoint.topk.mode=max checkpoint.topk.k=11 \
        "training.init_ckpt=\"$INIT\""
fi
[ "$UNTIL" = train ] && exit 0

# 4. evaluate on the same 30 val layouts as v2_rel and DAgger iteration 1
if evaluated "$OUT"; then log "eval: $OUT done, skipping"; else
    CK=$(ckpt "${RUN#$O/}" "$EPOCH") || die "no epoch $EPOCH checkpoint in $RUN"
    bash "$SCRIPTS/run_station_val.sh" "$CK" "$OUT" "$V2_DEMOS" "$NAME, epoch $EPOCH" --exec interp
    gate_check "$OUT"
fi
tail -1 "$OUT/eval.log"
