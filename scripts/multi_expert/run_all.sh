#!/bin/bash
# Run the whole multi-expert DAgger study in order. Every stage skips work whose outputs exist, so
# this is safe to rerun after an interruption. Stages run one after another: never two trainings
# (each holds a ~19 GB dataset in RAM) or two sims on the same ROS domain at once.
# Prerequisites: README of main, steps 1-4 (v2 demos, v2_rel, Base = DAgger iteration 2 epoch 35).
#   run_all.sh [station|clutter]   (default: both)
M=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -e
part=${1:-all}
if [ "$part" = all ] || [ "$part" = station ]; then
    bash "$M/01_collect_fast.sh"
    bash "$M/02_mixed_bc.sh"
    for v in nominal random mincost; do bash "$M/03_dagger_station.sh" $v; done
    bash "$M/04_station_table.sh"
fi
if [ "$part" = all ] || [ "$part" = clutter ]; then
    bash "$M/05_collect_clutter.sh"
    bash "$M/06_clutter_expert_analysis.sh"
    bash "$M/07_dagger_clutter.sh"
fi
echo "DONE $(date -u +%H:%M:%S)"
