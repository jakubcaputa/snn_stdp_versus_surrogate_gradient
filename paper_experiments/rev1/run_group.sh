#!/bin/bash
## Scheduler-independent runner for one revision group: works through
## paper_experiments/slurm/rev1/tasks/<group>.txt, PACK runs side by side on
## the visible GPU. Safe to restart or to run several copies on disjoint slices
## (every command has --skip-existing; a finished run is never repeated).
##
##   paper_experiments/rev1/run_group.sh <group> [PACK=4] [FIRST=0] [LAST=all]
##
## Call it from the repository root, inside the python environment, from an
## interactive session or from a batch script of any scheduler. FIRST/LAST are
## 0-based line numbers (LAST exclusive) - give each array task or each GPU its
## own slice, e.g. slice i of n:  FIRST=$((i*N/n)) LAST=$(((i+1)*N/n)).
##
## Data: prepared by paper_experiments/rev1/prepare_data.sh (see paper_experiments/rev1/README.md).
GROUP=${1:?group}; PACK=${2:-4}; FIRST=${3:-0}
F=paper_experiments/slurm/rev1/tasks/$GROUP.txt
[ -f "$F" ] || { echo "no task list $F (run: python paper_experiments/rev1/make_tasks.py)"; exit 1; }
mapfile -t LINES < <(grep . "$F")
LAST=${4:-${#LINES[@]}}; [ "$LAST" -gt "${#LINES[@]}" ] && LAST=${#LINES[@]}
NCPU=${SLURM_CPUS_PER_TASK:-$(nproc)}
export OMP_NUM_THREADS=$(( NCPU / PACK > 1 ? NCPU / PACK : 1 )); export MKL_NUM_THREADS=$OMP_NUM_THREADS
LOGD=paper_experiments/slurm/logs/rev1_runs; mkdir -p $LOGD
echo "[$GROUP] lines $FIRST..$((LAST-1)) of ${#LINES[@]}, PACK=$PACK, $(date) on $(hostname)"
fail=0
for (( i = FIRST; i < LAST; i += PACK )); do
    pids=(); t0=$(date +%s)
    for (( j = i; j < i + PACK && j < LAST; j++ )); do
        ${LINES[$j]} > $LOGD/${GROUP}_$j.log 2>&1 &
        pids+=($!)
    done
    k=$i
    for p in "${pids[@]}"; do
        wait $p || { echo "  FAILED line $k: see $LOGD/${GROUP}_$k.log"; fail=$(( fail + 1 )); }
        k=$(( k + 1 ))
    done
    echo "  lines $i..$(( j - 1 )) done in $(( $(date +%s) - t0 )) s"
done
echo "[$GROUP] finished $(date), $fail failed runs"
[ $fail -eq 0 ]
