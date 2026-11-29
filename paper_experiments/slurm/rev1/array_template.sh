#!/bin/bash
## Template for a SLURM cluster : one array task = one slice
## of a group's task list, PACK runs side by side on one GPU. Adapt the
## #SBATCH account/partition/module lines, then e.g.
##   sbatch --array=0-9 paper_experiments/slurm/rev1/array_template.sh e2_decomp
## splits e2_decomp into 10 slices (one GPU each). Re-submitting the same
## command later only computes runs whose result file is still missing.
#SBATCH -J rev1
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --gpus=1
#SBATCH --time=24:00:00
##SBATCH -A <account>
##SBATCH --partition=<gpu partition>
#SBATCH --output=paper_experiments/slurm/logs/rev1_%x_%A_%a.out
GROUP=${1:?group}; PACK=${2:-4}
# module load CUDA/11.8 ; source venv/bin/activate      <- adapt
cd "${SLURM_SUBMIT_DIR:-.}"
N=$(grep -c . paper_experiments/slurm/rev1/tasks/$GROUP.txt)
n=${SLURM_ARRAY_TASK_COUNT:-1}; i=${SLURM_ARRAY_TASK_ID:-0}
paper_experiments/rev1/run_group.sh $GROUP $PACK $(( i * N / n )) $(( (i + 1) * N / n ))
