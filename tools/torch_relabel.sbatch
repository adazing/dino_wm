#!/bin/bash
# Backfill the PLANNER-versus-POLICY comparison on a finished (or partly finished) arm.
#
#   sbatch $A --gres=gpu:1 --job-name=w7_base_gap tools/torch_relabel.sbatch w7_base
#
# One positional arg: the arm name under $SCRATCH/dagger. Everything after it goes to
# tools/eval_policy_on_relabel.py.
#
# WHY A SCRIPT AND NOT sbatch --wrap. Two reasons, both found the hard way on 2026-12-09:
#   1. --wrap inherits no --gres, so on a GPU partition Slurm rejects the job outright
#      ("partition is not valid for this job" / "CPU job setup is not valid"). This evaluation
#      runs the policy through DINOv2 and needs a GPU.
#   2. --wrap does not activate conda or export the MuJoCo/EGL variables, so even once it is
#      scheduled it dies on import.
# Pass --gres=gpu:1 on the sbatch line; the #SBATCH default below covers a bare submission.
#
# WHAT IT MEASURES. Each round, dagger_loop rolls the policy out, picks states it failed at, and
# hands those start/goal pairs to the planner. This replays each round's saved policy against
# that round's saved pairs, so planner and policy are scored on IDENTICAL problems -- the only
# comparison between them that means anything. Horizon 25 is the planner's own budget
# (goal_H 5 x frameskip 5); horizon 300 is what the policy normally gets, 12x more.
#
# READ IT ACROSS A ROW, NOT DOWN A COLUMN. The task set comes from each arm's OWN policy
# rollouts (dagger_loop.py:225), so difficulty differs between arms. Planner vs policy within
# one arm is valid; policy-vs-policy across arms is confounded.
#
# Writes <arm>/relabel_eval.json. tools/results.py picks it up as the `gap` column.
#
#SBATCH --job-name=relabel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --constraint='h200|l40s'
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

ARM="${1:?first arg must be an arm name under \$SCRATCH/dagger, e.g. w7_base}"
shift || true

: "${DINO_WM_ROOT:=$HOME/dino_wm}"
: "${DINO_WM_CKPT:=$SCRATCH/dino_wm_assets}"
: "${DINO_WM_DATA:=$SCRATCH/dino_data}"
: "${DINO_WM_RUNS:=$SCRATCH/dagger}"
: "${CONDA_ENV:=dino_wm}"

RUN="$DINO_WM_RUNS/$ARM"
[ -d "$RUN" ] || { echo "MISSING arm: $RUN"; exit 1; }
N=$(ls -d "$RUN"/rounds/round_*/relabel_states.pth 2>/dev/null | wc -l)
echo "=== $(date) on $(hostname)"
echo "    arm    : $RUN"
echo "    rounds with saved relabel states: $N"
[ "$N" -gt 0 ] || { echo "nothing to replay (no rounds/round_*/relabel_states.pth)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

module purge
module load anaconda3 2>/dev/null || module load miniconda 2>/dev/null || true
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$DINO_WM_ROOT"

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="$MUJOCO_GL"
export HYDRA_FULL_ERROR=1
export TORCH_HOME="${TORCH_HOME:-$SCRATCH/torch_home}"
export WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p logs

srun python tools/eval_policy_on_relabel.py --run_dir "$RUN" "$@"

echo "=== $(date) done -> $RUN/relabel_eval.json"
