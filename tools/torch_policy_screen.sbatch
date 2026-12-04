#!/bin/bash
# STAGE-1 OFFLINE POLICY SCREEN. Retrain the policy on a FINISHED arm's trajectory pool, with
# one training-side knob changed, and score it on the real evaluation. No generation, no DAgger
# loop, no planning -- so a variant costs hours instead of the ~25 GPU-hours a full arm costs.
#
#   sbatch $A --job-name=s1_asis    tools/torch_policy_screen.sbatch w1b_froz
#   sbatch $A --job-name=s1_uniform tools/torch_policy_screen.sbatch w1b_froz ++policy_weight_avg=uniform
#   sbatch $A --job-name=s1_ema     tools/torch_policy_screen.sbatch w1b_froz ++policy_weight_avg=ema
#   sbatch $A --job-name=s1_recency tools/torch_policy_screen.sbatch w1b_froz ++planned_recency_weight=5
#
# First positional arg is the arm whose pool to train on; everything after it is passed to
# train_policy.py as Hydra overrides.
#
# WHAT THIS DOES AND DOES NOT TELL YOU. It holds the DATA fixed and varies only training, so it
# answers "is policy-side training a lever at all". It cannot reproduce a full arm, because in a
# real arm a better policy changes which tasks the next round generates. Treat a win here as a
# reason to spend a full arm, and a tie here as a reason not to.
#
# WHY n_env_evals=300 AND NOT THE ARMS' 100. The noise floor between identically-configured arms
# is 0.012, and that is almost entirely binomial sampling error on 100 episodes:
# sqrt(0.85*0.15/100) = 0.036 per round, /sqrt(10) rounds = 0.011. Several of the effects being
# screened here are plausibly smaller than 0.012, so at 100 episodes they are unresolvable BY
# CONSTRUCTION. Evaluation is forward passes only, so 300 is nearly free and cuts the floor to
# about 0.007. Numbers from this script are therefore NOT directly comparable with the arms'
# max_success_rate; compare the four variants against each other.
#
#SBATCH --job-name=s1_screen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --constraint='h200|l40s'
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

ARM="${1:?first arg must be a finished arm name under \$SCRATCH/dagger, e.g. w1b_froz}"
shift || true

: "${DINO_WM_ROOT:=$HOME/dino_wm}"
: "${DINO_WM_CKPT:=$SCRATCH/dino_wm_assets}"
: "${DINO_WM_DATA:=$SCRATCH/dino_data}"
: "${DINO_WM_RUNS:=$SCRATCH/dagger}"
: "${CONDA_ENV:=dino_wm}"

POOL="$DINO_WM_RUNS/$ARM/pool"
[ -d "$POOL" ] || { echo "MISSING pool: $POOL"; ls "$DINO_WM_RUNS/$ARM" || true; exit 1; }
OUT_DIR="$DINO_WM_RUNS/screens/${SLURM_JOB_NAME}"

echo "=== $(date) on $(hostname)"
echo "    pool     : $POOL  ($(ls "$POOL"/shard_*.pth 2>/dev/null | wc -l) shards)"
echo "    overrides: $*"
echo "    out_dir  : $OUT_DIR"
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
export WANDB_DIR="$OUT_DIR"
export WANDB_MODE="${WANDB_MODE:-offline}"

mkdir -p "$OUT_DIR" logs

# These mirror conf/dagger_wall.yaml's train_overrides exactly, so a screen trains the same way
# a round of a real arm does. Three deliberate differences, each for a reason:
#   n_env_evals=300    the noise floor, see the header
#   save_eval_video    off; the screens do not need videos and they cost wall time
#   no warm start      every variant starts from the same random init, so the only difference
#                      between them is the knob
srun python train_policy.py \
  --config-name=train_policy_wall \
  "hydra.run.dir=$OUT_DIR" \
  ++data_source=planned \
  "++planned_data_path=$POOL" \
  ++max_original_windows=0 \
  ++max_planned_windows=null \
  ++planned_max_trajectories=null \
  ++planned_selection=first \
  ++planned_only_successes=true \
  "++dataset.data_path=$DINO_WM_DATA/wall_single" \
  "++ckpt_base_path=$DINO_WM_CKPT" \
  env=wall dataset=wall encoder=dino_avg_pool policy=vqbet \
  goal_conditional=true future_conditional=true \
  seed=42 batch_size=16 epochs=150 \
  save_every=50 eval_freq=10 eval_on_env_freq=25 \
  n_env_evals=300 n_envs=10 eval_horizon=300 \
  save_eval_video=false wandb_logging=true \
  ++env_start_method=spawn \
  'eval_passes=[{name:reach_rs,type:goal,horizon:300,goal_source:random_state}]' \
  "$@"

echo "=== $(date) done. best checkpoint metric:"
cat "$OUT_DIR/checkpoints/model_best.json" 2>/dev/null || echo "(no model_best.json)"
