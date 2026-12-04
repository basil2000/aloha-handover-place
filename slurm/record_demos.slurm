#!/bin/bash
# Record the 100 training demonstrations: 100 parallel tasks, one demo each.
# Submit from the repository root:
#   mkdir -p logs && sbatch -A msml642-class slurm/record_demos.slurm
# Task i uses seed 1000+i and writes episode_i.hdf5, so tasks never overlap.
# On Zaratan CPU nodes one demo takes ~5 min (images are rendered in software, no GPU), vs ~21 s on the Mac.
#SBATCH --job-name=record_demos
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=logs/record_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR/act"
source ../.venv/bin/activate
export MUJOCO_GL=${MUJOCO_GL:-egl}   # off-screen rendering (checked by setup_zaratan.sh)

PER_TASK=1
python -u record_sim_episodes.py --task_name sim_handover_place_scripted \
    --dataset_dir ../data/sim_handover_place_scripted \
    --num_episodes $PER_TASK \
    --seed $((1000 + SLURM_ARRAY_TASK_ID)) \
    --start_idx $((PER_TASK * SLURM_ARRAY_TASK_ID))
