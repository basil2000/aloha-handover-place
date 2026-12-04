#!/bin/bash
# Extra experiment: ACT with larger chunk sizes (40, 50, 60, 80, 100), 100 demos, 3 seeds = 15 runs.
# Each task trains one model, then tests the best AND the last checkpoint on the fixed test set.
# Submit from the repository root:
#   sbatch -A msml642-class slurm/chunk_sweep.slurm
# Task i -> chunk = CHUNKS[i / 3], seed = i % 3; run folder ckpts/act<chunk>_n100_s<seed>.
# Safe to resubmit: finished steps are skipped.
#SBATCH --job-name=act_chunks
#SBATCH --array=0-14
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/chunks_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR/act"
source ../.venv/bin/activate
export MUJOCO_GL=egl

CHUNKS=(40 50 60 80 100)
i=$SLURM_ARRAY_TASK_ID
CHUNK=${CHUNKS[$((i / 3))]}
SEED=$((i % 3))
N=100
EPOCHS=${EPOCHS:-2000}
EVAL_LIMIT=${EVAL_LIMIT:-0}
CKPT_ROOT=${CKPT_ROOT:-../ckpts}
RUN=act${CHUNK}_n${N}_s${SEED}
CKPT=$CKPT_ROOT/$RUN

ARGS="--task_name sim_handover_place_scripted --batch_size 8 --lr 1e-5 --num_epochs $EPOCHS --seed $SEED --num_episodes $N --ckpt_dir $CKPT
      --policy_class ACT --chunk_size $CHUNK --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"

echo "Run $RUN (task $i): chunk=$CHUNK demos=$N seed=$SEED epochs=$EPOCHS on $(hostname)"
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('GPU', torch.cuda.get_device_name(0))"

if [ ! -f "$CKPT/policy_best.ckpt" ]; then
    echo "=== Training $(date)"
    python -u imitate_episodes.py $ARGS
fi
if [ ! -f "$CKPT/result_policy_best.json" ]; then
    echo "=== Testing best checkpoint $(date)"
    python -u imitate_episodes.py $ARGS --eval --temporal_agg --test_set ../test_targets.json --num_videos 3 --eval_limit $EVAL_LIMIT
fi
if [ ! -f "$CKPT/result_policy_last.json" ]; then
    echo "=== Testing last checkpoint $(date)"
    python -u imitate_episodes.py $ARGS --eval --temporal_agg --test_set ../test_targets.json --num_videos 0 --eval_limit $EVAL_LIMIT --ckpt_name policy_last.ckpt
fi
echo "=== Done $(date)"
