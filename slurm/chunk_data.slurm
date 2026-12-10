#!/bin/bash
# Data-size experiment for the larger ACT chunk sizes: chunk 40/50/60/80/100 x 10/25/50 demos x 3 seeds = 45 runs
# (the 100-demo runs are in chunk_sweep.slurm). Each task trains one model and tests its best checkpoint.
#
# The model is trained on the GPU node's local disk. Afterwards the best checkpoint (policy_best.ckpt), the
# results, training curves and test videos are copied to ckpts/<run>/; the last checkpoint is not kept.
#
# Submit from the repository root:
#   sbatch -A msml642-class slurm/chunk_data.slurm
# Task i -> chunk = CHUNKS[i / 9], demos = NUM_DEMOS[(i / 3) % 3], seed = i % 3.
#SBATCH --job-name=chunk_data
#SBATCH --array=0-44
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/chunkdata_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR/act"
source ../.venv/bin/activate
export MUJOCO_GL=egl

CHUNKS=(40 50 60 80 100)
NUM_DEMOS=(10 25 50)
i=$SLURM_ARRAY_TASK_ID
CHUNK=${CHUNKS[$((i / 9))]}
N=${NUM_DEMOS[$(((i / 3) % 3))]}
SEED=$((i % 3))
RUN=act${CHUNK}_n${N}_s${SEED}
FINAL=${CKPT_ROOT:-../ckpts}/$RUN
LOCAL=${TMPDIR:-/tmp}/aloha_${SLURM_ARRAY_JOB_ID}_${i}/$RUN
trap 'rm -rf "${TMPDIR:-/tmp}/aloha_${SLURM_ARRAY_JOB_ID}_${i}"' EXIT

echo "Run $RUN (task $i): chunk=$CHUNK demos=$N seed=$SEED on $(hostname)"
if [ -f "$FINAL/result_policy_best.json" ]; then echo "Results already exist, skipping"; exit 0; fi
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('GPU', torch.cuda.get_device_name(0))"
df -h "${TMPDIR:-/tmp}" | tail -1

ARGS="--task_name sim_handover_place_scripted --batch_size 8 --lr 1e-5 --num_epochs 2000 --seed $SEED --num_episodes $N
      --ckpt_dir $LOCAL --policy_class ACT --chunk_size $CHUNK --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"

echo "=== Training $(date)"
python -u imitate_episodes.py $ARGS
echo "=== Testing best checkpoint $(date)"
python -u imitate_episodes.py $ARGS --eval --temporal_agg --test_set ../test_targets.json --num_videos 3

mkdir -p "$FINAL"
find "$LOCAL" -maxdepth 1 -type f ! -name '*.ckpt' -exec cp {} "$FINAL"/ \;
cp "$LOCAL/policy_best.ckpt" "$FINAL/"
echo "Copied best checkpoint and results to $FINAL: $(ls "$FINAL" | tr '\n' ' ')"
echo "=== Done $(date)"
