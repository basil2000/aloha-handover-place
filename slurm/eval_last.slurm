#!/bin/bash
# Test the LAST checkpoint (policy_last.ckpt) of the 36 original models on the fixed test set.
# No training. Writes ckpts/<run>/result_policy_last.json next to result_policy_best.json.
# Submit from the repository root:
#   sbatch -A msml642-class slurm/eval_last.slurm
# Task i -> same run as task i of train.slurm (0-11 bc, 12-23 act1, 24-35 act20).
#SBATCH --job-name=eval_last
#SBATCH --array=0-35
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/evallast_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR/act"
source ../.venv/bin/activate
export MUJOCO_GL=egl

METHODS=(bc act1 act20)
NUM_DEMOS=(10 25 50 100)
SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
METHOD=${METHODS[$((i / 12))]}
N=${NUM_DEMOS[$(((i / 3) % 4))]}
SEED=${SEEDS[$((i % 3))]}
RUN=${METHOD}_n${N}_s${SEED}
CKPT=../ckpts/$RUN

COMMON="--task_name sim_handover_place_scripted --batch_size 8 --lr 1e-5 --num_epochs 2000 --seed $SEED --num_episodes $N --ckpt_dir $CKPT"
case $METHOD in
    bc)    POLICY="--policy_class CNNMLP"; EVAL_EXTRA="" ;;
    act1)  POLICY="--policy_class ACT --chunk_size 1 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"; EVAL_EXTRA="" ;;
    act20) POLICY="--policy_class ACT --chunk_size 20 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"; EVAL_EXTRA="--temporal_agg" ;;
esac

echo "Last-checkpoint test of $RUN (task $i) on $(hostname)"
if [ -f "$CKPT/result_policy_last.json" ]; then echo "Already done"; exit 0; fi
python -u imitate_episodes.py $COMMON $POLICY --eval $EVAL_EXTRA --ckpt_name policy_last.ckpt \
    --test_set ../test_targets.json --num_videos 0
echo "=== Done $(date)"
