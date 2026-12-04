#!/bin/bash
# The 36 experiment runs: 3 methods x 4 demo counts x 3 seeds, one GPU each.
# Each task trains one model, then tests it on the fixed test set (test_targets.json).
#
# Submit from the repository root:
#   sbatch -A msml642-class slurm/train.slurm
# Short test of one run (few epochs, few test cases, separate output folder):
#   sbatch -A msml642-class --array=35 --time=00:30:00 --export=ALL,EPOCHS=20,EVAL_LIMIT=4,CKPT_ROOT=../ckpts_test slurm/train.slurm
#
# Task i -> method = i / 12, demos = (i / 3) % 4, seed = i % 3:
#   0-11 bc, 12-23 act1, 24-35 act20; e.g. task 35 = act20, 100 demos, seed 2.
# Safe to resubmit: a run whose results exist is skipped; a run with a trained model but no results is only tested.
#SBATCH --job-name=aloha_train
#SBATCH --array=0-35
# Zaratan requires a GPU type. All our runs used H100 GPUs (they start fast; the A100 queue was stuck).
# Another type can be chosen on the command line, e.g.
#   sbatch ... --partition=gpu-a100 --gres=gpu:a100:1 slurm/train.slurm    (A100, 48 SU/h)
# The 5 GB A100 slices (gpu:a100_1g.5gb) are too small for ACT training.
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR/act"
source ../.venv/bin/activate
export MUJOCO_GL=egl   # off-screen rendering on the GPU node

METHODS=(bc act1 act20)
NUM_DEMOS=(10 25 50 100)
SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
METHOD=${METHODS[$((i / 12))]}
N=${NUM_DEMOS[$(((i / 3) % 4))]}
SEED=${SEEDS[$((i % 3))]}

EPOCHS=${EPOCHS:-2000}          # ACT's setting for simulated tasks
EVAL_LIMIT=${EVAL_LIMIT:-0}     # 0 = all 100 test cases
CKPT_ROOT=${CKPT_ROOT:-../ckpts}
RUN=${METHOD}_n${N}_s${SEED}
CKPT=$CKPT_ROOT/$RUN

COMMON="--task_name sim_handover_place_scripted --batch_size 8 --lr 1e-5 --num_epochs $EPOCHS --seed $SEED --num_episodes $N --ckpt_dir $CKPT"
case $METHOD in
    bc)    POLICY="--policy_class CNNMLP"; EVAL_EXTRA="" ;;
    act1)  POLICY="--policy_class ACT --chunk_size 1 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"; EVAL_EXTRA="" ;;
    act20) POLICY="--policy_class ACT --chunk_size 20 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"; EVAL_EXTRA="--temporal_agg" ;;
esac

echo "Run $RUN (task $i): method=$METHOD demos=$N seed=$SEED epochs=$EPOCHS on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# fail loudly instead of silently training on the CPU
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0))"

if [ -f "$CKPT/result_policy_best.json" ]; then
    echo "Results already exist in $CKPT, skipping"; exit 0
fi

if [ ! -f "$CKPT/policy_best.ckpt" ]; then
    echo "=== Training $(date)"
    python -u imitate_episodes.py $COMMON $POLICY
fi

echo "=== Testing $(date)"
python -u imitate_episodes.py $COMMON $POLICY --eval $EVAL_EXTRA \
    --test_set ../test_targets.json --num_videos 3 --eval_limit $EVAL_LIMIT
echo "=== Done $(date)"
