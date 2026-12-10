# Learning Bimanual Handover-and-Place from Demonstrations

MSML642 (Robotics), Group 21, Fall 2026.

A simulated two-arm ALOHA robot (MuJoCo) learns a three-stage task from demonstrations:
the left arm picks up a red cube, hands it to the right arm in the middle of the table, and the right arm
places it inside a green 8 x 8 cm target zone. The zone is at a new spot in every episode, so the policy has to
read the target position from the camera image.

We compare Behavior Cloning (BC) with ACT (Action Chunking with Transformers) at chunk sizes k = 1, 20, 40, 50,
60, 80 and 100, trained on 10, 25, 50 or 100 demonstrations, with 3 seeds each: **96 trained models**, each
tested on the same 100 fixed test cases.

**Main result (100 demos, mean over 3 seeds):**

| Policy | Seen area | Unseen area | Lift | Handover |
|---|---|---|---|---|
| BC | 21% | 0% | 80% | 59% |
| ACT k = 1 | 0% | 0% | 0% | 0% |
| ACT k = 20 | 32% (seeds: 0, 0, 96) | 7% | 95% | 65% |
| ACT k = 40 | 100% | 21% | 100% | 100% |
| ACT k = 50 | 99% | 29% | 100% | 100% |
| ACT k = 60 | 100% | 17% | 100% | 100% |
| ACT k = 80 | 100% | 23% | 100% | 100% |
| ACT k = 100 | 100% | 27% | 100% | 100% |

Chunk size matters more than the amount of data: k = 80 and k = 100 already reach 100% in the seen area with 50
demos, while BC and k = 20 stay low even with 100. With only 10 demos the best average is 38% (ACT k = 100). Targets in the unseen
area work only close to its edge (83% at 0.5 cm past the edge, 2% at 2.5 cm).

## Quick start: watch a trained model

```bash
git clone https://github.com/basil2000/aloha-handover-place.git
cd aloha-handover-place
./start.sh
```

The first run sets up a Python environment in `.venv` by itself (a few minutes; it installs
[uv](https://docs.astral.sh/uv/) if needed, then PyTorch, MuJoCo and the rest of `requirements.txt`). Then a menu
asks what to run:

```
What do you want to run?
  1) Watch the scripted teacher (the "expert" that recorded the training demos)
  2) Run one of our trained models (BC or ACT)

Trained models (success rate in our test on the cluster: seen area / unseen area):
   ...
  94) ACT k=100  100 demos  seed 0   100.0% /  26.0%   <- a good one to start with
   ...
Select a model number [94]:

Which test cases? The cube always starts at the same spot; the green target zone moves.
  1) Seen area    2) Unseen area    3) Both areas    4) All 100 test cases    5) One test case by number
```

The chosen model is downloaded once from the [`checkpoints` release](https://github.com/basil2000/aloha-handover-place/releases/tag/checkpoints)
into `ckpts/`, and a 3D window opens where the arms move live (left drag rotates, right drag pans, scroll zooms).
The terminal prints each stage as it happens and the result of every case, next to the result of the same case in
our cluster test:

```
Case 1/3: test case 24, seen area, target zone center (18.5, 51.7) cm
   t =  3.8 s   stage 1: left gripper touched the cube
   t =  4.4 s   stage 2: cube lifted
   t =  6.3 s   stage 3: right gripper touched it (handover started)
   t =  6.3 s   stage 4: handover done, right arm holds the cube
   t = 10.6 s   stage 5: cube placed in the zone and released
   => SUCCESS. Cube ended 0.5 cm from the zone center (zone is 8 x 8 cm). Our cluster test of this case: success.
```

Everything is saved in `outputs/<date>_<model>/`: `log.txt` (the terminal output), `results.json` (one entry per
case) and a video per case (angled view next to the overhead camera image the model sees).

The same without the menu, e.g. for a server without a screen:

```bash
./start.sh --model act100_n100_s0 --cases seen --num 3
./start.sh --model bc_n100_s1 --cases all --no_window      # our full 100-case test, no window
./start.sh --teacher --num 2                               # watch the scripted teacher
./start.sh --help                                          # all options
```

Tested on macOS 26 (Apple Silicon, with the 3D window) and on Linux without a window (`--no_window`, on the
Zaratan cluster). On Windows, run it inside [WSL2](https://learn.microsoft.com/windows/wsl/install) (Ubuntu).
A GPU is not needed to run the models: one test case takes about 20 seconds on an M-series Mac and about 3 minutes
on a cluster CPU node. If your compute nodes have no internet, run the command once on a login node to download
the model (or download it from the release page into `ckpts/<run>/policy_best.ckpt`); it is reused after that.

## Submission info

```
Public GitHub repository:     https://github.com/basil2000/aloha-handover-place
Final commit hash or release tag: v1.0  (commit hash: see the release page)
Setup and reproduction instructions: this README ("Quick start", "Setup", "Reproducing the results")
```

## What is in this repository

```
start.sh              one command to try it: sets up the environment, then the menu in act/play.py
act/                  ACT code (from tonyzhaozh/act) with our handover-and-place task added
  play.py             menu: pick the teacher or a trained model, watch it in 3D, logs and videos to outputs/
  assets/*handover_place.xml   scenes with the green target zone
  scripted_policy.py  scripted teacher (HandoverPlacePolicy) that records the demos
  ee_sim_env.py, sim_env.py    the new task and its 5-stage success check
  record_sim_episodes.py       records demos
  imitate_episodes.py          trains and tests BC / ACT
  make_test_set.py    builds test_targets.json
  collect_results.py  results tables (CSV) and plots from all runs
  demo_video.py, live_viewer.py  videos and an interactive 3D viewer of the teacher
slurm/                the exact Slurm job arrays we ran on the Zaratan cluster
setup_mac.sh          environment setup on macOS (Apple Silicon)
setup_zaratan.sh      environment setup on a Linux cluster (CUDA)
requirements.txt      pinned package versions
test_targets.json     the 100 fixed test cases used for every model
results/
  runs/<run>/         per model: test results (JSON + TXT, one entry per test case), training curves,
                      dataset_stats.pkl (action/state normalization, needed to test a checkpoint)
  summary/            runs.csv, summary.csv, best_vs_last.csv and plots from collect_results.py
  figures/            figures from the presentation and report (made by analysis/make_figures.py;
                      demo_success.png and demo_fail.png are frames from the test videos)
analysis/make_figures.py   makes results/figures/ and prints the numbers used in the report
```

Run names are `<method>_n<demos>_s<seed>`, e.g. `act100_n50_s2` = ACT with chunk size 100, 50 demos, seed 2.
`bc` = Behavior Cloning, `act1` = ACT with chunk size 1.

## Based on ACT, and what we changed

The code in `act/` starts from [tonyzhaozh/act](https://github.com/tonyzhaozh/act) (MIT license, kept in
`act/LICENSE`), commit `742c753`. The first commit of this repository is that code **unchanged**, so

```bash
git diff $(git rev-list --max-parents=0 HEAD) HEAD -- act/
```

shows every line we changed or added. In short:

| File | Change |
|---|---|
| `assets/bimanual_viperx_ee_handover_place.xml`, `assets/bimanual_viperx_handover_place.xml` | New: copies of the cube scenes with an 8 x 8 cm green target zone (visual only); the cube starts on the left |
| `utils.py` | Cube and target sampling: seen area y in [0.45, 0.60] m, unseen area y in [0.40, 0.45] m (never in demos); 5-stage reward |
| `ee_sim_env.py`, `sim_env.py` | New task `sim_handover_place_scripted` (end-effector and joint-space versions) |
| `scripted_policy.py` | New scripted teacher `HandoverPlacePolicy`: waypoints for pick, handover and place; re-plans the place once at step 400 from the measured cube-in-gripper offset |
| `constants.py` | Task config (600 steps = 12 s at 50 Hz); data folder = `data/` in this repository |
| `record_sim_episodes.py` | `--seed` and `--start_idx` so demos can be recorded as parallel jobs; compressed images; failed demos are not saved |
| `imitate_episodes.py` | `--num_episodes N` (train on the first N demos), `--test_set` (fixed test cases), per-test-case results JSON with stage, success and final cube position, `--ckpt_name`, `--eval_limit`, `--num_videos` |
| `detr/main.py` | Runs on CUDA, Apple MPS or CPU (the original needed CUDA) |
| `make_test_set.py`, `collect_results.py`, `demo_video.py`, `live_viewer.py`, `play.py` | New scripts |

Everything outside `act/` (Slurm scripts, setup, test set, analysis, results) is ours.

## Setup

Python 3.10. Tested on macOS 26 (Apple Silicon, macOS 14 or newer is needed for the PyTorch wheels) and on
Linux with NVIDIA H100 GPUs (UMD Zaratan cluster).

```bash
git clone https://github.com/basil2000/aloha-handover-place.git
cd aloha-handover-place
bash setup_mac.sh        # on a Mac
bash setup_zaratan.sh    # on a Linux / Slurm cluster (also checks off-screen rendering)
source .venv/bin/activate
```

Both scripts use [uv](https://docs.astral.sh/uv/) to create `.venv`, install `requirements.txt` and install
`act/detr` in editable mode. Without uv:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e act/detr
```

On a machine without a display, set `export MUJOCO_GL=egl` before recording or testing.

## Reproducing the results

All commands run from the repository root with `.venv` active, except where it says `cd act`.
The scripts in `act/` use relative paths (`../data`, `../ckpts`, `../test_targets.json`), so run them from
inside `act/`.

### 1. Demonstrations

The 100 demos are not in the repository (1.9 GB). They are recorded again by the scripted teacher; demo `i`
uses random seed `1000 + i`, which fixes the cube start and the target position.

On a Slurm cluster (100 parallel jobs, 3 to 7 minutes each on a CPU node):

```bash
mkdir -p logs
sbatch -A <your_account> slurm/record_demos.slurm
```

On one machine (about 20 s per demo on an M-series Mac):

```bash
cd act
for i in $(seq 0 99); do
  python record_sim_episodes.py --task_name sim_handover_place_scripted \
      --dataset_dir ../data/sim_handover_place_scripted --num_episodes 1 --seed $((1000 + i)) --start_idx $i
done
cd ..
```

Result: `data/sim_handover_place_scripted/episode_0.hdf5 ... episode_99.hdf5`. Each file holds 600 steps of
the overhead camera image (480 x 640), the 14 joint positions and velocities, and the 14 teacher actions
(joint targets). All 100 teacher runs succeeded.

### 2. Test set

`test_targets.json` is already included. To build it again:

```bash
cd act && python make_test_set.py --out ../test_targets.json && cd ..
```

### 3. Train and test the 96 models

Each job trains one model, keeps the checkpoint with the lowest validation loss (`policy_best.ckpt`) and the
last one (`policy_last.ckpt`), then tests the best one on all 100 test cases and writes
`ckpts/<run>/result_policy_best.json`.

```bash
mkdir -p logs
sbatch -A <your_account> slurm/train.slurm        # 36 runs: BC, ACT k=1, ACT k=20 x 10/25/50/100 demos x 3 seeds
sbatch -A <your_account> slurm/chunk_sweep.slurm  # 15 runs: ACT k=40/50/60/80/100, 100 demos, 3 seeds (+ tests last checkpoint)
sbatch -A <your_account> slurm/chunk_data.slurm   # 45 runs: ACT k=40/50/60/80/100, 10/25/50 demos, 3 seeds
sbatch -A <your_account> slurm/eval_last.slurm    # tests policy_last.ckpt of the 36 runs in train.slurm (optional)
```

The task-number-to-run mapping is written at the top of each script. One run (training and testing) took 17 to 50
minutes on an H100. `chunk_data.slurm` keeps only the best checkpoint of each run.

One run without Slurm, e.g. ACT with chunk size 100, 50 demos, seed 2:

```bash
cd act
ARGS="--task_name sim_handover_place_scripted --batch_size 8 --lr 1e-5 --num_epochs 2000 --seed 2 \
      --num_episodes 50 --ckpt_dir ../ckpts/act100_n50_s2 \
      --policy_class ACT --chunk_size 100 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200"
python imitate_episodes.py $ARGS                                                  # train
python imitate_episodes.py $ARGS --eval --temporal_agg --test_set ../test_targets.json --num_videos 3   # test
```

For BC use `--policy_class CNNMLP` and drop the ACT flags and `--temporal_agg`. For ACT with k = 1 use
`--chunk_size 1` without `--temporal_agg`. Everything else is the same.

### 4. Tables and figures

```bash
cd act && python collect_results.py --ckpt_root ../ckpts --out ../results/summary && cd ..
python analysis/make_figures.py --runs ckpts      # or leave out --runs to use the results in this repository
```

To get our numbers and figures without training anything, use the included results:

```bash
cd act && python collect_results.py --ckpt_root ../results/runs --out ../results/summary && cd ..
python analysis/make_figures.py
```

Both give exactly the files in `results/summary/` and `results/figures/`.

## Experiment settings

| Setting | Value |
|---|---|
| Simulator | MuJoCo 2.3.7 + dm_control, two ViperX 6-DoF arms with grippers, 50 Hz control (20 ms steps), 600 steps per episode (12 s) |
| Observation | overhead camera image 480 x 640 + 14 joint positions |
| Action | 14 joint position targets (6 joints + gripper per arm), normalized with the training data mean and std |
| Demos | scripted teacher, 100 demos, seed `1000 + i` for demo `i`; cube start x in [-0.20, -0.05] m, y in [0.40, 0.60] m; target center x in [0.05, 0.20] m, y in [0.45, 0.60] m (seen area) |
| Data sizes | first 10, 25, 50 or 100 demos; 80/20 split by demo into training and validation (split fixed with seed 1) |
| Seeds | 0, 1, 2 (network initialization and batch order) |
| Training | 2000 epochs, batch size 8, learning rate 1e-5, AdamW, weight decay 1e-4; best checkpoint by validation loss |
| BC | `CNNMLP`: ResNet-18 image features + joint positions, MLP, one action per step, MSE loss |
| ACT | Transformer CVAE, hidden size 512, feed-forward 3200, 4 encoder / 7 decoder layers, latent size 32, KL weight 10, L1 loss; chunk sizes 1, 20, 40, 50, 60, 80, 100 |
| ACT at test time | temporal ensembling (new chunk every step, averaged with weights exp(-0.01 i)) for k >= 20; k = 1 has nothing to average |
| Test set | `test_targets.json`: cube always at (-0.125, 0.5) m; 50 targets in the seen area (5 x 10 grid) and 50 in the unseen area y in [0.40, 0.45] m (10 x 5 grid, never in the demos) |
| Success | the cube is on the table inside the 8 x 8 cm zone with both grippers released (stage 5), reached at any step of the 600-step episode. The results also record the stage at the last step (`final_stage`); for the best models the two agree (e.g. ACT k = 100: 191 vs 191 of 300) |
| Stages | 1 left gripper touches the cube, 2 cube lifted, 3 right gripper also touches it, 4 handover done (right holds it alone), 5 placed in the zone and released |
| Hardware | demos on CPU nodes, training and testing on one NVIDIA H100 per run (UMD Zaratan) |

## Model checkpoints

The best checkpoint (`policy_best.ckpt`, lowest validation loss) of all 96 models is attached to the
[`checkpoints` release](https://github.com/basil2000/aloha-handover-place/releases/tag/checkpoints),
one file per model named `<run>_policy_best.ckpt` (ACT about 336 MB, BC about 60 MB, about 29 GB in total).
`start.sh` downloads only the model you pick. To download all of them:

```bash
gh release download checkpoints -R basil2000/aloha-handover-place -p "*.ckpt" -D downloaded_ckpts
```

The 45 runs from `slurm/chunk_data.slurm` (ACT k = 40 to 100 with 10, 25 or 50 demos) were first trained without
keeping their model files. We trained them a second time with the same script, seeds and settings to keep the
checkpoints, and the second training gave exactly the same test results on every test case (same stage, same
success, same final cube position). So the results in `results/runs/` belong to the checkpoints in the release.

To test a checkpoint, e.g. ACT k = 100, 100 demos, seed 0:

```bash
RUN=act100_n100_s0
mkdir -p ckpts/$RUN
gh release download checkpoints -R basil2000/aloha-handover-place -p "${RUN}_policy_best.ckpt" -O ckpts/$RUN/policy_best.ckpt
# (or download it from the release page in a browser)
cp results/runs/$RUN/dataset_stats.pkl ckpts/$RUN/      # normalization stats saved during training
cd act
python imitate_episodes.py --task_name sim_handover_place_scripted --batch_size 8 --lr 1e-5 --num_epochs 2000 \
    --seed 0 --num_episodes 100 --ckpt_dir ../ckpts/$RUN \
    --policy_class ACT --chunk_size 100 --kl_weight 10 --hidden_dim 512 --dim_feedforward 3200 \
    --eval --temporal_agg --test_set ../test_targets.json --num_videos 3
```

This writes `ckpts/$RUN/result_policy_best.json`; compare it with `results/runs/$RUN/result_policy_best.json`.
Add `--eval_limit 4` for a quick check on the first 4 test cases (about 20 s per case on an M-series Mac).
We checked this on a Mac for `act20_n100_s2` on the first 4 test cases: the same stage and success in each case as on the cluster, and the
final cube position within 3 mm (Apple GPU and NVIDIA GPU arithmetic differ slightly).
Use the flags of that run (see step 3): for BC `--policy_class CNNMLP` without the ACT flags and without
`--temporal_agg`, for ACT k = 1 `--chunk_size 1` without `--temporal_agg`.

## References

- T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost
  Hardware.* RSS 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705),
  code: [tonyzhaozh/act](https://github.com/tonyzhaozh/act)
- MuJoCo: E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
