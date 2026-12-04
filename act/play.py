"""
Start point for trying the project: pick the scripted teacher or one of our trained models, watch the robot in a
3D window, see each stage as it happens, and find the log, results and videos in outputs/ afterwards.

Normally started by ../start.sh, which sets up the Python environment first. Direct use (from the act folder):
    macOS:  ../.venv/bin/mjpython play.py          (the 3D window needs mjpython on macOS)
    Linux:  ../.venv/bin/python play.py

Without the menu, e.g.:
    play.py --model act100_n100_s0 --cases seen --num 3
    play.py --model bc_n100_s1 --cases all --no_window --fast       # our full 100-case test, no window
    play.py --teacher --num 2
"""
import argparse
import datetime
import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings

import numpy as np

warnings.filterwarnings('ignore', category=UserWarning)  # torchvision's 'pretrained' deprecation notes

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, 'results', 'runs')
CKPTS = os.path.join(ROOT, 'ckpts')
OUTPUTS = os.path.join(ROOT, 'outputs')
TEST_SET = os.path.join(ROOT, 'test_targets.json')
RELEASE_URL = 'https://github.com/basil2000/aloha-handover-place/releases/download/checkpoints/{run}_policy_best.ckpt'
TASK = 'sim_handover_place_scripted'

METHOD_ORDER = ['bc', 'act1', 'act20', 'act40', 'act50', 'act60', 'act80', 'act100']
STAGES = {1: 'left gripper touched the cube', 2: 'cube lifted', 3: 'right gripper touched it (handover started)',
          4: 'handover done, right arm holds the cube', 5: 'cube placed in the zone and released'}
AREA = {'train_region': 'seen area', 'held_out': 'unseen area'}


# ----------------------------------------------------------------------------------------------- models and menu

def method_label(method):
    return 'BC' if method == 'bc' else f'ACT k={method[3:]}'


def catalog():
    """All runs whose checkpoint is in the GitHub release, with our cluster test results."""
    models = []
    for run in os.listdir(RESULTS):
        m = re.fullmatch(r'(bc|act\d+)_n(\d+)_s(\d)', run)
        if not m:
            continue
        method, n, seed = m.group(1), int(m.group(2)), int(m.group(3))
        if not (method in ('bc', 'act1', 'act20') or n == 100):
            continue  # these 45 models were tested on the cluster but their weights were not kept
        with open(os.path.join(RESULTS, run, 'result_policy_best.json')) as f:
            s = json.load(f)['summary']
        models.append(dict(run=run, method=method, n=n, seed=seed, seen=s['train_region']['success_rate'] * 100,
                           unseen=s['held_out']['success_rate'] * 100))
    models.sort(key=lambda d: (METHOD_ORDER.index(d['method']), d['n'], d['seed']))
    return models


def ask(prompt, default=None, valid=None):
    while True:
        text = input(f'{prompt}' + (f' [{default}]' if default is not None else '') + ': ').strip()
        if not text and default is not None:
            text = str(default)
        if valid is None or text in valid:
            return text
        print(f'  Please type one of: {", ".join(valid)}')


def ask_int(prompt, default, lo, hi):
    while True:
        text = ask(prompt, default)
        if text.isdigit() and lo <= int(text) <= hi:
            return int(text)
        print(f'  Please type a number from {lo} to {hi}')


def menu(args):
    print('\n=== Bimanual handover-and-place (MSML642 Group 21) ===\n')
    print('What do you want to run?')
    print('  1) Watch the scripted teacher (the "expert" that recorded the training demos)')
    print('  2) Run one of our trained models (BC or ACT)')
    if ask('Select', 2, ['1', '2']) == '1':
        args.teacher = True
        args.num = ask_int('How many episodes', 2, 1, 50)
        args.held_out = ask('Put the target in the unseen area? (y/n)', 'n', ['y', 'n']) == 'y'
        return args

    models = catalog()
    print('\nTrained models (success rate in our test on the cluster: seen area / unseen area):')
    last = None
    for i, d in enumerate(models, 1):
        if d['method'] != last:
            print()
            last = d['method']
        star = '   <- a good one to start with' if d['run'] == 'act100_n100_s0' else ''
        print(f'  {i:2d}) {method_label(d["method"]):10s} {d["n"]:3d} demos  seed {d["seed"]}   '
              f'{d["seen"]:5.1f}% / {d["unseen"]:5.1f}%{star}')
    print('\n  (k = chunk size: how many future actions ACT predicts at once. BC predicts one at a time.)')
    default = next(i for i, d in enumerate(models, 1) if d['run'] == 'act100_n100_s0')
    args.model = models[ask_int('\nSelect a model number', default, 1, len(models)) - 1]['run']

    print('\nWhich test cases? The cube always starts at the same spot; the green target zone moves.')
    print('  1) Seen area    (target positions like in the training demos)')
    print('  2) Unseen area  (target positions the model never saw)')
    print('  3) Both areas')
    print('  4) All 100 test cases (our full test; about 20 minutes with the window at normal speed)')
    print('  5) One test case by number (0-49 seen area, 50-99 unseen area)')
    choice = ask('Select', 1, ['1', '2', '3', '4', '5'])
    args.cases = {'1': 'seen', '2': 'unseen', '3': 'both', '4': 'all', '5': 'one'}[choice]
    if args.cases == 'one':
        args.case = ask_int('Test case number', 0, 0, 99)
    elif args.cases != 'all':
        args.num = ask_int('How many test cases', 3, 1, 50 if args.cases != 'both' else 100)
    args.no_window = ask('Show the 3D window? (y/n)', 'y', ['y', 'n']) == 'n'
    if not args.no_window:
        args.fast = ask('Play at normal speed (12 s per case)? n = as fast as possible (y/n)', 'y', ['y', 'n']) == 'n'
    args.video = ask('Save a video of each case? (y/n)', 'y', ['y', 'n']) == 'y'
    return args


# ----------------------------------------------------------------------------------------------- checkpoint

def download_checkpoint(run):
    """Downloads <run>_policy_best.ckpt from the GitHub release once; later runs reuse it."""
    d = os.path.join(CKPTS, run)
    path = os.path.join(d, 'policy_best.ckpt')
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(RESULTS, run, 'dataset_stats.pkl'), d)  # normalization stats from training
    if os.path.exists(path):
        print(f'Using the downloaded model in {os.path.relpath(path, ROOT)}')
        return d
    url = RELEASE_URL.format(run=run)
    tmp = path + '.part'
    print(f'Downloading {run} from the GitHub release ...')
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as f:
            total = int(r.headers.get('Content-Length', 0))
            done, shown = 0, -1
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total) if total else 0
                if pct != shown:  # progress goes to the terminal only, not into log.txt
                    sys.__stdout__.write(f'\r  {done / 1e6:4.0f} / {total / 1e6:.0f} MB ({pct}%)')
                    sys.__stdout__.flush()
                    shown = pct
        sys.__stdout__.write('\n')
        print(f'  saved to {os.path.relpath(path, ROOT)}')
    except Exception as e:  # e.g. missing SSL certificates in some Python builds: fall back to curl
        print(f'\n  ({type(e).__name__}: {e}; trying curl instead)')
        subprocess.run(['curl', '-L', '--fail', '-o', tmp, url], check=True)
    os.replace(tmp, path)
    return d


def parse_run(run):
    m = re.fullmatch(r'(bc|act\d+)_n(\d+)_s(\d)', run)
    return m.group(1), int(m.group(2)), int(m.group(3))


def load_policy(run, ckpt_dir):
    """Same network settings as the training runs (see slurm/train.slurm)."""
    import torch
    from imitate_episodes import make_policy, DEVICE
    method, n, seed = parse_run(run)
    if method == 'bc':
        policy_class = 'CNNMLP'
        policy_config = {'lr': 1e-5, 'lr_backbone': 1e-5, 'backbone': 'resnet18', 'num_queries': 1,
                         'camera_names': ['top']}
    else:
        policy_class = 'ACT'
        policy_config = {'lr': 1e-5, 'num_queries': int(method[3:]), 'kl_weight': 10, 'hidden_dim': 512,
                         'dim_feedforward': 3200, 'lr_backbone': 1e-5, 'backbone': 'resnet18', 'enc_layers': 4,
                         'dec_layers': 7, 'nheads': 8, 'camera_names': ['top']}
    # the network builder reads a few required flags from the command line; give it the ones it expects
    saved_argv = sys.argv
    sys.argv = [saved_argv[0], '--ckpt_dir', ckpt_dir, '--policy_class', policy_class, '--task_name', TASK,
                '--seed', str(seed), '--num_epochs', '1']
    try:
        policy = make_policy(policy_class, policy_config)
    finally:
        sys.argv = saved_argv
    policy.load_state_dict(torch.load(os.path.join(ckpt_dir, 'policy_best.ckpt'), map_location=DEVICE))
    policy.to(DEVICE)
    policy.eval()
    with open(os.path.join(ckpt_dir, 'dataset_stats.pkl'), 'rb') as f:
        stats = pickle.load(f)
    temporal_agg = method not in ('bc', 'act1')  # as in our tests
    return policy, policy_class, policy_config['num_queries'], temporal_agg, stats


# ----------------------------------------------------------------------------------------------- running

class Tee:
    """Prints to the terminal and to log.txt at the same time."""

    def __init__(self, path):
        self.file = open(path, 'w')
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def open_window(env):
    """MuJoCo's interactive 3D viewer (rotate: left drag, zoom: scroll). Returns None if it cannot open."""
    import mujoco
    import mujoco.viewer
    try:
        viewer = mujoco.viewer.launch_passive(env.physics.model.ptr, env.physics.data.ptr)
    except Exception as e:
        print(f'Could not open the 3D window ({e}).')
        if sys.platform == 'darwin':
            print('On macOS start it with ./start.sh or mjpython, not python. Continuing without the window.')
        return None
    # start in front of the robot, looking at the middle of the table
    with viewer.lock():
        set_vec3(viewer.cam.lookat, [0.0, 0.5, 0.1])
        viewer.cam.distance = 1.35
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -38
    return viewer


def set_vec3(arr, values):
    """Writes 3 numbers into a MuJoCo struct field such as MjvCamera.lookat. With mujoco 2.3.7 and numpy 2 these
    fields come back as arrays with stride 0, so normal assignment would write the last number into all three."""
    import ctypes
    ptr = arr.__array_interface__['data'][0]
    np.ctypeslib.as_array((ctypes.c_double * 3).from_address(ptr))[:] = values


def use_mujoco_renderer(env):
    """Camera images with mujoco.Renderer instead of dm_control's renderer. The images are pixel-identical, but
    this one also works next to the 3D window on macOS (dm_control's renderer would open a second window there)."""
    import mujoco
    renderer = mujoco.Renderer(env.physics.model.ptr, 480, 640)

    def render(height=480, width=640, camera_id=None):
        renderer.update_scene(env.physics.data.ptr, camera=camera_id)
        return renderer.render()

    env.physics.render = render
    return renderer


def pick_cases(args, cases):
    seen = [i for i, c in enumerate(cases) if c['split'] == 'train_region']
    unseen = [i for i, c in enumerate(cases) if c['split'] == 'held_out']
    rng = random.Random(args.pick_seed)
    if args.cases == 'all':
        return list(range(len(cases)))
    if args.cases == 'one':
        return [args.case]
    pool = {'seen': seen, 'unseen': unseen, 'both': seen + unseen}[args.cases]
    if args.cases == 'both':  # alternate seen and unseen
        a, b = rng.sample(seen, len(seen)), rng.sample(unseen, len(unseen))
        return [x for pair in zip(a, b) for x in pair][:args.num]
    return sorted(rng.sample(pool, min(args.num, len(pool))))


def run_model(args, out_dir):
    import cv2
    import torch
    from constants import DT
    from imitate_episodes import get_image, DEVICE
    from sim_env import make_sim_env, BOX_POSE
    from utils import set_seed

    run = args.model
    method, n, seed = parse_run(run)
    ckpt_dir = download_checkpoint(run)
    policy, policy_class, num_queries, temporal_agg, stats = load_policy(run, ckpt_dir)
    pre_process = lambda q: (q - stats['qpos_mean']) / stats['qpos_std']
    post_process = lambda a: a * stats['action_std'] + stats['action_mean']
    print(f'Loaded {method_label(method)}, trained on {n} demos, seed {seed}. Running on: {DEVICE}.')
    print('The model only gets the overhead camera image and the 14 joint positions, 50 times per second.\n')

    with open(TEST_SET) as f:
        cases = json.load(f)['cases']
    with open(os.path.join(RESULTS, run, 'result_policy_best.json')) as f:
        cluster = json.load(f)['rollouts']
    chosen = pick_cases(args, cases)

    env = make_sim_env(TASK)
    env.task.render_cameras = ('top',)  # the only camera the models use
    max_timesteps = 600
    renderer = use_mujoco_renderer(env)  # also needed without the window: under mjpython dm_control's renderer fails
    viewer = None if args.no_window else open_window(env)
    set_seed(1000)  # as in our tests

    records = []
    for k, idx in enumerate(chosen, 1):
        case = cases[idx]
        BOX_POSE[0] = np.concatenate([case['cube_pose'], case['target_xyz']])
        ts = env.reset()
        tx, ty = case['target_xyz'][:2]
        print(f'Case {k}/{len(chosen)}: test case {idx}, {AREA[case["split"]]}, target zone center '
              f'({tx * 100:.1f}, {ty * 100:.1f}) cm')
        if viewer is not None:
            viewer.sync()
            time.sleep(0.5 if not args.fast else 0)

        writer = None
        if args.video:
            path = os.path.join(out_dir, f'case{idx:02d}_{case["split"]}.mp4')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), int(1 / DT), (1280, 480))

        if temporal_agg:
            all_time_actions = torch.zeros([max_timesteps, max_timesteps + num_queries, 14]).to(DEVICE)
        rewards, stage, closed = [], 0, False
        t0 = time.time()
        with torch.inference_mode():
            for t in range(max_timesteps):
                step_start = time.time()
                obs = ts.observation
                qpos = torch.from_numpy(pre_process(np.array(obs['qpos']))).float().to(DEVICE).unsqueeze(0)
                curr_image = get_image(ts, ['top'])
                # same policy query and temporal ensembling as imitate_episodes.eval_bc
                if policy_class == 'ACT':
                    if temporal_agg or t % num_queries == 0:
                        all_actions = policy(qpos, curr_image)
                    if temporal_agg:
                        all_time_actions[[t], t:t + num_queries] = all_actions
                        actions_for_curr_step = all_time_actions[:, t]
                        populated = torch.all(actions_for_curr_step != 0, axis=1)
                        actions_for_curr_step = actions_for_curr_step[populated]
                        w = np.exp(-0.01 * np.arange(len(actions_for_curr_step)))
                        w = torch.from_numpy(w / w.sum()).float().to(DEVICE).unsqueeze(dim=1)
                        raw_action = (actions_for_curr_step * w).sum(dim=0, keepdim=True)
                    else:
                        raw_action = all_actions[:, t % num_queries]
                else:
                    raw_action = policy(qpos, curr_image)
                action = post_process(raw_action.squeeze(0).cpu().numpy())
                ts = env.step(action)
                rewards.append(ts.reward)

                if ts.reward > stage:
                    for s_ in range(stage + 1, ts.reward + 1):  # two stages can be reached in the same step
                        print(f'   t = {t * DT:4.1f} s   stage {s_}: {STAGES[s_]}')
                    stage = ts.reward
                if writer is not None:
                    angle = env.physics.render(height=480, width=640, camera_id='angle')
                    frame = np.concatenate([angle, ts.observation['images']['top']], axis=1)[:, :, ::-1].copy()
                    cv2.putText(frame, f'{method_label(method)} | case {idx} ({AREA[case["split"]]}) | '
                                       f't={t * DT:4.1f}s | stage {stage}/5', (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(frame, 'what the model sees', (650, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    writer.write(frame)
                if viewer is not None:
                    if not viewer.is_running():
                        closed = True
                        break
                    viewer.sync()
                    if not args.fast:
                        time.sleep(max(0.0, DT - (time.time() - step_start)))
        if writer is not None:
            writer.release()
        if closed:
            print('   3D window closed: stopping.')
            break

        rewards = np.array(rewards)
        env_state = env.task.get_env_state(env.physics)
        cube_xy, target_xy = env_state[:2], env_state[7:9]
        rec = {'test_case': idx, 'split': case['split'], 'target_xyz': case['target_xyz'],
               'highest_stage': int(rewards.max()), 'final_stage': int(rewards[-1]),
               'handover': bool(np.any(rewards == 4)), 'success': bool(rewards.max() == 5),
               'final_cube_xy': [float(v) for v in cube_xy],
               'place_error_cm': float(np.linalg.norm(cube_xy - target_xy) * 100),
               'cluster_success': cluster[idx]['success']}
        records.append(rec)
        verdict = 'SUCCESS' if rec['success'] else f'FAILED (reached stage {rec["highest_stage"]}/5)'
        print(f'   => {verdict}. Cube ended {rec["place_error_cm"]:.1f} cm from the zone center '
              f'(zone is 8 x 8 cm). Our cluster test of this case: {"success" if rec["cluster_success"] else "failed"}. '
              f'[{time.time() - t0:.0f} s]\n')

    if records:
        ok = sum(r['success'] for r in records)
        print(f'Result: {ok}/{len(records)} successful', end='')
        for split in ('train_region', 'held_out'):
            rs = [r for r in records if r['split'] == split]
            if rs:
                print(f'  |  {AREA[split]}: {sum(r["success"] for r in rs)}/{len(rs)}', end='')
        same = sum(r['success'] == r['cluster_success'] for r in records)
        print(f'\nSame outcome as our cluster test in {same}/{len(records)} cases.')
        with open(os.path.join(out_dir, 'results.json'), 'w') as f:
            json.dump({'model': run, 'cases': records}, f, indent=1)
    if viewer is not None:
        viewer.close()
    # free the off-screen OpenGL context now: on Linux (EGL) freeing it while Python shuts down prints an error
    try:
        renderer._mjr_context.free()
        renderer._gl_context.free()
    except Exception:
        pass


def run_teacher(args):
    if args.no_window:
        print('The teacher is shown in the 3D window. For videos without a window use: python demo_video.py')
        return
    import live_viewer
    print('The teacher reads the exact cube and target positions from the simulator and follows waypoints.')
    live_viewer.main({'task_name': TASK, 'num_episodes': args.num, 'auto': True, 'speed': 1.0,
                      'held_out': args.held_out})


def main():
    p = argparse.ArgumentParser(description='Try the handover-and-place models. Without options, shows a menu.')
    p.add_argument('--teacher', action='store_true', help='watch the scripted teacher instead of a model')
    p.add_argument('--model', help='run name, e.g. act100_n100_s0 (see results/runs/)')
    p.add_argument('--cases', default='seen', choices=['seen', 'unseen', 'both', 'all', 'one'])
    p.add_argument('--case', type=int, default=0, help='test case number for --cases one (0-99)')
    p.add_argument('--num', type=int, default=3, help='how many test cases (or teacher episodes)')
    p.add_argument('--held_out', action='store_true', help='teacher: put the target in the unseen area')
    p.add_argument('--no_window', action='store_true', help='no 3D window (for servers, or to run faster)')
    p.add_argument('--fast', action='store_true', help='do not slow down to real time')
    p.add_argument('--no_video', dest='video', action='store_false', help='do not save videos')
    p.add_argument('--pick_seed', type=int, default=None, help='seed for picking random test cases')
    args = p.parse_args()

    if not args.teacher and args.model is None:
        args = menu(args)
    if args.teacher:
        run_teacher(args)
        return
    if args.no_window:
        args.fast = True
    available = {d['run'] for d in catalog()}
    if args.model not in available:
        sys.exit(f'No downloadable checkpoint for "{args.model}". Available: {", ".join(sorted(available))}')

    out_dir = os.path.join(OUTPUTS, datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S') + '_' + args.model)
    os.makedirs(out_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(out_dir, 'log.txt'))
    try:
        run_model(args, out_dir)
    finally:
        sys.stdout = sys.stdout.stdout
    print(f'\nLog, results and videos: {os.path.relpath(out_dir, os.getcwd())}')


if __name__ == '__main__':
    main()
