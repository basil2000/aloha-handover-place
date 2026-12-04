import time
import argparse
import threading
import numpy as np
import mujoco.viewer

from constants import DT, SIM_TASK_CONFIGS
from ee_sim_env import make_ee_sim_env
from scripted_policy import PickAndTransferPolicy, HandoverPlacePolicy

POLICIES = {
    'sim_handover_place_scripted': HandoverPlacePolicy,
    'sim_transfer_cube_scripted': PickAndTransferPolicy,
}
KEY_ENTER = 257 # GLFW key code


def main(args):
    """
    Watch the scripted expert in MuJoCo's interactive viewer (rotate / zoom / pan with the mouse).
    Press ENTER in the viewer window to run the expert on a new random cube + target zone.
    On macOS run with mjpython, not python:  mjpython live_viewer.py
    """
    task_name = args['task_name']
    episode_len = SIM_TASK_CONFIGS[task_name]['episode_len']
    env = make_ee_sim_env(task_name)
    env.task.held_out = args['held_out']
    # the viewer draws the scene itself; skip the offscreen camera images (unused by the scripted policy, and slow)
    env.physics.render = lambda *a, **k: None

    run_requested = threading.Event()
    def key_callback(keycode):
        if keycode == KEY_ENTER:
            run_requested.set()

    with mujoco.viewer.launch_passive(env.physics.model.ptr, env.physics.data.ptr, key_callback=key_callback) as viewer:
        episode_idx = 0
        while viewer.is_running() and (args['num_episodes'] is None or episode_idx < args['num_episodes']):
            ts = env.reset()
            viewer.sync()
            if not args['auto']:
                print(f'\nNew scene ready (episode {episode_idx}). Press ENTER in the viewer window to run the teacher script.')
                while viewer.is_running() and not run_requested.wait(timeout=0.1):
                    pass
                run_requested.clear()
            print(f'Running {POLICIES[task_name].__name__} ...')

            policy = POLICIES[task_name](inject_noise=False)
            stage = 0
            for step in range(episode_len):
                if not viewer.is_running():
                    return
                step_start = time.time()
                ts = env.step(policy(ts))
                if ts.reward > stage:
                    stage = ts.reward
                    print(f'  t={step * DT:4.1f}s  reached stage {stage}/{env.task.max_reward}')
                viewer.sync()
                time.sleep(max(0, DT / args['speed'] - (time.time() - step_start)))

            env_state = ts.observation['env_state']
            result = 'SUCCESS' if ts.reward == env.task.max_reward else 'FAILED'
            if task_name == 'sim_handover_place_scripted':
                result += f', placement error {np.linalg.norm(env_state[:2] - env_state[7:9]) * 100:.1f} cm'
            print(f'{episode_idx=} {result}')
            episode_idx += 1
            time.sleep(1)

        print('Done. Close the viewer window to exit.')
        while viewer.is_running():
            time.sleep(0.1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_name', action='store', type=str, default='sim_handover_place_scripted', choices=list(POLICIES))
    parser.add_argument('--num_episodes', action='store', type=int, default=None, help='default: keep going until the window is closed')
    parser.add_argument('--auto', action='store_true', help='run episodes back to back without waiting for ENTER')
    parser.add_argument('--speed', action='store', type=float, default=1.0, help='playback speed, e.g. 0.5 for slow motion')
    parser.add_argument('--held_out', action='store_true', help='sample target zones from the held-out region')
    main(vars(parser.parse_args()))
