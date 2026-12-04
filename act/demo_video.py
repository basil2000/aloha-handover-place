import os
import argparse
import numpy as np
import cv2

from constants import DT, SIM_TASK_CONFIGS
from ee_sim_env import make_ee_sim_env
from scripted_policy import HandoverPlacePolicy

STAGE_NAMES = ['start', 'left grasp', 'lifted', 'handover', 'handover done', 'placed + released']


def main(args):
    """
    Roll out the scripted handover-and-place expert and save an mp4 per episode
    (angle camera | top camera side by side, with the current stage written on the frame).
    For demo videos only: training data comes from record_sim_episodes.py.
    """
    task_name = 'sim_handover_place_scripted'
    episode_len = SIM_TASK_CONFIGS[task_name]['episode_len']
    os.makedirs(args['out_dir'], exist_ok=True)
    if args['seed'] is not None:
        np.random.seed(args['seed'])

    env = make_ee_sim_env(task_name)
    env.task.held_out = args['held_out']
    success = []
    for episode_idx in range(args['num_episodes']):
        ts = env.reset()
        policy = HandoverPlacePolicy(inject_noise=False)
        video_path = os.path.join(args['out_dir'], f'handover_place_{episode_idx}.mp4')
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), int(1 / DT), (1280, 480))
        stage = 0
        for step in range(episode_len):
            ts = env.step(policy(ts))
            stage = max(stage, ts.reward)
            frame = np.concatenate([ts.observation['images']['angle'], ts.observation['images']['top']], axis=1)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.putText(frame, f't={step * DT:4.1f}s  stage {stage}/5: {STAGE_NAMES[stage]}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            out.write(frame)
        out.release()

        env_state = ts.observation['env_state']
        place_error_cm = np.linalg.norm(env_state[:2] - env_state[7:9]) * 100
        success.append(ts.reward == env.task.max_reward)
        print(f'{episode_idx=} final stage {ts.reward}/5, placement error {place_error_cm:.1f} cm -> {video_path}')
    print(f'Success: {np.sum(success)} / {len(success)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_episodes', action='store', type=int, default=3)
    parser.add_argument('--out_dir', action='store', type=str, default='../videos')
    parser.add_argument('--seed', action='store', type=int, default=None)
    parser.add_argument('--held_out', action='store_true', help='sample target zones from the held-out region')
    main(vars(parser.parse_args()))
