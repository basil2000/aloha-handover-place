"""
Fixed evaluation set for the handover-and-place task (follows the TA's Phase 1 feedback):
  - the cube always starts at the same position (center of the cube's training region),
  - only the target zone moves, on a fixed grid,
  - half of the targets are in the held-out strip that never appears in the demos,
  - every policy (BC, ACT-1, ACT-20; every demo count and seed) is tested on exactly these cases.

Usage (from the act folder):  python make_test_set.py --out ../test_targets.json
"""
import argparse
import json

import numpy as np

from utils import TARGET_X_RANGE, TARGET_Y_RANGE, HELD_OUT_Y_RANGE

# center of sample_left_box_pose()'s ranges: x in [-0.2, -0.05], y in [0.4, 0.6], z = 0.05; upright cube
CUBE_POSE = [-0.125, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0]


def grid(x_range, y_range, nx, ny):
    # cell centers, so no target sits exactly on a region edge
    xs = x_range[0] + (np.arange(nx) + 0.5) * (x_range[1] - x_range[0]) / nx
    ys = y_range[0] + (np.arange(ny) + 0.5) * (y_range[1] - y_range[0]) / ny
    return [(float(x), float(y)) for y in ys for x in xs]


def main(args):
    train_y = [HELD_OUT_Y_RANGE[1], TARGET_Y_RANGE[1]]  # y 0.45-0.60: where demo targets were sampled
    cases = []
    # training region 0.15 m x 0.15 m: 5 x 10 grid = 50 targets
    for x, y in grid(TARGET_X_RANGE, train_y, 5, 10):
        cases.append({'split': 'train_region', 'cube_pose': CUBE_POSE, 'target_xyz': [x, y, 0.0]})
    # held-out strip 0.15 m x 0.05 m: 10 x 5 grid = 50 targets
    for x, y in grid(TARGET_X_RANGE, HELD_OUT_Y_RANGE, 10, 5):
        cases.append({'split': 'held_out', 'cube_pose': CUBE_POSE, 'target_xyz': [x, y, 0.0]})

    out = {
        'description': 'Fixed cube start, target zone on a fixed grid; train_region = y 0.45-0.60, '
                       'held_out = y 0.40-0.45 (never in demos). Same cases for every policy.',
        'cases': cases,
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print(f"Wrote {len(cases)} test cases ({sum(c['split'] == 'held_out' for c in cases)} held-out) to {args.out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='../test_targets.json')
    main(parser.parse_args())
