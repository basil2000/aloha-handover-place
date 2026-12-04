"""
Makes the figures used in the final presentation and report, and prints the main numbers.

Reads   results/runs/<method>_n<demos>_s<seed>/result_policy_best.json   (one file per trained model)
Writes  results/figures/main_comparison.png    success with 100 demos, seen vs. unseen area, all methods
        results/figures/data_grid.png          success in the seen area for every method and number of demos
        results/figures/data_scaling.png       success in the seen area vs. number of demos (selected methods)
        results/figures/unseen_distance.png    success vs. how far the target is inside the unseen area
        results/figures/placement_scatter.png  where the cube ended up vs. the target, ACT k=20 vs. k=100

Usage (from the repository root):  python analysis/make_figures.py
Only needs numpy and matplotlib.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

NAVY, RED, GREEN, BLUE, GRAY = '#1B3A6B', '#E0452F', '#4FAE3C', '#2F7FD0', '#8A8A8A'
METHODS = [('bc', 'BC'), ('act1', 'ACT k=1'), ('act20', 'ACT k=20'), ('act40', 'ACT k=40'), ('act50', 'ACT k=50'),
           ('act60', 'ACT k=60'), ('act80', 'ACT k=80'), ('act100', 'ACT k=100')]
LARGE_CHUNKS = ['act40', 'act50', 'act60', 'act80', 'act100']
NUM_DEMOS = [10, 25, 50, 100]
SEEDS = [0, 1, 2]
SEEN, UNSEEN = 'train_region', 'held_out'  # names of the two test areas in the result files


def style(size=13):
    plt.rcParams.update({'font.size': size, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#444', 'axes.titleweight': 'bold', 'axes.titlecolor': NAVY})


def load(runs, method, n, seed):
    with open(os.path.join(runs, f'{method}_n{n}_s{seed}', 'result_policy_best.json')) as f:
        return json.load(f)


def rate(runs, method, n, split, key='success_rate'):
    """Mean and std over the 3 seeds, in percent."""
    v = [load(runs, method, n, s)['summary'][split][key] * 100 for s in SEEDS]
    return np.mean(v), np.std(v)


def main_comparison(runs, out):
    style()
    seen = [rate(runs, m, 100, SEEN) for m, _ in METHODS]
    unseen = [rate(runs, m, 100, UNSEEN) for m, _ in METHODS]
    x = np.arange(len(METHODS))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(x - 0.2, [s[0] for s in seen], 0.38, yerr=[s[1] for s in seen], capsize=3, color=BLUE, label='seen area',
           error_kw=dict(ecolor='#555', lw=1.2))
    ax.bar(x + 0.2, [u[0] for u in unseen], 0.38, yerr=[u[1] for u in unseen], capsize=3, color=GREEN,
           label='unseen area', error_kw=dict(ecolor='#555', lw=1.2))
    for i, (s, u) in enumerate(zip(seen, unseen)):
        ax.text(i - 0.2, min(s[0] + s[1], 100) + 2.5, f'{s[0]:.0f}', ha='center', fontsize=11, color=NAVY,
                fontweight='bold')
        ax.text(i + 0.2, u[0] + u[1] + 2.5, f'{u[0]:.0f}', ha='center', fontsize=11, color='#2d6b22',
                fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace(' k', '\nk') for _, l in METHODS])
    ax.set_ylabel('Success rate (%)')
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, loc='upper left', ncol=2)
    ax.set_title('Success with 100 demos (mean ± std over 3 seeds)', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'main_comparison.png'), dpi=200)
    plt.close(fig)


def data_grid(runs, out):
    plt.rcdefaults()  # this figure uses matplotlib's default style
    V = np.array([[rate(runs, m, n, SEEN)[0] for n in NUM_DEMOS] for m, _ in METHODS])
    cmap = LinearSegmentedColormap.from_list('b', ['#FFFFFF', '#AFC9EE', '#2F7FD0', NAVY])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(V, cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i in range(len(METHODS)):
        for j in range(len(NUM_DEMOS)):
            ax.text(j, i, f'{V[i, j]:.0f}', ha='center', va='center', fontsize=15, fontweight='bold',
                    color='white' if V[i, j] > 55 else '#222')
    ax.set_xticks(range(len(NUM_DEMOS)))
    ax.set_xticklabels(NUM_DEMOS, fontsize=14)
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([l for _, l in METHODS], fontsize=14)
    ax.set_xlabel('Number of demos', fontsize=14)
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-.5, len(NUM_DEMOS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(METHODS)), minor=True)
    ax.grid(which='minor', color='white', lw=2)
    ax.tick_params(which='both', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(2.5, color=NAVY, lw=2)  # line between k <= 20 and k >= 40
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'data_grid.png'), dpi=200)
    plt.close(fig)


def data_scaling(runs, out):
    style(14)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for m, lab, c, mk, ls in [('bc', 'BC', GRAY, 'o', '--'), ('act1', 'ACT k=1', RED, 'o', '--'),
                              ('act20', 'ACT k=20', '#7FB0E6', 'o', '-'), ('act40', 'ACT k=40', '#2F7FD0', 's', '-'),
                              ('act100', 'ACT k=100', NAVY, '^', '-')]:
        ax.plot(NUM_DEMOS, [rate(runs, m, n, SEEN)[0] for n in NUM_DEMOS], marker=mk, color=c, ls=ls, lw=2.6, ms=8,
                label=lab)
    ax.set_xscale('log')
    ax.set_xticks(NUM_DEMOS)
    ax.set_xticklabels(NUM_DEMOS)
    ax.minorticks_off()
    ax.set_xlabel('Number of demos')
    ax.set_ylabel('Success rate, seen area (%)')
    ax.set_ylim(-5, 105)
    ax.set_title('Larger chunks need fewer demos')
    ax.legend(frameon=False, fontsize=12, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'data_scaling.png'), dpi=200)
    plt.close(fig)


def unseen_distance(runs, out):
    """Unseen targets of all large-chunk models with 100 demos, grouped by distance past the edge (y = 0.45 m)."""
    style()
    rows = {}
    for m in LARGE_CHUNKS:
        for s in SEEDS:
            for r in load(runs, m, 100, s)['rollouts']:
                if r['split'] == UNSEEN:
                    rows.setdefault(round((0.45 - r['target_xyz'][1]) * 100, 1), []).append(r['success'])
    d = sorted(rows)
    v = [np.mean(rows[k]) * 100 for k in d]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar([str(k) for k in d], v, color=GREEN, width=0.6)
    for i, val in enumerate(v):
        ax.text(i, val + 2, f'{val:.0f}%', ha='center', fontsize=12, color='#2d6b22')
    ax.set_xlabel('How far the target is inside the unseen area (cm)')
    ax.set_ylabel('Success rate (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Unseen targets (ACT k = 40 to 100, 100 demos)', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'unseen_distance.png'), dpi=200)
    plt.close(fig)
    return d, v


def placement_scatter(runs, out):
    """Seen-area test cases where the handover worked: target center vs. where the cube ended up."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (m, seed), title in [(axes[0], ('act20', 0), 'ACT k=20 (seed 0): 0% success'),
                                 (axes[1], ('act100', 0), 'ACT k=100 (seed 0): 100% success')]:
        ro = [r for r in load(runs, m, 100, seed)['rollouts'] if r['split'] == SEEN and r['handover']]
        t = np.array([r['target_xyz'][:2] for r in ro]) * 100
        c = np.array([r['final_cube_xy'] for r in ro]) * 100
        for a, b in zip(t, c):
            ax.plot([a[0], b[0]], [a[1], b[1]], color='#cccccc', lw=0.8, zorder=1)
        ax.scatter(t[:, 0], t[:, 1], marker='s', s=60, facecolor='none', edgecolor=GREEN, lw=1.5,
                   label='target zone center', zorder=2)
        ax.scatter(c[:, 0], c[:, 1], s=22, color=RED, label='where the cube ended up', zorder=3)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('x (cm)')
        ax.set_aspect('equal')
    axes[0].set_ylabel('y (cm)')
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(out, 'placement_scatter.png'), dpi=200)
    plt.close(fig)


def print_numbers(runs, dist, dist_rate):
    print('Success with 100 demos, mean over 3 seeds (seen / unseen / all), and per-seed seen success:')
    for m, lab in METHODS:
        per_seed = [load(runs, m, 100, s)['summary'][SEEN]['success_rate'] * 100 for s in SEEDS]
        print(f'  {lab:10s} {rate(runs, m, 100, SEEN)[0]:5.1f} / {rate(runs, m, 100, UNSEEN)[0]:5.1f} / '
              f'{rate(runs, m, 100, "all")[0]:5.1f}    seeds: {", ".join(f"{p:.0f}" for p in per_seed)}')

    print('\nStages with 100 demos, all 100 test cases (lift / handover / success, %):')
    for m, lab in METHODS:
        print(f'  {lab:10s} ' + ' / '.join(f'{rate(runs, m, 100, "all", k)[0]:5.1f}'
                                            for k in ['lift_rate', 'handover_rate', 'success_rate']))

    print('\nUnseen area, ACT k = 40 to 100 with 100 demos, by distance past the edge:')
    for k, v in zip(dist, dist_rate):
        print(f'  {k:.1f} cm: {v:.0f}%')

    # Success = stage 5 (cube on the table in the zone, both grippers released) reached at any step.
    # Also count how many of those runs are still at stage 5 at the last step.
    print('\nSuccess at any step vs. still placed at the last step (all 100 test cases x 3 seeds, 100 demos):')
    for m, lab in METHODS:
        ro = [r for s in SEEDS for r in load(runs, m, 100, s)['rollouts']]
        print(f'  {lab:10s} {sum(r["success"] for r in ro):4d} vs {sum(r["final_stage"] == 5 for r in ro):4d}'
              f'  (of {len(ro)})')
    files = glob.glob(os.path.join(runs, '*', 'result_policy_best.json'))
    allro = [r for p in files for r in json.load(open(p))['rollouts']]
    print(f'  All {len(files)} models: {sum(r["success"] for r in allro)} successes, '
          f'{sum(r["success"] and r["final_stage"] == 5 for r in allro)} still placed at the end '
          f'(of {len(allro)} test runs)')


if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default=os.path.join(root, 'results', 'runs'))
    parser.add_argument('--out', default=os.path.join(root, 'results', 'figures'))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    main_comparison(args.runs, args.out)
    data_grid(args.runs, args.out)
    data_scaling(args.runs, args.out)
    dist, dist_rate = unseen_distance(args.runs, args.out)
    placement_scatter(args.runs, args.out)
    print(f'Wrote figures to {args.out}\n')
    print_numbers(args.runs, dist, dist_rate)
