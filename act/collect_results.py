"""
Collect the test results of all runs into tables and plots for the report.

Reads   <ckpt_root>/<method>_n<demos>_s<seed>/result_policy_best.json   (written by imitate_episodes.py --eval)
Writes  <out>/runs.csv        one row per run and split (train_region / held_out / all)
        <out>/summary.csv     mean and std over seeds, per method, number of demos and split
        <out>/*.png           success vs. demos, placement-given-handover vs. demos, stage funnel, success by target

Usage (from the act folder):  python collect_results.py --ckpt_root ../ckpts --out ../results
"""
import argparse
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METHODS = ['bc', 'act1', 'act20']
LABELS = {'bc': 'BC', 'act1': 'ACT, chunk 1', 'act20': 'ACT, chunk 20'}
CHUNK_METHODS = ['act1', 'act20', 'act40', 'act50', 'act60', 'act80', 'act100']  # chunk-size experiment (100 demos)


def label(method):
    if method in LABELS:
        return LABELS[method]
    m = re.fullmatch(r'act(\d+)', method)
    return f'ACT, chunk {m.group(1)}' if m else method


def chunk_of(method):
    m = re.fullmatch(r'act(\d+)', method)
    return int(m.group(1)) if m else None
SPLITS = ['train_region', 'held_out', 'all']
METRICS = ['lift_rate', 'handover_rate', 'place_given_handover', 'success_rate', 'final_success_rate',
           'median_place_error_cm_given_handover']


def load_runs(ckpt_root, ckpt='policy_best'):
    runs = []
    for path in sorted(glob.glob(os.path.join(ckpt_root, '*', f'result_{ckpt}.json'))):
        name = os.path.basename(os.path.dirname(path))
        m = re.fullmatch(r'(\w+?)_n(\d+)_s(\d+)', name)
        if not m:
            continue
        with open(path) as f:
            result = json.load(f)
        runs.append({'name': name, 'method': m.group(1), 'demos': int(m.group(2)), 'seed': int(m.group(3)),
                     'result': result})
    return runs


def write_runs_csv(runs, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'method', 'demos', 'seed', 'split', 'n'] + METRICS)
        for r in runs:
            for split in SPLITS:
                s = r['result']['summary'].get(split, {'n': 0})
                w.writerow([r['name'], r['method'], r['demos'], r['seed'], split, s['n']] + [s.get(k) for k in METRICS])


def aggregate(runs):
    """{(method, demos, split): {metric: (mean, std, n_seeds)}}, ignoring missing values (e.g. no handover)."""
    agg = {}
    for method in sorted({r['method'] for r in runs}):
        for demos in sorted({r['demos'] for r in runs}):
            group = [r for r in runs if r['method'] == method and r['demos'] == demos]
            if not group:
                continue
            for split in SPLITS:
                stats = {}
                for k in METRICS:
                    vals = [r['result']['summary'].get(split, {}).get(k) for r in group]
                    vals = [v for v in vals if v is not None]
                    stats[k] = (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (None, None, 0)
                agg[(method, demos, split)] = stats
    return agg


def write_summary_csv(agg, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        header = ['method', 'demos', 'split']
        for k in METRICS:
            header += [f'{k}_mean', f'{k}_std', f'{k}_seeds']
        w.writerow(header)
        for (method, demos, split), stats in agg.items():
            row = [method, demos, split]
            for k in METRICS:
                row += list(stats[k])
            w.writerow(row)


def plot_vs_demos(agg, metric, ylabel, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split, title in zip(axes, ['train_region', 'held_out'], ['Seen area (targets like in the demos)', 'Unseen area (new target positions)']):
        for method in METHODS:
            pts = sorted((d, s[metric]) for (m, d, sp), s in agg.items() if m == method and sp == split and s[metric][0] is not None)
            if not pts:
                continue
            demos = [d for d, _ in pts]
            mean = np.array([v[0] for _, v in pts])
            std = np.array([v[1] for _, v in pts])
            ax.errorbar(demos, mean, yerr=std, marker='o', capsize=3, label=LABELS.get(method, method))
        ax.set_xscale('log')
        ax.set_xticks([10, 25, 50, 100])
        ax.set_xticklabels(['10', '25', '50', '100'])
        ax.set_xlabel('Number of demonstrations')
        ax.set_title(title)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[1].legend()
    fig.suptitle(f'{ylabel} (mean ± std over seeds)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stage_funnel(agg, demos, path):
    stages = [('lift_rate', 'Lift'), ('handover_rate', 'Handover'), ('success_rate', 'Place')]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    for j, method in enumerate(METHODS):
        stats = agg.get((method, demos, 'all'))
        if not stats:
            continue
        means = [stats[k][0] or 0 for k, _ in stages]
        stds = [stats[k][1] or 0 for k, _ in stages]
        ax.bar(np.arange(len(stages)) + (j - 1) * width, means, width, yerr=stds, capsize=3, label=LABELS[method])
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([s for _, s in stages])
    ax.set_ylabel('Fraction of test cases')
    ax.set_ylim(0, 1.05)
    ax.set_title(f'Stage success, {demos} demonstrations (all 100 test targets)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_success_by_target(runs, demos, path):
    """Success rate over seeds at every test target, one panel per method; unseen area shaded."""
    fig, axes = plt.subplots(1, len(METHODS), figsize=(13, 4), sharey=True)
    for ax, method in zip(axes, METHODS):
        group = [r for r in runs if r['method'] == method and r['demos'] == demos]
        ax.axhspan(0.40, 0.45, color='grey', alpha=0.15, label='unseen area')
        if group:
            per_target = {}
            for r in group:
                for ro in r['result']['rollouts']:
                    per_target.setdefault(tuple(ro['target_xyz'][:2]), []).append(ro['success'])
            xy = np.array(list(per_target.keys()))
            rate = np.array([np.mean(v) for v in per_target.values()])
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=rate, cmap='viridis', vmin=0, vmax=1, s=60, edgecolors='k', linewidths=0.3)
        ax.set_title(f'{LABELS[method]} ({len(group)} seeds)')
        ax.set_xlabel('target x (m)')
        ax.set_aspect('equal')
    axes[0].set_ylabel('target y (m)')
    if any(r['demos'] == demos for r in runs):
        fig.colorbar(sc, ax=axes, label='success rate over seeds')
    fig.suptitle(f'Success by target position, {demos} demonstrations (cube start fixed)')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_vs_chunk(agg, path, demos=100):
    """Success and handover rate vs. ACT chunk size (100 demos), seen and unseen area; BC as a reference line."""
    methods = sorted([m for m in {k[0] for k in agg} if chunk_of(m) is not None and (m, demos, 'all') in agg], key=chunk_of)
    if len(methods) < 2:
        return False
    chunks = [chunk_of(m) for m in methods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split, title in zip(axes, ['train_region', 'held_out'], ['Seen area', 'Unseen area (new target positions)']):
        for metric, name, color in [('success_rate', 'success', 'tab:green'), ('handover_rate', 'handover', 'tab:purple')]:
            mean = [agg[(m, demos, split)][metric][0] or 0 for m in methods]
            std = [agg[(m, demos, split)][metric][1] or 0 for m in methods]
            ax.errorbar(chunks, mean, yerr=std, marker='o', capsize=3, color=color, label=f'ACT {name}')
            if ('bc', demos, split) in agg and agg[('bc', demos, split)][metric][0] is not None:
                ax.axhline(agg[('bc', demos, split)][metric][0], color=color, ls='--', alpha=0.5, label=f'BC {name}')
        ax.set_xticks(chunks)
        ax.set_xlabel('ACT chunk size (actions predicted at once)')
        ax.set_title(title)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Rate (mean ± std over 3 seeds)')
    axes[1].legend(fontsize=8)
    fig.suptitle(f'Effect of chunk size, {demos} demonstrations')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def compare_best_last(ckpt_root, out):
    """Best vs. last checkpoint for every run that has both results."""
    best = {r['name']: r for r in load_runs(ckpt_root, 'policy_best')}
    last = {r['name']: r for r in load_runs(ckpt_root, 'policy_last')}
    names = sorted(set(best) & set(last))
    if not names:
        return
    with open(os.path.join(out, 'best_vs_last.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'method', 'demos', 'seed', 'best_seen', 'best_unseen', 'last_seen', 'last_unseen'])
        for n in names:
            b, l = best[n]['result']['summary'], last[n]['result']['summary']
            w.writerow([n, best[n]['method'], best[n]['demos'], best[n]['seed'],
                        b['train_region']['success_rate'], b['held_out']['success_rate'],
                        l['train_region']['success_rate'], l['held_out']['success_rate']])
    agg_b, agg_l = aggregate([best[n] for n in names]), aggregate([last[n] for n in names])
    fmt = lambda v: '  -  ' if v[0] is None else f'{v[0]:.2f}±{v[1]:.2f}'
    print(f'\nBest vs. last checkpoint ({len(names)} runs), success rate seen / unseen:')
    print(f'{"method":8} {"demos":>5}  {"best checkpoint":>27}  {"last checkpoint":>27}')
    for key in sorted(k for k in agg_b if k[2] == 'all'):
        m, d, _ = key
        print(f'{m:8} {d:>5}  {fmt(agg_b[(m, d, "train_region")]["success_rate"]):>13} / {fmt(agg_b[(m, d, "held_out")]["success_rate"]):<13}'
              f'  {fmt(agg_l[(m, d, "train_region")]["success_rate"]):>13} / {fmt(agg_l[(m, d, "held_out")]["success_rate"]):<13}')


def main(args):
    runs = load_runs(args.ckpt_root)
    os.makedirs(args.out, exist_ok=True)
    print(f'Found {len(runs)} runs with results in {args.ckpt_root}')
    missing = [f'{m}_n{d}_s{s}' for m in METHODS for d in [10, 25, 50, 100] for s in [0, 1, 2]
               if not any(r['name'] == f'{m}_n{d}_s{s}' for r in runs)]
    if missing:
        print(f'Missing {len(missing)} runs: {" ".join(missing)}')
    if not runs:
        return

    write_runs_csv(runs, os.path.join(args.out, 'runs.csv'))
    agg = aggregate(runs)
    write_summary_csv(agg, os.path.join(args.out, 'summary.csv'))
    plot_vs_demos(agg, 'success_rate', 'Success rate (placed in zone)', os.path.join(args.out, 'success_vs_demos.png'))
    plot_vs_demos(agg, 'place_given_handover', 'Placement success given handover',
                  os.path.join(args.out, 'place_given_handover_vs_demos.png'))
    plot_vs_demos(agg, 'handover_rate', 'Handover rate', os.path.join(args.out, 'handover_vs_demos.png'))
    max_demos = max(r['demos'] for r in runs)
    plot_stage_funnel(agg, max_demos, os.path.join(args.out, f'stages_n{max_demos}.png'))
    plot_success_by_target(runs, max_demos, os.path.join(args.out, f'success_by_target_n{max_demos}.png'))

    print(f'\n{"method":8} {"demos":>5}  {"success (seen / unseen)":>28}  {"place|handover (seen / unseen)":>34}')
    fmt = lambda v: '  -  ' if v[0] is None else f'{v[0]:.2f}±{v[1]:.2f}'
    for method in METHODS:
        for demos in [10, 25, 50, 100]:
            if (method, demos, 'all') not in agg:
                continue
            tr, ho = agg[(method, demos, 'train_region')], agg[(method, demos, 'held_out')]
            print(f'{method:8} {demos:>5}  {fmt(tr["success_rate"]):>13} / {fmt(ho["success_rate"]):<13}'
                  f'  {fmt(tr["place_given_handover"]):>16} / {fmt(ho["place_given_handover"]):<16}')
    chunk_methods = sorted({r['method'] for r in runs if chunk_of(r['method']) is not None}, key=chunk_of)
    if plot_vs_chunk(agg, os.path.join(args.out, 'success_vs_chunk.png')):
        print(f'\nChunk-size experiment (100 demos), success seen / unseen and handover seen / unseen:')
        for m in chunk_methods:
            if (m, 100, 'all') in agg:
                tr, ho = agg[(m, 100, 'train_region')], agg[(m, 100, 'held_out')]
                print(f'{m:8} {fmt(tr["success_rate"]):>13} / {fmt(ho["success_rate"]):<13}'
                      f'  {fmt(tr["handover_rate"]):>13} / {fmt(ho["handover_rate"]):<13}  seeds={tr["success_rate"][2]}')
    compare_best_last(args.ckpt_root, args.out)
    print(f'\nWrote runs.csv, summary.csv and plots to {args.out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_root', type=str, default='../ckpts')
    parser.add_argument('--out', type=str, default='../results')
    main(parser.parse_args())
