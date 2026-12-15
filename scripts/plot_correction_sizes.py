"""Histogram of the learned correction sizes ||d|| for trained items in one trainable-delta checkpoint.

Usage (from the repo root):
    python scripts/plot_correction_sizes.py --run-dir scripts/checkpoints/<run id>
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

BLUE, ORANGE = '#257de0', '#f47230'  # categorical slots 1 and 2
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'


def style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=10, left=False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def panel(ax, sizes, bins, cap, title, cap_label_side):
    ax.hist(sizes, bins=bins, color=BLUE, edgecolor='white', linewidth=0.6)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.12)
    ax.axvline(cap, ymax=0.95, color=ORANGE, linewidth=2.5)
    label = f'Cap: {cap:g}'
    ax.text(cap, top * 1.0, f'{label}  ' if cap_label_side == 'right' else f'  {label}',
            color=TEXT, fontsize=10, ha=cap_label_side, va='top')
    ax.set_title(title, loc='left', color=TEXT, fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Correction size ‖d‖', color=TEXT_2, fontsize=10)
    ax.set_ylabel('Number of trained items', color=TEXT_2, fontsize=10)
    style(ax)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--max-norm', type=float, default=0.5)
    parser.add_argument('--out', default='images/correction_sizes.png')
    parser.add_argument('--dataset-label', default='Beauty')
    args = parser.parse_args()

    ckpt = sorted(glob.glob(os.path.join(args.run_dir, 'recommender', '*.ckpt')))[-1]
    state = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
    sizes = state['model.delta_embedding.weight'][1:].norm(dim=1).numpy()  # row 0 is padding
    cap = args.max_norm
    near_cap = (sizes >= cap - 0.001).mean()
    lo = np.floor(sizes.min() * 100) / 100

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    panel(left, sizes, np.linspace(0, cap, 51), cap, 'Full range: no small corrections', 'right')
    panel(right, sizes, np.linspace(lo, cap, int(round((cap - lo) / 0.001)) + 1), cap,
          f'Zoom on {lo:.2f}–{cap:g}', 'right')
    right.text(cap - 0.0015, right.get_ylim()[1] * 0.80,
               f'{near_cap:.0%} of items\nwithin 0.001 of the cap',
               color=TEXT, fontsize=10, ha='right', va='top')

    fig.suptitle(
        f'Almost every learned correction is pushed to the size cap ({cap:g})',
        x=0.01, ha='left', color=TEXT, fontsize=14, fontweight='bold',
    )
    fig.text(
        0.01, 0.005,
        f'{args.dataset_label}, SASRec with trainable delta, one checkpoint. {len(sizes):,} trained items; '
        f'sizes range {sizes.min():.3f}–{sizes.max():.3f}. Bins: 0.01 (left), 0.001 (right).',
        color=TEXT_2, fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=3)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, facecolor='white')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
