"""Compare trained items (content + learned correction) with new items (content only)
in one trainable-delta checkpoint: vector size, and angle to the content vector.

Usage (from the repo root):
    python scripts/plot_vector_sizes.py \
        --run-dir scripts/checkpoints/<run id> \
        --cold-embeddings data/beauty/item_embeddings/embeddings_cold.npy \
        --out images/vector_size_trained_vs_new.png
"""

import argparse
import glob
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import matplotlib.pyplot as plt
import numpy as np
import torch

from source.embedding_manager import EmbeddingManager

BLUE, ORANGE = '#257de0', '#f47230'  # categorical slots 1 and 2
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'


def load_vectors(run_dir: str, cold_path: str):
    ckpt = sorted(glob.glob(os.path.join(run_dir, 'recommender', '*.ckpt')))[-1]
    state = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
    content = state['model.item_embedding.weight'][1:]  # row 0 is padding
    final = content + state['model.delta_embedding.weight'][1:]

    manager = EmbeddingManager.load(os.path.join(run_dir, 'embedding_manager.pkl'))
    cold = torch.tensor(manager.transform(np.load(cold_path))).float()

    trained_size = final.norm(dim=1).numpy()
    trained_cos = torch.nn.functional.cosine_similarity(content, final).numpy()
    new_size = cold.norm(dim=1).numpy()
    return trained_size, trained_cos, new_size


def style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=10, left=False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def panel(ax, values, bins, new_value, title, xlabel, new_label, trained_label, new_side, trained_x, trained_ha):
    ax.hist(values, bins=bins, color=BLUE, edgecolor='white', linewidth=0.6)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.12)
    ax.axvline(new_value, ymax=0.95, color=ORANGE, linewidth=2.5)
    pad = '  '
    ax.text(
        new_value, top * 1.0, '\n'.join(pad + line if new_side == 'left' else line + pad for line in new_label.split('\n')),
        color=TEXT, fontsize=10, va='top', ha=new_side,
    )
    ax.text(trained_x, top * 1.0, trained_label, color=TEXT, fontsize=10, ha=trained_ha, va='top')
    ax.set_title(title, loc='left', color=TEXT, fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel('Number of items', color=TEXT_2, fontsize=10)
    style(ax)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--cold-embeddings', required=True)
    parser.add_argument('--out', default='images/vector_size_trained_vs_new.png')
    parser.add_argument('--dataset-label', default='Beauty')
    args = parser.parse_args()

    trained_size, trained_cos, new_size = load_vectors(args.run_dir, args.cold_embeddings)
    n_trained, n_new = len(trained_size), len(new_size)
    angle = np.degrees(np.arccos(np.median(trained_cos)))

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    panel(
        left,
        trained_size,
        bins=np.linspace(0.8, 1.2, 41),
        new_value=float(np.median(new_size)),
        title='Size: the same',
        xlabel='Vector size (length)',
        new_label=f'New items: all {np.median(new_size):.2f}',
        trained_label=f'Trained items:\nmedian {np.median(trained_size):.2f}',
        new_side='left',
        trained_x=0.80,
        trained_ha='left',
    )
    panel(
        right,
        trained_cos,
        bins=np.linspace(0.85, 1.0, 46),
        new_value=1.0,
        title='Direction: different',
        xlabel='Cosine similarity to the item’s content vector (1 = same direction)',
        new_label='New items: all 1.00\n(no correction)',
        trained_label=f'  Trained items: median {np.median(trained_cos):.2f}\n  (turned ≈{angle:.0f}° from content)',
        new_side='right',
        trained_x=float(np.median(trained_cos)) + 0.006,
        trained_ha='left',
    )
    fig.suptitle(
        'Training turns every item away from its content; new items are left behind',
        x=0.01, ha='left', color=TEXT, fontsize=14, fontweight='bold',
    )
    fig.text(
        0.01, 0.005,
        f'{args.dataset_label}, SASRec with trainable delta (max correction size 0.5), one checkpoint. '
        f'{n_trained:,} trained items, {n_new:,} new items.',
        color=TEXT_2, fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=3)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, facecolor='white')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
