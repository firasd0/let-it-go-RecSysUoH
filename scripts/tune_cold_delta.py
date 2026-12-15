"""Choose how to fill in new items' corrections WITHOUT touching the test set.

Pretend-new split: trained items are split into folds. For the items of one fold, the learned
correction is removed and replaced by a variant (computed only from the other folds' items).
Each variant is scored on the validation users (their last item is the answer), with each user
scored in the fold that contains their answer. Every trained checkpoint of a multirun is used,
and the variant with the best mean score over seeds is chosen.

Variants: zero, mean, true (the item's own learned correction: best case, not a candidate),
and knn{k} / knn{k}-s{size} for every k in --ks and size in --sizes.

Usage (from the repo root):
    python scripts/tune_cold_delta.py --multirun-dir scripts/multirun/2026-12-15/12-19-46
"""

import argparse
import os
import sys
import warnings

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.dirname(__file__))

import numpy as np
import polars as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from eval_cold_delta import cold_deltas, find_checkpoint, load_model
from source.dataset import TestCausalDataset, load_data


def grid(ks, sizes):
    variants = ['zero', 'mean', 'true']
    for k in ks:
        for size in sizes:
            variants.append(f'knn{k}' if size == 'none' else f'knn{k}-s{size}')
    return variants


@torch.no_grad()
def score(model, batches, fold_of_label, fold, remove_seen=True, k=10):
    """HR@k and NDCG@k summed over the validation users whose answer is in `fold`."""
    hits, ndcg, users = 0.0, 0.0, 0
    for batch in batches:
        labels = batch['labels']
        mask = fold_of_label[labels] == fold
        if not mask.any():
            continue
        logits = model(batch['inputs'], batch['padding_mask'])[:, -1, :]
        if remove_seen:
            for i, seen in enumerate(batch['history']):
                logits[i, seen] = -torch.inf
        logits[:, 0] = -torch.inf  # padding
        top = logits.topk(k, dim=1).indices
        match = (top == labels[:, None]) & mask[:, None]
        rank = match.float().argmax(dim=1)
        hit = match.any(dim=1)
        hits += hit.sum().item()
        ndcg += (hit.float() / torch.log2(rank.float() + 2)).sum().item()
        users += mask.sum().item()
    return hits, ndcg, users


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--multirun-dir', required=True)
    parser.add_argument('--ks', default='1,3,5,10,20,50')
    parser.add_argument('--sizes', default='none,0.3,0.4,0.5', help="'none' = plain average")
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--select-by', choices=['NDCG@10', 'HR@10'], default='NDCG@10')
    parser.add_argument('--max-runs', type=int, default=None, help='for a quick check only')
    args = parser.parse_args()

    variants = grid([int(k) for k in args.ks.split(',')], args.sizes.split(','))
    run_dirs = sorted(
        (os.path.join(args.multirun_dir, d) for d in os.listdir(args.multirun_dir)
         if os.path.isfile(os.path.join(args.multirun_dir, d, 'run.log'))),
        key=lambda p: int(os.path.basename(p)) if os.path.basename(p).isdigit() else p,
    )[: args.max_runs]
    rows = []

    for run_dir in run_dirs:
        config = OmegaConf.load(os.path.join(run_dir, '.hydra', 'config.yaml'))
        model = load_model(config, find_checkpoint(os.path.join(run_dir, 'run.log'))).eval()
        num_items = config.model.num_items
        content = model.item_embedding.weight.detach().clone()  # row 0 = padding
        learned = model.delta_embedding.weight.detach().clone()

        # Same item folds for every checkpoint, so seeds are compared on the same split
        fold_of_item = torch.full((num_items + 1,), -1, dtype=torch.long)
        fold_of_item[1:] = torch.from_numpy(
            np.random.default_rng(args.split_seed).permutation(num_items) % args.folds
        )

        val = TestCausalDataset(
            load_data(config.dataset.val_filepath), add_labels=True, max_length=config.model.max_length
        )
        batches = list(DataLoader(val, batch_size=256, shuffle=False, collate_fn=val.collate_fn))
        n_val = len(val)

        for variant in variants:
            hits = ndcg = users = 0
            for fold in range(args.folds):
                held = (fold_of_item == fold).nonzero().squeeze(1)
                pool = (fold_of_item >= 0) & (fold_of_item != fold)
                delta = learned.clone()
                if variant != 'true':
                    delta[held] = cold_deltas(
                        variant, content[pool], learned[pool], content[held], config.max_delta_norm
                    )
                model.delta_embedding.weight.data.copy_(delta)
                h, g, u = score(model, batches, fold_of_item, fold, config.recommender.remove_seen)
                hits, ndcg, users = hits + h, ndcg + g, users + u
            model.delta_embedding.weight.data.copy_(learned)
            assert users == n_val, f'{users} scored vs {n_val} validation users'
            rows.append(dict(seed=config.seed, variant=variant, users=users,
                             **{'HR@10': hits / users, 'NDCG@10': ndcg / users}))
            print(f'seed {config.seed:5d}  {variant:12s}  HR@10 {hits / users:.4f}  NDCG@10 {ndcg / users:.4f}',
                  flush=True)

    results = pl.DataFrame(rows)
    out = os.path.join(args.multirun_dir, 'pretend_new_tuning.csv')
    results.write_csv(out)

    zero = results.filter(pl.col('variant') == 'zero').select('seed', zero_ndcg='NDCG@10', zero_hr='HR@10')
    summary = (
        results.join(zero, on='seed')
        .group_by('variant', maintain_order=True)
        .agg(
            pl.col('HR@10').mean().round(4), pl.col('NDCG@10').mean().round(4),
            pl.col('NDCG@10').std().round(4).alias('NDCG sd'),
            (pl.col('NDCG@10') > pl.col('zero_ndcg')).sum().alias('seeds better (NDCG)'),
        )
        .sort(args.select_by, descending=True)
    )
    pl.Config.set_tbl_rows(100)
    print(f'\nPretend-new split, validation users ({n_val}), mean over {len(run_dirs)} seeds:')
    print(summary)

    candidates = summary.filter(pl.col('variant') != 'true')
    choice = candidates['variant'][0]
    with open(os.path.join(args.multirun_dir, 'pretend_new_choice.txt'), 'w') as file:
        file.write(choice + '\n')
    print(f'\nSaved {out}')
    print(f'Chosen by {args.select_by}: {choice}  (saved to pretend_new_choice.txt)')
    print('Final test, run once:')
    print(f'  python scripts/eval_cold_delta.py --multirun-dir {args.multirun_dir} '
          f'--variants zero,{choice} --out {os.path.join(args.multirun_dir, "final_test.csv")}')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    main()
