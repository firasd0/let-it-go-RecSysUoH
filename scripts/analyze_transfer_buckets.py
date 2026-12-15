"""Why does nearest-neighbour delta transfer work? Break the test result down by how similar each
new item is to its nearest trained item (cosine, in the model's content space), and by whether that
nearest trained item is already in the user's history.

Compares zero correction (the paper) with transfer (copy the nearest trained item's correction,
set to size 0.5, as in the final test) on every seed of a multirun, in the paper's setting
(new items can be recommended and stay in users' histories).

Usage (from the repo root):
    python scripts/analyze_transfer_buckets.py --multirun-dir scripts/multirun/2026-12-15/12-19-46
"""

import argparse
import os
import pickle
import sys
import warnings

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.dirname(__file__))

import numpy as np
import polars as pl
import torch
from lightning import Trainer
from omegaconf import OmegaConf

from eval_cold_delta import cold_deltas, find_checkpoint, load_model
from source.dataset import load_data
from source.embedding_manager import EmbeddingManager
from source.winter.evaluation import ColdStartEvaluationPipeline
from source.winter.recommender import ColdStartSequentialRecommender

VARIANTS = ('zero', 'knn1-s0.5')


def per_user_hits(model, config, test, gt):
    recommender = ColdStartSequentialRecommender(
        model, remove_seen=config.recommender.remove_seen,
        metrics=config.recommender.metrics, topk=config.recommender.topk,
    )
    recommender.recommend_cold_items = True
    trainer = Trainer(accelerator='cpu', devices=1, logger=False, enable_progress_bar=False,
                      enable_model_summary=False)
    pipeline = ColdStartEvaluationPipeline(recommender, trainer, test, gt, num_workers=0)
    recs = pl.concat(trainer.predict(recommender, dataloaders=pipeline._build_dataloader(test)))
    recs = recs.with_columns(pl.col('user_id').cast(gt.schema['user_id']))
    hits = recs.join(gt.select('user_id', 'item_id'), on=['user_id', 'item_id'], how='inner')
    return gt.select('user_id').with_columns(hit=pl.col('user_id').is_in(hits['user_id']))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--multirun-dir', required=True)
    parser.add_argument('--buckets', type=int, default=4)
    args = parser.parse_args()

    run_dirs = sorted(
        (os.path.join(args.multirun_dir, d) for d in os.listdir(args.multirun_dir)
         if os.path.isfile(os.path.join(args.multirun_dir, d, 'run.log'))),
        key=lambda p: int(os.path.basename(p)) if os.path.basename(p).isdigit() else p,
    )
    rows = []

    for run_dir in run_dirs:
        config = OmegaConf.load(os.path.join(run_dir, '.hydra', 'config.yaml'))
        ckpt = find_checkpoint(os.path.join(run_dir, 'run.log'))
        model = load_model(config, ckpt)
        manager = EmbeddingManager.load(os.path.join(os.path.dirname(os.path.dirname(ckpt)), 'embedding_manager.pkl'))
        cold = torch.tensor(manager.transform(np.load(config.dataset.item_embeddings.cold))).float()

        n = config.model.num_items + 1
        warm_item = model.item_embedding.weight[:n].detach().clone()
        warm_delta = model.delta_embedding.weight[:n].detach().clone()

        # Nearest trained item of each new item (ids: trained 1..num_items, new num_items+1..)
        sims = cold @ warm_item[1:].T
        best_sim, best_idx = sims.max(dim=1)
        nearest = pl.DataFrame({
            'item_id': np.arange(n, n + len(cold)),
            'nn_sim': best_sim.numpy(),
            'nn_item': best_idx.numpy() + 1,
        })

        test = load_data(config.dataset.test_filepath)
        gt = load_data(config.dataset.gt_filepath)
        cold_gt = gt.filter(pl.col('is_cold')).select('user_id', 'item_id').join(nearest, on='item_id')
        history = test.join(gt.select('user_id', gt_time='timestamp'), on='user_id').filter(
            pl.col('timestamp') <= pl.col('gt_time')
        ).join(gt.select('user_id', gt_item='item_id'), on='user_id').filter(pl.col('item_id') != pl.col('gt_item'))
        in_history = cold_gt.join(
            history.select('user_id', nn_item='item_id').unique(), on=['user_id', 'nn_item'], how='semi'
        )['user_id']
        cold_gt = cold_gt.with_columns(nn_in_history=pl.col('user_id').is_in(in_history))

        for variant in VARIANTS:
            delta = cold_deltas(variant, warm_item[1:], warm_delta[1:], cold, config.max_delta_norm)
            model.set_pretrained_item_embeddings(
                item_embeddings=torch.vstack([warm_item, cold]),
                delta_embeddings=torch.vstack([warm_delta, delta]),
                add_padding_embedding=False,
            )
            hits = per_user_hits(model, config, test, gt)
            rows.append(cold_gt.join(hits, on='user_id').with_columns(
                seed=pl.lit(config.seed), variant=pl.lit(variant)
            ))
        print(f'seed {config.seed} done', flush=True)

    data = pl.concat(rows)
    out = os.path.join(args.multirun_dir, 'transfer_buckets_per_user.csv')
    data.write_csv(out)

    # Buckets: quantiles of nearest-neighbour similarity over the test rows (seed of the first run),
    # so every bucket holds about the same number of test users
    first = data.filter((pl.col('seed') == data['seed'][0]) & (pl.col('variant') == 'zero'))
    edges = np.quantile(first['nn_sim'].to_numpy(), np.linspace(0, 1, args.buckets + 1))
    edges[0], edges[-1] = -1.0, 1.0001
    labels = [f'{edges[i]:.3f}–{edges[i + 1]:.3f}' if 0 < i < args.buckets - 1 else
              (f'< {edges[1]:.3f}' if i == 0 else f'≥ {edges[i]:.3f}') for i in range(args.buckets)]
    data = data.with_columns(
        bucket=pl.col('nn_sim').cut(list(edges[1:-1]), labels=[f'{i + 1}: {l}' for i, l in enumerate(labels)],
                                    left_closed=True).cast(pl.Utf8)
    )

    num_seeds = data['seed'].n_unique()
    pl.Config.set_tbl_rows(50)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)

    def table(by):
        per_seed = data.group_by([by, 'variant', 'seed']).agg(
            pl.col('hit').sum().cast(pl.Int64).alias('hits'), pl.len().cast(pl.Int64).alias('users'))
        wide = per_seed.pivot(on='variant', index=[by, 'seed'], values='hits').join(
            per_seed.filter(pl.col('variant') == 'zero').select(by, 'seed', 'users'), on=[by, 'seed'])
        return wide.group_by(by).agg(
            pl.col('users').first().alias('test users'),
            pl.col('zero').mean().round(1).alias('hits zero'),
            pl.col('knn1-s0.5').mean().round(1).alias('hits transfer'),
            (pl.col('knn1-s0.5') - pl.col('zero')).mean().round(1).alias('gain'),
            (pl.col('zero') / pl.col('users')).mean().round(4).alias('HR@10 zero'),
            (pl.col('knn1-s0.5') / pl.col('users')).mean().round(4).alias('HR@10 transfer'),
            (pl.col('knn1-s0.5') > pl.col('zero')).sum().alias('seeds better'),
            (pl.col('knn1-s0.5') < pl.col('zero')).sum().alias('seeds worse'),
        ).join(concentration(by), on=by).sort(by)

    def concentration(by):
        # Gain per new item, summed over seeds: how many items carry the bucket's gain?
        g = data.group_by([by, 'item_id', 'variant']).agg(pl.col('hit').sum().cast(pl.Int64))
        g = g.pivot(on='variant', index=[by, 'item_id'], values='hit').with_columns(
            gain=(pl.col('knn1-s0.5') - pl.col('zero')) / num_seeds)
        return g.group_by(by).agg(
            pl.len().alias('new items'),
            (pl.col('gain') > 0).sum().alias('items gaining'),
            (pl.col('gain') < 0).sum().alias('items losing'),
            pl.col('gain').max().round(1).alias('largest item gain'),
        )

    print(f'\nBy similarity of the answer item to its nearest trained item (mean over {num_seeds} seeds):')
    print(table('bucket'))
    print('\nBy whether that nearest trained item is already in the user\'s history:')
    print(table('nn_in_history'))
    print('\nBoth together:')
    data = data.with_columns(group=pl.format('{} | in history: {}', 'bucket', 'nn_in_history'))
    print(table('group'))

    # Closest pairs, by Amazon product ID, to look up by hand (amazon.com/dp/<ASIN>)
    data_dir = os.path.dirname(config.dataset.train_filepath)
    cold_asin = {v: k for k, v in pickle.load(open(os.path.join(data_dir, 'item2index_cold.pkl'), 'rb')).items()}
    warm_asin = {v: k for k, v in pickle.load(open(os.path.join(data_dir, 'item2index_warm.pkl'), 'rb')).items()}
    items = first.group_by('item_id').agg(pl.col('nn_sim').first(), pl.col('nn_item').first(), pl.len().alias('test users'))
    for title, frame in (('Most similar', items.sort('nn_sim', descending=True).head(8)),
                         ('Least similar', items.sort('nn_sim').head(4))):
        print(f'\n{title} pairs (new ASIN -> nearest trained ASIN, cosine):')
        for row in frame.iter_rows(named=True):
            print(f'  {cold_asin.get(row["item_id"], "?"):12s} -> {warm_asin.get(row["nn_item"], "?"):12s} '
                  f'{row["nn_sim"]:.3f}  ({row["test users"]} test users)')
    print(f'\nSaved per-user rows to {out}')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    main()
