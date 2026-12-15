"""Give new (cold) items a correction at evaluation time, without retraining, and compare
against the paper's zero correction on the same trained checkpoints.

Variants:
    zero          the paper: new items get no correction
    mean          every new item gets the average correction of all trained items
    knn{k}        average correction of the k trained items nearest in content (cosine)
    knn{k}-scaled the same, rescaled to the max correction size (most learned ones sit there)
    knn{k}-s{x}   the same, rescaled to size x, e.g. knn10-s0.4

Usage (from the repo root):
    python scripts/eval_cold_delta.py --multirun-dir scripts/multirun/2026-12-15/12-19-46
"""

import argparse
import logging
import os
import re
import sys
import warnings

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import polars as pl
import torch
from lightning import Trainer
from omegaconf import OmegaConf

from source.dataset import load_data
from source.embedding_manager import EmbeddingManager
from source.winter.evaluation import ColdStartEvaluationPipeline
from source.winter.recommender import ColdStartSequentialRecommender, SASRecModelWithTrainableDelta


def find_checkpoint(run_log: str) -> str:
    with open(run_log) as file:
        match = re.search(r'Loaded checkpoint from (.+\.ckpt)', file.read())
    if match is None:
        raise RuntimeError(f'No checkpoint path in {run_log}')
    return match.group(1)


def load_model(config, ckpt_path: str) -> SASRecModelWithTrainableDelta:
    model = SASRecModelWithTrainableDelta(
        num_items=config.model.num_items,
        embedding_dim=config.model.embedding_dim,
        num_blocks=config.model.num_blocks,
        num_heads=config.model.num_heads,
        intermediate_dim=config.model.embedding_dim,  # as in run.py
        p=config.model.p,
        max_length=config.model.max_length,
        max_delta_norm=config.max_delta_norm,
    )
    model.set_pretrained_item_embeddings(
        torch.zeros(config.model.num_items, config.model.embedding_dim), add_padding_embedding=True
    )
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict({k.removeprefix('model.'): v for k, v in state.items()})
    return model


def cold_deltas(variant: str, warm_content, warm_delta, cold_content, max_norm: float):
    if variant == 'zero':
        return torch.zeros_like(cold_content)
    if variant == 'mean':
        return warm_delta.mean(dim=0, keepdim=True).expand_as(cold_content).clone()

    match = re.fullmatch(r'knn(\d+)(?:-(scaled)|-s([0-9.]+))?', variant)
    if match is None:
        raise ValueError(f'Unknown variant {variant}')
    k = int(match.group(1))
    sims = cold_content @ warm_content.T  # all content vectors have size 1, so this is cosine
    neighbours = sims.topk(k, dim=1).indices
    delta = warm_delta[neighbours].mean(dim=1)
    size = max_norm if match.group(2) else (float(match.group(3)) if match.group(3) else None)
    if size is not None:
        delta = delta * (size / delta.norm(dim=1, keepdim=True).clamp_min(1e-12))
    return delta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--multirun-dir', required=True)
    parser.add_argument('--variants', default='zero,mean,knn10,knn10-scaled')
    parser.add_argument('--out', default=None, help='CSV path; default <multirun-dir>/cold_delta_eval.csv')
    args = parser.parse_args()
    variants = args.variants.split(',')

    run_dirs = sorted(
        (os.path.join(args.multirun_dir, d) for d in os.listdir(args.multirun_dir)
         if os.path.isfile(os.path.join(args.multirun_dir, d, 'run.log'))),
        key=lambda p: int(os.path.basename(p)) if os.path.basename(p).isdigit() else p,
    )
    rows = []

    for run_dir in run_dirs:
        config = OmegaConf.load(os.path.join(run_dir, '.hydra', 'config.yaml'))
        ckpt_path = find_checkpoint(os.path.join(run_dir, 'run.log'))
        model = load_model(config, ckpt_path)

        manager_path = os.path.join(os.path.dirname(os.path.dirname(ckpt_path)), 'embedding_manager.pkl')
        manager = EmbeddingManager.load(manager_path)
        cold_content = torch.tensor(
            manager.transform(np.load(config.dataset.item_embeddings.cold))
        ).float()

        n = config.model.num_items + 1  # padding row + warm items
        warm_item = model.item_embedding.weight[:n].detach().clone()
        warm_delta_all = model.delta_embedding.weight[:n].detach().clone()

        test = load_data(config.dataset.test_filepath)
        ground_truth = load_data(config.dataset.gt_filepath)

        for variant in variants:
            delta = cold_deltas(
                variant, warm_item[1:], warm_delta_all[1:], cold_content, config.max_delta_norm
            )
            model.set_pretrained_item_embeddings(
                item_embeddings=torch.vstack([warm_item, cold_content]),
                delta_embeddings=torch.vstack([warm_delta_all, delta]),
                add_padding_embedding=False,
            )
            recommender = ColdStartSequentialRecommender(
                model,
                remove_seen=config.recommender.remove_seen,
                metrics=config.recommender.metrics,
                topk=config.recommender.topk,
            )
            trainer = Trainer(
                accelerator='cpu', devices=1, logger=False, enable_progress_bar=False,
                enable_model_summary=False,
            )
            result = ColdStartEvaluationPipeline(
                recommender, trainer, test, ground_truth, num_workers=config.get('num_workers', 0)
            ).run()
            result = result.with_columns(
                seed=pl.lit(config.seed),
                variant=pl.lit(variant),
                cold_delta_size=pl.lit(float(delta.norm(dim=1).mean())),
            )
            rows.append(result)
            r = result.filter(pl.col('recommend-cold-items') & ~pl.col('filter-cold-items'))
            print(f'seed {config.seed:5d}  {variant:14s}  cold HR@10 {r["cold_Recall@10"][0]:.4f}', flush=True)

    results = pl.concat(rows)
    out = args.out or os.path.join(args.multirun_dir, 'cold_delta_eval.csv')
    results.write_csv(out)
    print(f'Saved {out}')
    summarize(results)


def summarize(results: pl.DataFrame) -> None:
    """Paper setting (new items recommendable, kept in history): mean over seeds, and hits vs zero per seed."""
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    paper = results.filter(pl.col('recommend-cold-items') & ~pl.col('filter-cold-items'))
    if 'zero' not in paper['variant'].unique().to_list():
        return
    zero = paper.filter(pl.col('variant') == 'zero').select('seed', zero_hr='cold_Recall@10')
    joined = paper.join(zero, on='seed')
    print('\nPaper setting, mean over seeds (hits = change in new-item hits vs zero, per seed):')
    print(
        joined.group_by('variant', maintain_order=True).agg(
            pl.col('cold_Recall@10').mean().round(4).alias('new HR@10'),
            pl.col('cold_Recall@10').std().round(4).alias('sd'),
            pl.col('cold_NDCG@10').mean().round(4).alias('new NDCG@10'),
            pl.col('warm_Recall@10').mean().round(4).alias('trained HR@10'),
            pl.col('Recall@10').mean().round(4).alias('all HR@10'),
            (pl.col('cold_Recall@10') - pl.col('zero_hr')).mean().round(4).alias('new HR vs zero'),
            (pl.col('cold_Recall@10') > pl.col('zero_hr')).sum().alias('seeds better'),
            (pl.col('cold_Recall@10') < pl.col('zero_hr')).sum().alias('seeds worse'),
        )
    )


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings('ignore')
    main()
