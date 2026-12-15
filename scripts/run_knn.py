"""Content-based KNN baseline: score items by similarity to the average content
embedding of the user's history. No training. Uses the same embeddings
(standardize + PCA + normalize) and the same evaluation as run.py.

Usage (from the scripts/ folder):
    python run_knn.py dataset=beauty
"""

import logging
import os
import sys

sys.path.append('..')

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from lightning import Trainer, seed_everything
from omegaconf import DictConfig

from source.dataset import load_data
from source.embedding_manager import EmbeddingManager
from source.recommender import HistoryAverageModel
from source.winter.evaluation import ColdStartEvaluationPipeline
from source.winter.recommender import ColdStartSequentialRecommender


@hydra.main(config_path='../configs', config_name='main', version_base=None)
def main(config: DictConfig) -> None:
    seed_everything(config.seed)

    warm = np.load(config.dataset.item_embeddings.warm)
    cold = np.load(config.dataset.item_embeddings.cold)
    manager = EmbeddingManager(
        config.model.embedding_dim,
        reduce=config.model.embedding_dim != warm.shape[1],
        normalize=True,
    )
    warm = torch.tensor(manager.fit_transform(warm)).float()
    cold = torch.tensor(manager.transform(cold)).float()

    model = HistoryAverageModel(
        num_items=config.model.num_items,
        embedding_dim=config.model.embedding_dim,
        max_length=config.model.max_length,
    )
    # Padding row goes first, then warm items, then cold items (same layout as run.py)
    model.set_pretrained_item_embeddings(torch.vstack([warm, cold]), freeze=True)

    recommender = ColdStartSequentialRecommender(
        model,
        remove_seen=config.recommender.remove_seen,
        metrics=config.recommender.metrics,
        topk=config.recommender.topk,
    )
    trainer = Trainer(
        accelerator=config.trainer.get('accelerator', 'auto'),
        devices=config.trainer.devices,
        logger=False,
    )

    results = ColdStartEvaluationPipeline(
        recommender,
        trainer,
        load_data(config.dataset.test_filepath),
        load_data(config.dataset.gt_filepath),
        num_workers=config.get('num_workers', 128),
    ).run()
    logging.info(f'Results:\n{results}')

    results_path = os.path.join(HydraConfig.get().runtime.output_dir, 'results.csv')
    results.write_csv(results_path)
    logging.info(f'Saved results to {results_path}.')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
