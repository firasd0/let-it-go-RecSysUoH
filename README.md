# Let It Go? Not Quite: Addressing Item Cold Start in Sequential Recommendations with Content-Based Initialization

> **About this fork.** This repository reproduces the paper on the Beauty dataset and extends it with
> *nearest-neighbour delta transfer*, a fix for the paper's weakest case (new items on Beauty).
> Everything up to [Data Availability](#data-availability) is the original authors' text.
> The reproduction and the extension are described in
> [Extension: nearest-neighbour delta transfer](#extension-nearest-neighbour-delta-transfer).

![graphical_abstract](images/graphical_abstract.png)

### Abstract

Many sequential recommender systems suffer from the cold start problem, where items with few or no interactions cannot be effectively used by the model due to the absence of a trained embedding. Content-based approaches, which leverage item metadata, are commonly used in such scenarios. One possible way is to use embeddings derived from content features such as textual descriptions as initialization for the model embeddings. However, directly using frozen content embeddings often results in suboptimal performance, as they may not fully adapt to the recommendation task. On the other hand, fine-tuning these embeddings can degrade performance for cold-start items, as item representations may drift far from their original structure after training.

We propose a novel approach to address this limitation. Instead of fully freezing the content embeddings or fine-tuning them extensively, we introduce a small trainable delta to frozen embeddings that enables the model to adapt item representations without letting them go too far from their original semantic structure. This approach demonstrates consistent improvements across multiple datasets and modalities, including e-commerce datasets with textual descriptions and a music dataset with audio-based representation.

### Experiments

We use [hydra](https://hydra.cc/) to manage experiments. Example configuration files can be found in the `configs/` directory.

To run the experiments, use the following commands:

```bash
# SASRec
python run.py dataset=<DATASET>

# SASRec with content initialization
python run.py dataset=<DATASET> use_pretrained_item_embeddings=True

# SASRec with trainable delta
python run.py dataset=<DATASET> use_pretrained_item_embeddings=True train_delta=True
```

To run all experiments on multiple random seeds, use the provided script:

```bash
bash run.sh <DATASET>
```

**Note:** by default, $\delta_{\text{max}}$ is set to 0.5. You can easily specify a different value using the `max_delta_norm` argument.  

Keep in mind that the higher the value, the more the learned item embeddings deviate from the original content embeddings.  

The overall relationship is described by the following expression:

$$
\min_{\theta} \mathrm{sim}(\mathbf{c}^i, \mathbf{e}^i) = \sqrt{1 - \delta_i^2}
$$

where:
- $\mathbf{c}^i$ is the original content embedding,  
- $\mathbf{e}^i = \mathbf{c}^i + \mathbf{d}^i$ is the adjusted item embedding,  
- $\mathbf{d}^i$ is the correction vector with $\|\mathbf{d}^i\| = \delta_i$, where $0 < \delta_i \leq \delta_{\text{max}}$,  
- $\theta$ is the angle between the vectors $\mathbf{c}^i$ and $\mathbf{d}^i$.


### Results
| Model | Metric | Amazon‑M2 (Cold) | Amazon‑M2 (Warm) | Amazon‑M2 (Total) | Beauty (Cold) | Beauty (Warm) | Beauty (Total) | Zvuk (Cold) | Zvuk (Warm) | Zvuk (Total) |
|-------|--------|------------------|------------------|-------------------|---------------|---------------|----------------|-------------|-------------|--------------|
| **Baseline** | NDCG@10 | 0.3124 ± 0.0000 | 0.2320 ± 0.0000 | 0.2376 ± 0.0000 | 0.0217 ± 0.0000 | 0.0241 ± 0.0000 | 0.0235 ± 0.0000 | 0.0064 ± 0.0000 | 0.0000 ± 0.0000 | 0.0008 ± 0.0000 |
| **Baseline** | HR@10   | 0.4540 ± 0.0000 | 0.3829 ± 0.0000 | 0.3879 ± 0.0000 | 0.0428 ± 0.0000 | 0.0438 ± 0.0000 | 0.0436 ± 0.0000 | 0.0091 ± 0.0000 | 0.0000 ± 0.0000 | 0.0012 ± 0.0000 |
| **SASRec** | NDCG@10 | 0.0000 ± 0.0000 | 0.4375 ± 0.0017 | 0.4067 ± 0.0016 | 0.0000 ± 0.0000 | 0.0432 ± 0.0009 | 0.0325 ± 0.0007 | 0.0000 ± 0.0000 | 0.0627 ± 0.0014 | 0.0548 ± 0.0012 |
| **SASRec** | HR@10   | 0.0000 ± 0.0000 | 0.6100 ± 0.0026 | 0.5670 ± 0.0024 | 0.0000 ± 0.0000 | 0.0722 ± 0.0014 | 0.0542 ± 0.0010 | 0.0000 ± 0.0000 | 0.0940 ± 0.0029 | 0.0821 ± 0.0025 |
| **SASRec with<br>content initialization** | NDCG@10 | 0.2973 ± 0.0096 | 0.4483 ± 0.0009 | 0.4377 ± 0.0003 | 0.0184 ± 0.0023 | 0.0527 ± 0.0012 | 0.0442 ± 0.0014 | 0.0135 ± 0.0018 | 0.0577 ± 0.0015 | 0.0521 ± 0.0014 |
| **SASRec with<br>content initialization** | HR@10   | 0.4345 ± 0.0154 | 0.6196 ± 0.0016 | 0.6066 ± 0.0009 | 0.0318 ± 0.0041 | 0.0884 ± 0.0021 | 0.0743 ± 0.0024 | 0.0227 ± 0.0031 | 0.0882 ± 0.0017 | 0.0799 ± 0.0017 |
| **SASRec with<br>trainable delta (our)** | NDCG@10 | 0.3587 ± 0.0004 | 0.4458 ± 0.0016 | 0.4397 ± 0.0015 | 0.0224 ± 0.0039 | 0.0537 ± 0.0012 | 0.0459 ± 0.0019 | 0.0212 ± 0.0020 | 0.0603 ± 0.0019 | 0.0553 ± 0.0017 |
| **SASRec with<br>trainable delta (our)** | HR@10   | 0.5085 ± 0.0049 | 0.6168 ± 0.0020 | 0.6092 ± 0.0016 | 0.0382 ± 0.0075 | 0.0915 ± 0.0023 | 0.0782 ± 0.0034 | 0.0344 ± 0.0024 | 0.0940 ± 0.0021 | 0.0865 ± 0.0020 |

**Table 1.** Experimental results on Amazon-M2, Beauty, and Zvuk datasets.

![ndcg10_vs_delta](images/ndcg10_vs_delta.png)
**Figure 1.** NDCG@10 as a function of $\delta_{\text{max}}$ (Amazon-M2).

![ndcg10_low_frequency_items](images/ndcg10_low_frequency_items.png)
**Figure 2.** Model performance on low-frequency items (Amazon-M2). Absolute metric values for each model (left) and corresponding values relative to the original SASRec model (right).

### Data Availability
The processed datasets and embeddings are available on [Google Drive](https://drive.google.com/drive/folders/1Xq6CsBxf5R8_yKram9qUQvyzVt5FOyIN?usp=sharing).

---

## Extension: nearest-neighbour delta transfer

All results in this section are on **Beauty**, with SASRec plus trainable delta ($\delta_{\text{max}} = 0.5$), 5 seeds (42, 221, 451, 934, 1984), and the paper's evaluation setting unless stated otherwise. HR@10 here is the `Recall@10` column of the results files, since every test user has one correct next item.

### Motivation

In Table 1, the content-based KNN baseline beats trainable delta on Beauty's new (cold) items: HR@10 0.043 vs 0.038. Trained items are scored with their content embedding plus a learned correction $\mathbf{d}^i$. New items get content only, because their correction is set to zero (`add_cold_item_embeddings` in `scripts/run.py`).

Training moves trained items in **direction**, not size (Figure 3). Their vectors keep about the same length as new items' (median 0.99 vs 1.00), but each is turned about 29° away from its content (median cosine 0.87). New items stay exactly on their content vector. The size cap is also binding: 93% of learned corrections sit within 0.001 of $\delta_{\text{max}} = 0.5$ (Figure 4).

![vector_size_trained_vs_new](images/vector_size_trained_vs_new.png)
**Figure 3.** Trained items (content + learned correction) vs new items (content only), one Beauty checkpoint: vector size (left) and cosine similarity to the item's content vector (right).

![correction_sizes](images/correction_sizes.png)
**Figure 4.** Sizes of the learned corrections $\lVert \mathbf{d}^i \rVert$ for trained items, one Beauty checkpoint.

### Method

**Nearest-neighbour delta transfer.** Each new item gets a copy of the learned correction of its nearest trained item, by cosine similarity of the (PCA-reduced, normalised) content embeddings. The change is applied to an already trained model at evaluation time, so no retraining is needed.

### Protocol

1. **Reproduce** trainable delta (5 seeds) and the content KNN baseline on Beauty.
2. **Choose the method on validation data only**, with a *pretend-new* split:
   - Trained items are split into 5 fixed random groups.
   - For one group at a time, those items lose their learned correction and get a candidate correction, computed only from the other 4 groups.
   - Candidates are scored on the 1,933 validation users, none of whom are in training. Each user's last item is the answer, and each user is scored in the group that contains their answer.
   - 27 candidates were tried: copying the nearest item's correction; averaging the corrections of the $k$ nearest items, for $k \in \{3, 5, 10, 20, 50\}$; each with the size kept or set to 0.3, 0.4 or 0.5; plus zero correction, the average correction of all trained items, and each item's own correction (upper bound).
   - The winner is chosen by NDCG@10 averaged over seeds.
3. **Run the test once** with the chosen method, comparing it with zero correction on the same 5 trained models.

The tested run also set each copied correction's size to exactly 0.5 (variant `knn1-s0.5`). This changes it very little, since learned corrections already sit at the cap; on validation, the plain copy and the size-0.5 copy score the same (NDCG@10 0.0455 vs 0.0456). Before this protocol was set up, test results had been looked at for 10-neighbour averages only.

### Results

**Reproduction (Beauty).**

| Model | New-item HR@10 | New-item NDCG@10 | Trained-item HR@10 | All-user HR@10 |
|-------|----------------|------------------|--------------------|----------------|
| Content KNN, paper | 0.043 | 0.022 | 0.044 | 0.044 |
| Content KNN, this fork | 0.0439 | 0.0222 | 0.0470 | 0.0462 |
| Trainable delta, paper | 0.038 ± 0.008 | 0.022 ± 0.004 | 0.092 ± 0.002 | 0.078 ± 0.003 |
| Trainable delta, this fork | 0.0346 ± 0.0061 | 0.0200 ± 0.0028 | 0.0957 ± 0.0027 | 0.0800 ± 0.0028 |

**Table 2.** Reproduction on Beauty. The test set has 4,867 users, 1,253 of whom have a new item as their answer. One hit among those 1,253 changes new-item HR@10 by 0.0008.

**Choosing the method (validation, pretend-new split).**

| Candidate | HR@10 | NDCG@10 | Seeds better than zero |
|-----------|-------|---------|------------------------|
| Item's own learned correction (upper bound) | 0.1301 | 0.0812 ± 0.0012 | 5/5 |
| **Nearest-neighbour delta transfer (chosen)** | **0.0775** | **0.0456 ± 0.0026** | **5/5** |
| Average of 3 nearest | 0.0601 | 0.0366 | 4/5 |
| Zero correction (paper) | 0.0640 | 0.0331 ± 0.0017 | — |
| Average of 10 nearest | 0.0495 | 0.0258 | 0/5 |
| Average correction of all trained items | 0.0459 | 0.0235 | 0/5 |

**Table 3.** Selected rows of the 27 candidates. Averaging over 5 or more neighbours loses to zero on every seed.

**Final test (run once).**

| Model | New-item HR@10 | New-item NDCG@10 | Trained-item HR@10 | All-user HR@10 | All-user NDCG@10 |
|-------|----------------|------------------|--------------------|----------------|------------------|
| Content KNN | 0.0439 | 0.0222 | 0.0470 | 0.0462 | 0.0249 |
| Trainable delta, zero correction (paper) | 0.0346 ± 0.0061 | 0.0200 ± 0.0028 | 0.0957 | 0.0800 | 0.0471 |
| **+ nearest-neighbour delta transfer** | **0.0543 ± 0.0045** | **0.0322 ± 0.0022** | 0.0915 | **0.0819** | **0.0482** |

**Table 4.** Paper setting: new items can be recommended and stay in users' histories.

- **New items improve on every seed:** 68.0 hits on average vs 43.4, out of 1,253 (seeds: 42→67, 56→74, 35→60, 42→73, 42→66).
- **The content KNN baseline (55 hits) is beaten on every seed.**
- **There is a cost on trained items:** trained-item HR@10 drops by 0.0042, because new items now take some top-10 slots. All-user metrics still rise.
- **With new items removed from users' histories,** new-item HR@10 goes from 0.0118 ± 0.0022 to 0.0292 ± 0.0032 (5/5 seeds better), which matches content KNN (0.0279).

### Why it works

| Group of test users | Users | New-item hits: zero → transfer | Gain | Seeds better |
|---------------------|-------|--------------------------------|------|--------------|
| Nearest trained item already in the user's history | 53 (4%) | 4.4 → 19.6 (HR@10 0.083 → 0.370) | +15.2 | 5/5 |
| Nearest trained item not in history | 1,200 | 39.0 → 48.4 (HR@10 0.033 → 0.040) | +9.4 | 5/5 |
| Similarity to nearest trained item < 0.646 | 313 | 6.4 → 18.4 | +12.0 | 5/5 |
| 0.646–0.716 | 313 | 11.2 → 10.8 | −0.4 | 1/5 |
| 0.716–0.803 | 313 | 15.0 → 20.0 | +5.0 | 5/5 |
| ≥ 0.803 | 314 | 10.8 → 18.8 | +8.0 | 5/5 |

**Table 5.** Gain broken down by user group (top) and by similarity quartile (bottom). Hits are means over seeds. Bucket edges come from seed 42.

- **The gain does not grow with content similarity,** so new items are not simply near-duplicates of trained ones.
- **62% of the gain comes from the 4% of users** who already interacted with the new item's nearest trained item.
- **The copied correction carries "which users interact with this item".** The model points such a user towards the neighbour, which is excluded because the user has already seen it. The new item, carrying the neighbour's correction, takes its place.

### Robustness

| Test users included | Mean gain (hits) | Seeds better | New-item HR@10: zero → transfer |
|---------------------|------------------|--------------|---------------------------------|
| All new items | +24.6 | 5/5 | 0.0346 → 0.0543 |
| Without the top gaining item (B00GMWMMOC, 21 users) | +17.4 | 5/5 | 0.0347 → 0.0489 |
| Without the top 3 gaining items | +9.8 | 5/5 | 0.0351 → 0.0431 |

**Table 6.** Total gain when the items with the largest gains are left out. Content KNN was not re-run on these subsets.

- **Breadth:** of the 345 new items that are someone's answer, 59 are hit by either method. 32 of them gain hits and 17 lose some (+33.8 vs −9.2 hits per seed).
- **The in-history group stays positive on 5/5 seeds** without the top 3 items (+5.8).
- **The other 1,200 users' gain is less robust:** +5.2 on 4/5 seeds without the top item.

### Limitations

- **Only one dataset** (Beauty). Amazon-M2 and Zvuk are not yet tested.
- **Small groups:** the in-history effect rests on 53 users and about 13 gaining items.
- **Bucket edges come from seed 42.** Each seed fits its own PCA, so similarities differ slightly between seeds.
- **Trained items lose a little accuracy** (Table 4).
- **Content KNN is a single run** (it has no training and no randomness).
- **No significance test yet:** results are 5 of 5 seeds, without a paired bootstrap over users.

### Reproducing the extension

Download the data from [Google Drive](#data-availability) into `data/`, and point `data_dir` in `configs/main.yaml` at it, or pass `data_dir=<path>` on the command line. On macOS, install `requirements-mac.txt`; `configs/main.yaml` runs on CPU.

```bash
# From scripts/ (Hydra scripts)
cd scripts
# 1. Trainable delta, 5 seeds; writes scripts/multirun/<date>/<time>/
python run.py -m seed=42,221,451,934,1984 dataset=beauty \
    use_pretrained_item_embeddings=True train_delta=True trainer.max_epochs=100
# 2. Content KNN baseline (no training)
python run_knn.py dataset=beauty
cd ..

# From the repo root
MR=scripts/multirun/<date>/<time>    # folder from step 1
# 3. Choose the method on the pretend-new validation split; writes $MR/pretend_new_choice.txt
python scripts/tune_cold_delta.py --multirun-dir $MR
# 4. Run the test once with the chosen variant
python scripts/eval_cold_delta.py --multirun-dir $MR \
    --variants zero,$(cat $MR/pretend_new_choice.txt) --out $MR/final_test.csv
# 5. Why it works, and robustness
python scripts/analyze_transfer_buckets.py --multirun-dir $MR
python scripts/robustness_transfer.py --per-user $MR/transfer_buckets_per_user.csv
# 6. Figures 3 and 4, from one checkpoint of step 1 (the path is in $MR/<n>/run.log)
python scripts/plot_vector_sizes.py --run-dir scripts/checkpoints/<run id> \
    --cold-embeddings data/beauty/item_embeddings/embeddings_cold.npy
python scripts/plot_correction_sizes.py --run-dir scripts/checkpoints/<run id>
```

| Script | What it does |
|--------|--------------|
| `scripts/run_knn.py` | Content KNN baseline: scores items by similarity to the mean content embedding of the user's history. |
| `scripts/tune_cold_delta.py` | Pretend-new split on validation data; scores all candidates and saves the chosen one. |
| `scripts/eval_cold_delta.py` | Test evaluation of correction variants (`zero`, `mean`, `knn{k}`, `knn{k}-s{size}`) on every seed of a multirun. |
| `scripts/analyze_transfer_buckets.py` | Gain by similarity bucket and by whether the nearest trained item is in the user's history; saves per-user hits. |
| `scripts/robustness_transfer.py` | Gain without the top gaining items, and how many items gain or lose. |
| `scripts/plot_vector_sizes.py`, `scripts/plot_correction_sizes.py` | Figures 3 and 4. |

Run outputs (`multirun/`, `outputs/`, `checkpoints/`) are not committed.
