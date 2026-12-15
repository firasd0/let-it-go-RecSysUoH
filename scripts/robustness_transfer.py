"""Robustness of the transfer gain to a few dominant items, from analyze_transfer_buckets.py output.

1. Total new-item gain per seed with all items, without the top gaining item, and without the top 3
   (top = largest gain summed over seeds). Removing an item drops its test users from both variants.
2. How broad the gain is: per similarity bucket and overall, how many answer items gain, lose,
   stay equal, or are never hit.

Usage (from the repo root):
    python scripts/robustness_transfer.py --per-user scripts/multirun/2026-12-15/12-19-46/transfer_buckets_per_user.csv
"""

import argparse
import os
import pickle

import numpy as np
import polars as pl

ZERO, TRANSFER = 'zero', 'knn1-s0.5'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-user', required=True)
    parser.add_argument('--cold-index', default='data/beauty/processed/item2index_cold.pkl')
    parser.add_argument('--buckets', type=int, default=4)
    args = parser.parse_args()

    data = pl.read_csv(args.per_user)
    asin = {}
    if os.path.exists(args.cold_index):
        asin = {v: k for k, v in pickle.load(open(args.cold_index, 'rb')).items()}
    seeds = sorted(data['seed'].unique().to_list())

    # Gain per item, summed over seeds
    per_item_seed = data.group_by(['item_id', 'seed', 'variant']).agg(pl.col('hit').sum().cast(pl.Int64))
    wide = per_item_seed.pivot(on='variant', index=['item_id', 'seed'], values='hit').with_columns(
        gain=pl.col(TRANSFER) - pl.col(ZERO))
    per_item = wide.group_by('item_id').agg(
        pl.col(ZERO).sum().alias('hits zero (5 seeds)'),
        pl.col(TRANSFER).sum().alias('hits transfer (5 seeds)'),
        pl.col('gain').sum().alias('gain_sum'),
    ).with_columns(gain=pl.col('gain_sum') / len(seeds)).sort('gain_sum', descending=True)
    users = data.filter((pl.col('seed') == seeds[0]) & (pl.col('variant') == ZERO)).group_by('item_id').agg(
        pl.len().alias('test users'), pl.col('nn_sim').first(), pl.col('nn_in_history').sum().alias('users with nn in history'))
    per_item = per_item.join(users, on='item_id', how='left')

    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    print('Top 5 gaining items (gain = mean extra hits per seed):')
    print(per_item.head(5).with_columns(
        asin=pl.col('item_id').replace_strict(asin, default='?', return_dtype=pl.Utf8),
        nn_sim=pl.col('nn_sim').round(3), gain=pl.col('gain').round(1),
    ).select('asin', 'test users', 'users with nn in history', 'nn_sim', 'hits zero (5 seeds)',
             'hits transfer (5 seeds)', 'gain'))

    # 1. Leave-out check
    top = per_item['item_id'].to_list()
    rows = []
    for name, dropped in (('all items', []), ('without top 1', top[:1]), ('without top 3', top[:3])):
        g = wide.filter(~pl.col('item_id').is_in(dropped)).group_by('seed').agg(
            pl.col(ZERO).sum(), pl.col(TRANSFER).sum(), pl.col('gain').sum()).sort('seed')
        n_users = data.filter((pl.col('seed') == seeds[0]) & (pl.col('variant') == ZERO)
                              & ~pl.col('item_id').is_in(dropped)).height
        row = {'case': name, 'test users': n_users}
        row.update({f'seed {s}': int(v) for s, v in zip(g['seed'], g['gain'])})
        row.update({'mean gain': round(g['gain'].mean(), 1), 'seeds better': int((g['gain'] > 0).sum()),
                    'seeds worse': int((g['gain'] < 0).sum()),
                    'HR@10 zero': round(g[ZERO].mean() / n_users, 4),
                    'HR@10 transfer': round(g[TRANSFER].mean() / n_users, 4)})
        rows.append(row)
    print('\nTotal new-item gain (extra hits, transfer - zero), leaving out the top gaining items:')
    print(pl.DataFrame(rows))

    # Same, for the two user groups
    for hist in (True, False):
        sub = data.filter(pl.col('nn_in_history') == hist)
        w = sub.group_by(['item_id', 'seed', 'variant']).agg(pl.col('hit').sum().cast(pl.Int64)).pivot(
            on='variant', index=['item_id', 'seed'], values='hit').with_columns(gain=pl.col(TRANSFER) - pl.col(ZERO))
        out = []
        for name, dropped in (('all', []), ('-top1', top[:1]), ('-top3', top[:3])):
            g = w.filter(~pl.col('item_id').is_in(dropped)).group_by('seed').agg(pl.col('gain').sum())
            out.append(f'{name}: {g["gain"].mean():+.1f} ({int((g["gain"] > 0).sum())}/5 seeds better)')
        print(f'  nearest trained item in history = {hist}:  ' + ',  '.join(out))

    # 2. Breadth: buckets from the first seed's similarity quartiles over test rows (as in the bucket analysis)
    first = data.filter((pl.col('seed') == seeds[0]) & (pl.col('variant') == ZERO))
    edges = np.quantile(first['nn_sim'].to_numpy(), np.linspace(0, 1, args.buckets + 1))
    item_bucket = first.group_by('item_id').agg(pl.col('nn_sim').first()).with_columns(
        bucket=(pl.col('nn_sim').cut(list(edges[1:-1]), labels=[str(i + 1) for i in range(args.buckets)],
                                     left_closed=True)).cast(pl.Utf8))
    items = per_item.join(item_bucket.select('item_id', 'bucket'), on='item_id').with_columns(
        status=pl.when(pl.col('gain_sum') > 0).then(pl.lit('gaining'))
        .when(pl.col('gain_sum') < 0).then(pl.lit('losing'))
        .when(pl.col('hits zero (5 seeds)') > 0).then(pl.lit('equal, hit'))
        .otherwise(pl.lit('never hit')))
    counts = items.group_by('bucket').agg(
        pl.len().alias('answer items'),
        (pl.col('status') != 'never hit').sum().alias('items hit by either'),
        (pl.col('status') == 'gaining').sum().alias('gaining'),
        (pl.col('status') == 'losing').sum().alias('losing'),
        (pl.col('status') == 'equal, hit').sum().alias('equal'),
        pl.col('gain').filter(pl.col('gain') > 0).sum().round(1).alias('hits gained'),
        pl.col('gain').filter(pl.col('gain') < 0).sum().round(1).alias('hits lost'),
    ).sort('bucket')
    total = items.select(
        pl.lit('all').alias('bucket'), pl.len().cast(pl.UInt32).alias('answer items'),
        (pl.col('status') != 'never hit').sum().alias('items hit by either'),
        (pl.col('status') == 'gaining').sum().alias('gaining'),
        (pl.col('status') == 'losing').sum().alias('losing'),
        (pl.col('status') == 'equal, hit').sum().alias('equal'),
        pl.col('gain').filter(pl.col('gain') > 0).sum().round(1).alias('hits gained'),
        pl.col('gain').filter(pl.col('gain') < 0).sum().round(1).alias('hits lost'),
    )
    print(f'\nBreadth (bucket edges {", ".join(f"{e:.3f}" for e in edges[1:-1])}; '
          'gaining/losing = more/fewer hits summed over 5 seeds):')
    print(pl.concat([counts, total], how='vertical_relaxed'))


if __name__ == '__main__':
    main()
