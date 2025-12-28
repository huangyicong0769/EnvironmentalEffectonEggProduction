#!/usr/bin/env python3
"""Grid search for TransformerRegressor.

Usage example:
  python grid_search_transformer.py -f results/Egg_Production_process.csv -y Egg_productivity -x Amount_of_chicken,Amount_of_Feeding -o results/ --d_model 32,64 --nhead 2,4 --num_layers 1,2 --epochs 50
"""
from __future__ import annotations

import argparse
import os
import time
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone

from transformer_regressor import TransformerRegressor, cross_val_metric
from cov import load_data
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def parse_list_int(s: str) -> List[int]:
    if s is None:
        return []
    parts = [p.strip() for p in s.split(',') if p.strip()]
    return [int(p) for p in parts]


def ensure_outdir(path: str | None):
    if path:
        os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Grid search TransformerRegressor')
    parser.add_argument('--file', '-f', required=True)
    parser.add_argument('--index', '-i', default=None)
    parser.add_argument('--features', '-x', default=None)
    parser.add_argument('--target', '-y', required=True)
    parser.add_argument('--outdir', '-o', default='results')
    parser.add_argument('--scale', choices=['zscore', 'minmax', 'none'], default='zscore')
    parser.add_argument('--cv', type=int, default=5)
    parser.add_argument('--metric', choices=['rmse', 'r2'], default='rmse')
    parser.add_argument('--n_jobs', type=int, default=1)
    parser.add_argument('--heatmap_x', default=None, help='parameter name to use as heatmap x-axis')
    parser.add_argument('--heatmap_y', default=None, help='parameter name to use as heatmap y-axis')

    # model hyperparameters (comma-separated lists)
    parser.add_argument('--d_model', default='64')
    parser.add_argument('--nhead', default='4')
    parser.add_argument('--num_layers', default='2')
    parser.add_argument('--dim_feedforward', default='128')
    parser.add_argument('--dropout', default='0.1')
    parser.add_argument('--batch_size', default='32')
    parser.add_argument('--lr', default='0.001')
    parser.add_argument('--epochs', default='100')

    args = parser.parse_args()

    df = load_data(args.file, index_col=args.index)
    if df.empty:
        print('No data')
        raise SystemExit(1)

    features = [c.strip() for c in args.features.split(',')] if args.features else [c for c in df.columns]
    if args.target in features:
        features.remove(args.target)

    X = df[features].copy()
    y = df[args.target].copy()

    ensure_outdir(args.outdir)

    if args.scale != 'none':
        scaler = StandardScaler() if args.scale == 'zscore' else MinMaxScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    else:
        X_scaled = X

    # build parameter grid
    grid = {
        'd_model': [int(x) for x in args.d_model.split(',')],
        'nhead': [int(x) for x in args.nhead.split(',')],
        'num_layers': [int(x) for x in args.num_layers.split(',')],
        'dim_feedforward': [int(x) for x in args.dim_feedforward.split(',')],
        'dropout': [float(x) for x in args.dropout.split(',')],
        'batch_size': [int(x) for x in args.batch_size.split(',')],
        'lr': [float(x) for x in args.lr.split(',')],
        'epochs': [int(x) for x in args.epochs.split(',')],
    }

    param_list = list(ParameterGrid(grid))
    print(f'Running grid search with {len(param_list)} combinations')

    results = []
    for i, params in enumerate(param_list, 1):
        print(f'[{i}/{len(param_list)}] Testing {params}')
        base = TransformerRegressor(input_dim=X_scaled.shape[1],
                                    d_model=params['d_model'],
                                    nhead=params['nhead'],
                                    num_layers=params['num_layers'],
                                    dim_feedforward=params['dim_feedforward'],
                                    dropout=params['dropout'],
                                    lr=params['lr'],
                                    batch_size=params['batch_size'],
                                    epochs=params['epochs'])

        start = time.time()
        score = cross_val_metric(base, X_scaled.values, y.values, cv=args.cv, metric=args.metric, epochs=params['epochs'], n_jobs=args.n_jobs)
        duration = time.time() - start

        row = params.copy()
        row.update({'metric': args.metric, 'score': score, 'cv': args.cv, 'time_s': duration})
        results.append(row)
        # flush to disk incrementally
        pd.DataFrame(results).to_csv(os.path.join(args.outdir, 'transformer_grid_search.csv'), index=False)

    # final sorting
    df_res = pd.DataFrame(results)
    if args.metric == 'rmse':
        df_res = df_res.sort_values('score', ascending=True)
    else:
        df_res = df_res.sort_values('score', ascending=False)
    df_res.to_csv(os.path.join(args.outdir, 'transformer_grid_search_sorted.csv'), index=False)

    # optionally draw heatmap for two parameters
    if args.heatmap_x and args.heatmap_y:
        x = args.heatmap_x
        y = args.heatmap_y
        if x in df_res.columns and y in df_res.columns:
            try:
                pivot = df_res.pivot_table(index=y, columns=x, values='score')
                pivot.to_csv(os.path.join(args.outdir, f'transformer_grid_heatmap_{y}_vs_{x}.csv'))
                plt.figure(figsize=(8, 6))
                sns.heatmap(pivot, annot=True, fmt='.4g', cmap='viridis')
                plt.title(f'Grid search {args.metric} ({y} vs {x})')
                plt.tight_layout()
                plt.savefig(os.path.join(args.outdir, f'transformer_grid_heatmap_{y}_vs_{x}.png'), dpi=300)
                plt.close()
                print(f'Heatmap saved to {args.outdir}')
            except Exception as e:
                print(f'Could not create heatmap: {e}')
    print('Grid search complete. Results saved to', args.outdir)


if __name__ == '__main__':
    main()
