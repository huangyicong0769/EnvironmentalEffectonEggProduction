#!/usr/bin/env python3
"""对 MLP 隐藏层大小做网格搜索并绘制热力图。

第二层为 0 表示仅使用单层（hidden_layer_sizes=(h1,)）。

输出：
 - CSV 文件：每个 h1/h2 组合的 CV RMSE 矩阵
 - heatmap PNG

用法示例：
  python grid_search_mlp.py -f Egg_Production.csv -y EggProduction -x Amount_of_chicken,Amount_of_Feeding -o results/ \
    --h1 10,20,50,100 --h2 0,10,20,50 --cv 5 --scale zscore
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from joblib import Parallel, delayed

from cov import load_data
from mlp import cross_val_metric


def parse_list_arg(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(',') if x.strip()]


def parse_sizes(s: Optional[str], default: List[int]) -> List[int]:
    """解析尺寸参数，支持逗号分隔或单个范围 a-b:step（例如 10-100:10）。"""
    if not s:
        return default
    parts = [p.strip() for p in s.split(',') if p.strip()]
    out: List[int] = []
    for p in parts:
        if '-' in p and ':' in p:
            # range like 10-100:10
            a_b, step = p.split(':', 1)
            a, b = a_b.split('-', 1)
            a_i = int(a); b_i = int(b); step_i = int(step)
            out.extend(list(range(a_i, b_i + 1, step_i)))
        else:
            out.append(int(p))
    return sorted(list(dict.fromkeys(out)))


def ensure_outdir(path: Optional[str]):
    if path:
        os.makedirs(path, exist_ok=True)


def evaluate_hidden_grid(
    X: pd.DataFrame,
    y: pd.Series,
    h1_list: List[int],
    h2_list: List[int],
    cv: int = 5,
    scale: str = 'zscore',
    max_iter: int = 1000,
    random_state: int = 0,
    solver: str = 'adam',
    activation: str = 'relu',
    n_jobs: int = 1,
) -> Tuple[pd.DataFrame, dict]:
    # scale
    scaler = None
    if scale and scale != 'none':
        scaler = StandardScaler() if scale == 'zscore' else MinMaxScaler()
        Xs = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    else:
        Xs = X.copy()

    kf = KFold(n_splits=cv, shuffle=True, random_state=0) if cv and cv > 1 else cv

    results = pd.DataFrame(index=h1_list, columns=h2_list, dtype=float)

    best = {'rmse': float('inf'), 'h1': None, 'h2': None}

    # prepare combinations
    combos = []
    for h1 in h1_list:
        for h2 in h2_list:
            hidden = (h1,) if h2 == 0 else (h1, h2)
            combos.append((h1, h2, hidden))

    def _eval_combo(combo):
        h1, h2, hidden = combo
        try:
            # internal CV single-threaded to avoid nested parallelism
            val = cross_val_metric(hidden, Xs, y, cv=cv, metric='rmse', max_iter=max_iter,
                                   random_state=random_state, solver=solver, activation=activation, n_jobs=1)
        except Exception:
            val = float('nan')
        return (h1, h2, val)

    if n_jobs and n_jobs != 1:
        res_list = Parallel(n_jobs=n_jobs)(delayed(_eval_combo)(c) for c in combos)
    else:
        res_list = [_eval_combo(c) for c in combos]

    for h1, h2, mean_rmse in res_list:
        results.at[h1, h2] = mean_rmse
        if not np.isnan(mean_rmse) and mean_rmse < best['rmse']:
            best.update({'rmse': mean_rmse, 'h1': h1, 'h2': h2})

    return results, best


def plot_heatmap(df: pd.DataFrame, outpath: Optional[str] = None, cmap: str = 'viridis'):
    plt.figure(figsize=(max(6, df.shape[1] * 0.6), max(4, df.shape[0] * 0.4)))
    arr = df.values.astype(float)
    # imshow with origin='lower' to have small h1 at bottom
    im = plt.imshow(arr, aspect='auto', origin='lower', cmap=cmap)
    plt.colorbar(im, label='Value')
    plt.yticks(range(len(df.index)), df.index)
    plt.xticks(range(len(df.columns)), df.columns)
    plt.xlabel('h2 (0 means no second layer)')
    plt.ylabel('h1')
    plt.title('MLP hidden layer grid CV RMSE')

    # annotate values
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt = 'nan' if np.isnan(val) else f"{val:.3f}"
            plt.text(j, i, txt, ha='center', va='center', color='white' if not np.isnan(val) and val > np.nanmean(arr) else 'black', fontsize=8)

    plt.tight_layout()
    if outpath:
        plt.savefig(outpath, dpi=300)
    else:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Grid search for MLP hidden layer sizes')
    parser.add_argument('--file', '-f', required=True)
    parser.add_argument('--index', '-i', default=None)
    parser.add_argument('--features', '-x', default=None,
                        help='Comma-separated feature names (default all numeric cols except target)')
    parser.add_argument('--target', '-y', required=True)
    parser.add_argument('--outdir', '-o', default=None)
    parser.add_argument('--cv', type=int, default=5)
    parser.add_argument('--scale', choices=['zscore', 'minmax', 'none'], default='zscore')
    parser.add_argument('--h1', default=None, help='h1 list, e.g. 10,20,50 or 10-100:10')
    parser.add_argument('--h2', default=None, help='h2 list, include 0 for no second layer, e.g. 0,10,20')
    parser.add_argument('--max_iter', type=int, default=1000)
    parser.add_argument('--random_state', type=int, default=0)
    parser.add_argument('--solver', choices=['lbfgs', 'sgd', 'adam'], default='adam')
    parser.add_argument('--activation', choices=['identity', 'logistic', 'tanh', 'relu'], default='relu')
    parser.add_argument('--metric', choices=['rmse', 'r2', 'both'], default='both', help='Metric for heatmap')
    parser.add_argument('--n_jobs', type=int, default=1, help='Number of parallel jobs for grid evaluation')

    args = parser.parse_args()

    df = load_data(args.file, index_col=args.index)
    if df.empty:
        print('No data')
        raise SystemExit(1)

    features = parse_list_arg(args.features) if args.features else [c for c in df.columns]
    if args.target not in df.columns:
        print(f"Target {args.target} not found in data columns: {list(df.columns)}")
        raise SystemExit(1)
    if args.target in features:
        features.remove(args.target)

    X = df[features].copy()
    y = df[args.target].copy()

    ensure_outdir(args.outdir)

    default_h1 = [10, 20, 50, 100]
    default_h2 = [0, 10, 20, 50]
    h1_list = parse_sizes(args.h1, default_h1)
    h2_list = parse_sizes(args.h2, default_h2)

    results, best = evaluate_hidden_grid(X, y, h1_list, h2_list, cv=args.cv, scale=args.scale,
                                        max_iter=args.max_iter, random_state=args.random_state,
                                        solver=args.solver, activation=args.activation, n_jobs=args.n_jobs)

    # 根据用户选择的 metric 输出对应内容
    metric = args.metric
    if metric in ('rmse', 'both'):
        if args.outdir:
            csv_path = os.path.join(args.outdir, 'mlp_hidden_grid_rmse.csv')
            results.to_csv(csv_path)
            png_path = os.path.join(args.outdir, 'mlp_hidden_grid_heatmap_rmse.png')
            plot_heatmap(results, png_path, cmap='viridis')
            print('Saved:', csv_path, png_path)
        else:
            print('RMSE results:')
            print(results)
            plot_heatmap(results, None, cmap='viridis')

    # prepare scaled Xs for R2 computation if needed
    best_r2 = {'r2': float('-inf'), 'h1': None, 'h2': None}
    if metric in ('r2', 'both'):
        if args.scale and args.scale != 'none':
            scaler = StandardScaler() if args.scale == 'zscore' else MinMaxScaler()
            Xs = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
        else:
            Xs = X.copy()

        # 计算 R2 网格（higher better）
        results_r2 = pd.DataFrame(index=h1_list, columns=h2_list, dtype=float)
        for h1 in h1_list:
            for h2 in h2_list:
                hidden = (h1,) if h2 == 0 else (h1, h2)
                try:
                    val = cross_val_metric(hidden, Xs, y, cv=args.cv, metric='r2',
                                           max_iter=args.max_iter, random_state=args.random_state,
                                           solver=args.solver, activation=args.activation)
                except Exception:
                    val = float('nan')
                results_r2.at[h1, h2] = val
                if not np.isnan(val) and val > best_r2['r2']:
                    best_r2.update({'r2': val, 'h1': h1, 'h2': h2})

        if args.outdir:
            csv_path = os.path.join(args.outdir, 'mlp_hidden_grid_r2.csv')
            results_r2.to_csv(csv_path)
            png_path = os.path.join(args.outdir, 'mlp_hidden_grid_heatmap_r2.png')
            plot_heatmap(results_r2, png_path, cmap='plasma')
            print('Saved:', csv_path, png_path)
        else:
            print('R2 results:')
            print(results_r2)
            plot_heatmap(results_r2, None, cmap='plasma')

    if metric == 'rmse':
        print(f"Best (RMSE): h1={best['h1']} h2={best['h2']} rmse={best['rmse']:.4f}")
    elif metric == 'r2':
        print(f"Best (R2): h1={best_r2['h1']} h2={best_r2['h2']} r2={best_r2['r2']:.4f}")
    else:
        print(f"Best (RMSE): h1={best['h1']} h2={best['h2']} rmse={best['rmse']:.4f}")
        print(f"Best (R2): h1={best_r2['h1']} h2={best_r2['h2']} r2={best_r2['r2']:.4f}")


if __name__ == '__main__':
    main()
