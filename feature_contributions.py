#!/usr/bin/env python3
"""Compute feature contributions by fitting a linear surrogate to saved predictions.

Usage examples:
  python feature_contributions.py --model transformer
  python feature_contributions.py --pred-file results/mlp_predictions.csv --out-dir results/

The script expects a normalized features file at
  results/Egg_Production_process_normalized_zscore.csv
and one of the prediction files in `results/` such as `transformer_predictions.csv`,
`mlp_predictions.csv`, `mlr_predictions.csv`, or `pls_predictions.csv`.

The script fits a Ridge regressor (surrogate) to predict the saved predictions from
the features, then computes per-feature contributions = coef * X, global importances,
and plots a bar chart and heatmap saved to the output directory.
"""
import argparse
import os
import sys
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


def find_prediction_file(pred_name=None):
    candidates = {
        'transformer': 'results/transformer_predictions.csv',
        'mlp': 'results/mlp_predictions.csv',
        'mlr': 'results/mlr_predictions.csv',
        'pls': 'results/pls_predictions.csv',
    }
    if pred_name and pred_name in candidates and os.path.exists(candidates[pred_name]):
        return candidates[pred_name]
    # try known files
    for p in candidates.values():
        if os.path.exists(p):
            return p
    # fallback: any *_predictions.csv in results
    for fn in os.listdir('results'):
        if fn.endswith('_predictions.csv'):
            return os.path.join('results', fn)
    return None


def load_features(norm_path='results/Egg_Production_process_normalized_zscore.csv'):
    if os.path.exists(norm_path):
        df = pd.read_csv(norm_path)
        # handle common index column produced by pandas.to_csv
        if 'Unnamed: 0' in df.columns:
            df = df.set_index('Unnamed: 0')
        elif 'index' in df.columns:
            df = df.set_index('index')
        return df
    # fallback to raw file
    raw = 'results/Egg_Production_process.csv'
    if os.path.exists(raw):
        df = pd.read_csv(raw)
        if 'Unnamed: 0' in df.columns:
            df = df.set_index('Unnamed: 0')
        elif 'index' in df.columns:
            df = df.set_index('index')
        # z-score standardize numeric columns
        num = df.select_dtypes(include=[np.number])
        scaler = StandardScaler()
        df_scaled = pd.DataFrame(scaler.fit_transform(num), columns=num.columns, index=num.index)
        # keep non-numeric columns if any
        for c in df.columns:
            if c not in df_scaled.columns:
                df_scaled[c] = df[c]
        return df_scaled
    raise FileNotFoundError('No normalized or raw feature file found in results/')


def load_predictions(pred_file):
    dfp = pd.read_csv(pred_file)
    # handle saved index column
    if 'Unnamed: 0' in dfp.columns:
        dfp = dfp.set_index('Unnamed: 0')
    elif 'index' in dfp.columns:
        dfp = dfp.set_index('index')
    # try common column names
    if 'prediction' in dfp.columns:
        pred_col = 'prediction'
    elif 'y_pred' in dfp.columns:
        pred_col = 'y_pred'
    else:
        # pick numeric column other than index
        numcols = dfp.select_dtypes(include=[np.number]).columns.tolist()
        if len(numcols) == 1:
            pred_col = numcols[0]
        elif 'predictions' in dfp.columns:
            pred_col = 'predictions'
        else:
            pred_col = numcols[0]
    return dfp[pred_col].values, dfp


def fit_surrogate(X, y, alpha=1e-3):
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X, y)
    return model


def compute_contributions(model, X, feature_names):
    coefs = model.coef_
    intercept = model.intercept_
    # per-sample contributions: X * coef (shape: n_samples x n_features)
    contributions = X * coefs
    contrib_df = pd.DataFrame(contributions, columns=feature_names)
    return coefs, intercept, contrib_df


def plot_global_importance(coefs, X, feature_names, out_path):
    # global importance: mean absolute per-sample contribution
    abs_contrib = np.abs(X * coefs)
    mean_abs = abs_contrib.mean(axis=0)
    imp = pd.Series(mean_abs, index=feature_names).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=imp.values, y=imp.index, palette='viridis')
    plt.xlabel('Mean |contribution| (surrogate)')
    plt.title('Feature global importance (surrogate linear model)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_heatmap(contrib_df, out_path, topk=50):
    # show heatmap for topk samples (by absolute total contribution) and all features
    total_abs = contrib_df.abs().sum(axis=1)
    idx = total_abs.sort_values(ascending=False).index[:topk]
    sub = contrib_df.loc[idx]
    # normalize rows for display
    vmin = np.percentile(sub.values, 2)
    vmax = np.percentile(sub.values, 98)
    plt.figure(figsize=(12, max(4, topk * 0.15)))
    sns.heatmap(sub, center=0, cmap='vlag', vmin=vmin, vmax=vmax)
    plt.xlabel('Features')
    plt.ylabel('Samples (top {})'.format(topk))
    plt.title('Per-sample feature contributions (surrogate)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='shortcut model name: transformer|mlp|mlr|pls', default=None)
    parser.add_argument('--pred-file', help='CSV with saved predictions', default=None)
    parser.add_argument('--features-file', help='Normalized features CSV', default='results/Egg_Production_process_normalized_zscore.csv')
    parser.add_argument('--out-dir', help='Output directory', default='results')
    parser.add_argument('--heatmap-topk', type=int, default=50)
    parser.add_argument('--n-features', type=int, default=None, help='Only use first N numeric features')
    args = parser.parse_args()

    pred_file = args.pred_file or find_prediction_file(args.model)
    if not pred_file:
        print('No prediction file found in results/. Provide --pred-file or --model.', file=sys.stderr)
        sys.exit(1)

    print('Using prediction file:', pred_file)
    Xdf = load_features(args.features_file)
    y_preds, raw_pred_df = load_predictions(pred_file)

    # if possible, align by index (preserve sample indexing)
    try:
        if Xdf.index.equals(raw_pred_df.index):
            # straightforward
            pass
        else:
            # take intersection of indices if available
            inter = Xdf.index.intersection(raw_pred_df.index)
            if len(inter) > 0:
                Xdf = Xdf.loc[inter]
                raw_pred_df = raw_pred_df.loc[inter]
            else:
                # fallback to align by truncation
                common_len = min(len(Xdf), len(raw_pred_df))
                Xdf = Xdf.iloc[:common_len]
                raw_pred_df = raw_pred_df.iloc[:common_len]
    except Exception:
        # any issue, fallback to truncation
        common_len = min(len(Xdf), len(raw_pred_df))
        Xdf = Xdf.iloc[:common_len]
        raw_pred_df = raw_pred_df.iloc[:common_len]

    # get prediction series aligned with Xdf
    # try to detect prediction column again from loaded df
    pred_cols = raw_pred_df.select_dtypes(include=[np.number]).columns.tolist()
    if 'prediction' in raw_pred_df.columns:
        pred_col = 'prediction'
    elif 'y_pred' in raw_pred_df.columns:
        pred_col = 'y_pred'
    elif 'predictions' in raw_pred_df.columns:
        pred_col = 'predictions'
    elif len(pred_cols) >= 1:
        pred_col = pred_cols[0]
    else:
        raise RuntimeError('Could not find prediction column in prediction file')
    y_preds = raw_pred_df[pred_col].values

    # drop common non-feature columns if present
    for drop_name in ['Egg_productivity', 'Total_egg_production', 'Egg_productivity.1']:
        if drop_name in Xdf.columns:
            Xdf = Xdf.drop(columns=[drop_name])
    # select numeric feature columns
    Xnum = Xdf.select_dtypes(include=[np.number]).copy()
    # optionally limit to first N numeric features
    if args.n_features is not None:
        if args.n_features <= 0:
            raise ValueError('--n-features must be > 0')
        Xnum = Xnum.iloc[:, :args.n_features]
    feature_names = Xnum.columns.tolist()
    X = Xnum.values

    model = fit_surrogate(X, y_preds)
    coefs, intercept, contrib_df = compute_contributions(model, X, feature_names)

    os.makedirs(args.out_dir, exist_ok=True)

    coef_df = pd.DataFrame({'feature': feature_names, 'coef': coefs})
    coef_csv = os.path.join(args.out_dir, f'feature_contributions_coefs_{os.path.splitext(os.path.basename(pred_file))[0]}.csv')
    coef_df.to_csv(coef_csv, index=False)

    bar_png = os.path.join(args.out_dir, f'feature_contributions_bar_{os.path.splitext(os.path.basename(pred_file))[0]}.png')
    plot_global_importance(coefs, X, feature_names, bar_png)

    heat_png = os.path.join(args.out_dir, f'feature_contributions_heatmap_{os.path.splitext(os.path.basename(pred_file))[0]}.png')
    plot_heatmap(contrib_df, heat_png, topk=args.heatmap_topk)

    # also save sample-level contributions
    contrib_df.to_csv(os.path.join(args.out_dir, f'feature_contributions_per_sample_{os.path.splitext(os.path.basename(pred_file))[0]}.csv'))

    print('Saved coefficients to', coef_csv)
    print('Saved bar chart to', bar_png)
    print('Saved heatmap to', heat_png)


if __name__ == '__main__':
    main()
