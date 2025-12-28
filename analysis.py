import argparse
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from sklearn.cross_decomposition import PLSRegression

from cov import load_data


def ensure_outdir(path: str):
	if path:
		os.makedirs(path, exist_ok=True)


def parse_list_arg(s: str) -> List[str]:
	return [x.strip() for x in s.split(',') if x.strip()]


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Tuple[dict, pd.Series]:
	y_pred = pd.Series(model.predict(X).ravel(), index=y.index)
	# 使用兼容所有 sklearn 版本的计算 RMSE 方法（先算 MSE 再开根号）
	rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
	r2 = r2_score(y, y_pred)
	scores_r2 = None
	scores_rmse = None
	if cv and cv > 1:
		kf = KFold(n_splits=cv, shuffle=True, random_state=0)
		scores_r2 = cross_val_score(model, X, y, scoring='r2', cv=kf)
		neg_mse = cross_val_score(model, X, y, scoring='neg_mean_squared_error', cv=kf)
		scores_rmse = np.sqrt(-neg_mse)
	metrics = {
		'r2': float(r2),
		'rmse': float(rmse),
		'cv_r2_mean': float(np.mean(scores_r2)) if scores_r2 is not None else None,
		'cv_r2_std': float(np.std(scores_r2)) if scores_r2 is not None else None,
		'cv_rmse_mean': float(np.mean(scores_rmse)) if scores_rmse is not None else None,
		'cv_rmse_std': float(np.std(scores_rmse)) if scores_rmse is not None else None,
	}
	return metrics, y_pred


def save_metrics(metrics: dict, path: str):
	df = pd.DataFrame([metrics])
	df.to_csv(path, index=False)


def plot_pred_actual(y: pd.Series, y_pred: pd.Series, title: str, output: str | None = None):
	plt.figure(figsize=(6, 6))
	plt.scatter(y, y_pred, alpha=0.7)
	mn = min(y.min(), y_pred.min())
	mx = max(y.max(), y_pred.max())
	plt.plot([mn, mx], [mn, mx], color='k', linestyle='--')
	plt.xlabel('Actual')
	plt.ylabel('Predicted')
	plt.title(title)
	plt.tight_layout()
	if output:
		plt.savefig(output, dpi=300)
	else:
		plt.show()
	plt.close()


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--file", "-f", required=True)
	parser.add_argument("--index", "-i", default=None)
	parser.add_argument("--features", "-x", default=None, help="逗号分隔的自变量列名（默认使用所有数值列除目标列外）")
	parser.add_argument("--target", "-y", required=True, help="因变量列名")
	parser.add_argument("--outdir", "-o", default=None)
	parser.add_argument("--cv", type=int, default=5, help="交叉验证折数 (default 5)")
	parser.add_argument("--plot", action="store_true", help="保存预测-实际图")
	parser.add_argument("--ncomp", type=int, default=None, help="PLS 组件数（默认 min(2, n_features)）")
	args = parser.parse_args()

	df = load_data(args.file, index_col=args.index)
	if df.empty:
		print("No data")
		raise SystemExit(1)

	features = parse_list_arg(args.features) if args.features else [c for c in df.columns]
	if args.target not in df.columns:
		print(f"Target {args.target} not found in data columns: {list(df.columns)}")
		raise SystemExit(1)
	if args.target in features:
		features.remove(args.target)

	X = df[features]
	y = df[args.target]

	ensure_outdir(args.outdir)

	# MLR
	mlr = LinearRegression()
	mlr.fit(X, y)
	mlr_metrics, mlr_pred = evaluate_model(mlr, X, y, cv=args.cv)
	print("MLR metrics:", mlr_metrics)
	if args.outdir:
		pd.Series(mlr.coef_, index=X.columns).to_csv(os.path.join(args.outdir, 'mlr_coefficients.csv'))
		save_metrics(mlr_metrics, os.path.join(args.outdir, 'mlr_metrics.csv'))
		pd.DataFrame({'actual': y, 'predicted': mlr_pred}).to_csv(os.path.join(args.outdir, 'mlr_predictions.csv'))
		if args.plot:
			plot_pred_actual(y, mlr_pred, 'MLR predicted vs actual', os.path.join(args.outdir, 'mlr_pred_actual.png'))

	# PLS: 尝试多个 n_components
	max_comp = args.ncomp if args.ncomp is not None else X.shape[1]
	max_comp = min(max_comp, X.shape[1])
	pls_all_metrics = []
	for ncomp in range(1, max_comp + 1):
		pls = PLSRegression(n_components=ncomp)
		pls.fit(X, y)
		pls_metrics, pls_pred = evaluate_model(pls, X, y, cv=args.cv)
		pls_metrics['n_components'] = int(ncomp)
		pls_all_metrics.append(pls_metrics)
		print(f"PLS n_components={ncomp} metrics:", pls_metrics)
		if args.outdir:
			prefix = os.path.join(args.outdir, f"pls_n{ncomp}")
			# x_weights_ shape: (n_features, n_components)
			cols = [f"comp{i+1}" for i in range(ncomp)]
			pd.DataFrame(pls.x_weights_, index=X.columns, columns=cols).to_csv(prefix + '_x_weights.csv')
			save_metrics(pls_metrics, prefix + '_metrics.csv')
			pd.DataFrame({'actual': y, 'predicted': pls_pred}).to_csv(prefix + '_predictions.csv')
			if args.plot:
				plot_pred_actual(y, pls_pred, f'PLS(n={ncomp}) predicted vs actual', prefix + '_pred_actual.png')

	# 保存 PLS 汇总指标表
	if args.outdir and pls_all_metrics:
		summary = pd.DataFrame(pls_all_metrics).sort_values('n_components')
		summary.to_csv(os.path.join(args.outdir, 'pls_metrics_all.csv'), index=False)
		# 输出推荐的最佳组件数（基于 cv_rmse_mean 优先，其次基于 r2）
		best = None
		if 'cv_rmse_mean' in summary.columns and summary['cv_rmse_mean'].notna().any():
			idx = summary['cv_rmse_mean'].idxmin()
		else:
			idx = summary['r2'].idxmax()
		best = int(float(summary.loc[idx, 'n_components']))
		print(f"Saved PLS summary to {os.path.join(args.outdir, 'pls_metrics_all.csv')}. Recommended n_components={best}.")