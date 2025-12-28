#!/usr/bin/env python3
"""MLP 回归命令行脚本

用法示例:
	python mlp.py -f Egg_Production.csv -y EggProduction -o results/ --hidden_layers 100,50 --scale zscore --plot
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from cov import load_data


def parse_list_arg(s: Optional[str]) -> List[str]:
	if not s:
		return []
	return [x.strip() for x in s.split(',') if x.strip()]


def parse_hidden_layers(s: Optional[str]) -> Tuple[int, ...]:
	if not s:
		return (100,)
	parts = [p.strip() for p in s.split(',') if p.strip()]
	return tuple(int(p) for p in parts)


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Tuple[dict, pd.Series]:
	y_pred = pd.Series(model.predict(X).ravel(), index=y.index)
	rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
	r2 = float(r2_score(y, y_pred))
	scores_r2 = None
	scores_rmse = None
	if cv and cv > 1:
		kf = KFold(n_splits=cv, shuffle=True, random_state=0)
		scores_r2 = cross_val_score(model, X, y, scoring='r2', cv=kf)
		neg_mse = cross_val_score(model, X, y, scoring='neg_mean_squared_error', cv=kf)
		scores_rmse = np.sqrt(-neg_mse)

	metrics = {
		'r2': r2,
		'rmse': rmse,
		'cv_r2_mean': float(np.mean(scores_r2)) if scores_r2 is not None else None,
		'cv_r2_std': float(np.std(scores_r2)) if scores_r2 is not None else None,
		'cv_rmse_mean': float(np.mean(scores_rmse)) if scores_rmse is not None else None,
		'cv_rmse_std': float(np.std(scores_rmse)) if scores_rmse is not None else None,
	}
	return metrics, y_pred


def cross_val_rmse(hidden_layer_sizes: Tuple[int, ...], X: pd.DataFrame, y: pd.Series, cv: int = 5,
				   max_iter: int = 1000, random_state: int = 0, solver: str = 'adam',
				   activation: str = 'relu', alpha: float = 0.0001, n_jobs: int = 1) -> float:
	"""对给定的隐藏层结构使用交叉验证计算平均 RMSE。

	该函数用于跨脚本复用 CV RMSE 计算（grid search 等）。
	返回均值 RMSE（浮点）。
	"""
	try:
		kf = KFold(n_splits=cv, shuffle=True, random_state=0) if cv and cv > 1 else cv
		mlp = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes,
						   activation=activation, solver=solver,
						   alpha=alpha, max_iter=max_iter, random_state=random_state)
		scores = cross_val_score(mlp, X, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=n_jobs)
		rmses = np.sqrt(-scores)
		return float(np.mean(rmses))
	except Exception:
		return float('nan')


def cross_val_metric(hidden_layer_sizes: Tuple[int, ...], X: pd.DataFrame, y: pd.Series,
					 cv: int = 5, metric: str = 'rmse', max_iter: int = 1000,
					 random_state: int = 0, solver: str = 'adam', activation: str = 'relu',
					 alpha: float = 0.0001, n_jobs: int = 1) -> float:
	"""Compute cross-validated metric for given hidden layers.

	metric: 'rmse' (uses neg_mean_squared_error -> RMSE) or 'r2' (uses r2 score).
	Returns mean metric (for 'rmse' smaller is better, for 'r2' larger is better).
	"""
	try:
		kf = KFold(n_splits=cv, shuffle=True, random_state=0) if cv and cv > 1 else cv
		mlp = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes,
						   activation=activation, solver=solver,
						   alpha=alpha, max_iter=max_iter, random_state=random_state)
		if metric == 'rmse':
			scores = cross_val_score(mlp, X, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=n_jobs)
			vals = np.sqrt(-scores)
			return float(np.mean(vals))
		elif metric == 'r2':
			scores = cross_val_score(mlp, X, y, scoring='r2', cv=kf, n_jobs=n_jobs)
			return float(np.mean(scores))
		else:
			raise ValueError('Unsupported metric')
	except Exception:
		return float('nan')


def save_metrics(metrics: dict, path: str):
	df = pd.DataFrame([metrics])
	df.to_csv(path, index=False)


def plot_pred_actual(y: pd.Series, y_pred: pd.Series, title: str, output: Optional[str] = None):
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


def plot_training_metrics(mlp: MLPRegressor, outdir: Optional[str] = None):
	"""如果可用，绘制训练过程的损失曲线和验证得分（若有）。"""
	if not hasattr(mlp, 'loss_curve_'):
		return False
	plt.figure(figsize=(6, 4))
	ax = plt.gca()
	ax.plot(mlp.loss_curve_, label='training_loss')
	ax.set_xlabel('Iteration')
	ax.set_ylabel('Training loss')
	lines = [ax.lines[-1]]
	labels = ['training_loss']

	# 如果使用 early_stopping，则存在 validation_scores_
	if hasattr(mlp, 'validation_scores_') and mlp.validation_scores_ is not None:
		ax2 = ax.twinx()
		ax2.plot(mlp.validation_scores_, color='orange', label='validation_score')
		ax2.set_ylabel('Validation score')
		lines.append(ax2.lines[-1])
		labels.append('validation_score')

	ax.legend(lines, labels, loc='best')
	plt.title('MLP training progress')
	plt.tight_layout()
	if outdir:
		fname = os.path.join(outdir, 'mlp_training_loss.png')
		plt.savefig(fname, dpi=300)
	else:
		plt.show()
	plt.close()
	return True


def save_weights(mlp: MLPRegressor, columns: List[str], outdir: str):
	# 保存每层权重与偏置
	for i, coef in enumerate(mlp.coefs_, start=1):
		dfw = pd.DataFrame(coef, index=columns if i == 1 else [f"h{i-1}_{j+1}" for j in range(mlp.coefs_[i-2].shape[1])],
						   columns=[f"h{i}_{j+1}" for j in range(coef.shape[1])])
		dfw.to_csv(os.path.join(outdir, f"mlp_layer{i}_weights.csv"))
	for i, intercept in enumerate(mlp.intercepts_, start=1):
		pd.Series(intercept, index=[f"h{i}_{j+1}" for j in range(len(intercept))]).to_csv(os.path.join(outdir, f"mlp_layer{i}_bias.csv"))


def ensure_outdir(path: Optional[str]):
	if path:
		os.makedirs(path, exist_ok=True)


def main():
	parser = argparse.ArgumentParser(description="MLP 回归训练与评估")
	parser.add_argument("--file", "-f", required=True, help="CSV 文件路径")
	parser.add_argument("--index", "-i", default=None, help="可选索引列名")
	parser.add_argument("--features", "-x", default=None, help="逗号分隔的自变量列名（默认使用所有数值列除目标列外）")
	parser.add_argument("--target", "-y", required=True, help="因变量列名")
	parser.add_argument("--outdir", "-o", default=None, help="输出目录（保存结果）")
	parser.add_argument("--cv", type=int, default=5, help="交叉验证折数 (default 5)")
	parser.add_argument("--plot", action="store_true", help="保存预测-实际图")
	parser.add_argument("--hidden_layers", default=None, help="隐藏层大小，例如 '100,50'（默认 100）")
	parser.add_argument("--activation", choices=['identity', 'logistic', 'tanh', 'relu'], default='relu')
	parser.add_argument("--solver", choices=['lbfgs', 'sgd', 'adam'], default='adam')
	parser.add_argument("--alpha", type=float, default=0.0001, help="L2 正则化系数")
	parser.add_argument("--max_iter", type=int, default=200, help="最大迭代数")
	parser.add_argument("--random_state", type=int, default=0)
	parser.add_argument("--scale", choices=['zscore', 'minmax', 'none'], default='zscore', help="是否对自变量做归一化/标准化")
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

	X = df[features].copy()
	y = df[args.target].copy()

	ensure_outdir(args.outdir)

	scaler = None
	if args.scale and args.scale != 'none':
		if args.scale == 'zscore':
			scaler = StandardScaler()
		else:
			scaler = MinMaxScaler()
		X_scaled = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
	else:
		X_scaled = X

	hidden_layer_sizes = parse_hidden_layers(args.hidden_layers)

	mlp = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes,
					   activation=args.activation,
					   solver=args.solver,
					   alpha=args.alpha,
					   max_iter=args.max_iter,
					   random_state=args.random_state)

	mlp.fit(X_scaled, y)

	# 绘制训练过程指标（loss_curve_ / validation_scores_），保存到 outdir 或显示
	try:
		if args.outdir:
			plot_training_metrics(mlp, args.outdir)
		elif args.plot:
			plot_training_metrics(mlp, None)
	except Exception:
		pass

	metrics, y_pred = evaluate_model(mlp, X_scaled, y, cv=args.cv)
	print("MLP metrics:", metrics)

	if args.outdir:
		# 保存预测与指标
		pd.DataFrame({'actual': y, 'predicted': y_pred}).to_csv(os.path.join(args.outdir, 'mlp_predictions.csv'))
		save_metrics(metrics, os.path.join(args.outdir, 'mlp_metrics.csv'))
		# 保存 scaler 信息（如果有）
		if scaler is not None:
			try:
				s_path = os.path.join(args.outdir, 'mlp_scaler_params.csv')
				s_params = {}
				attrs = ['mean_', 'scale_', 'var_', 'min_', 'data_min_', 'data_max_']
				for a in attrs:
					if hasattr(scaler, a):
						val = getattr(scaler, a)
						# convert numpy arrays to list for CSV-friendly layout
						s_params[a.rstrip('_')] = list(val) if hasattr(val, 'tolist') else val
				# create DataFrame with columns per attr and rows per feature when possible
				if s_params:
					df_params = pd.DataFrame(s_params)
					if df_params.shape[0] == X.shape[1]:
						df_params.index = X.columns
					df_params.to_csv(s_path)
			except Exception:
				pass
		# 保存权重
		try:
			save_weights(mlp, list(X.columns), args.outdir)
		except Exception:
			pass
		if args.plot:
			plot_pred_actual(y, y_pred, 'MLP predicted vs actual', os.path.join(args.outdir, 'mlp_pred_actual.png'))
	else:
		if args.plot:
			plot_pred_actual(y, y_pred, 'MLP predicted vs actual', None)


if __name__ == '__main__':
	main()
