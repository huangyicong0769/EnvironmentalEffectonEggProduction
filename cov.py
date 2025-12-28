"""读取数据，计算变量间相关性，并绘制协相关（相关/协方差）矩阵热力图。

用法示例:
    python cov.py --file Egg_Production.csv --method pearson --plot both --outdir outputs

作者: GitHub Copilot
"""
from __future__ import annotations

import argparse
import os
from typing import Optional, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_data(path: str, index_col: Optional[str] = None) -> pd.DataFrame:
    """读取 CSV 文件并返回 DataFrame（不含非数值列）。

    参数:
        path: CSV 文件路径
        index_col: 可选，作为索引的列名

    返回:
        只有数值列的 DataFrame
    """
    # 先根据是否传入 index_col 决定如何读取
    if index_col is not None:
        df = pd.read_csv(path, index_col=index_col)
    else:
        df = pd.read_csv(path)
        # 如果存在 pandas 保存的索引列名 'Unnamed: 0'，且该列可作为唯一索引，则设为索引
        if 'Unnamed: 0' in df.columns:
            if df['Unnamed: 0'].is_unique:
                df = df.set_index('Unnamed: 0')
                print("检测到 'Unnamed: 0' 并将其设为索引。")
            else:
                # 若不可作为索引，则删除该列以避免被误认为数值特征
                try:
                    df = df.drop(columns=['Unnamed: 0'])
                    print("检测到 'Unnamed: 0'，但其不能作为唯一索引，已删除该列。")
                except Exception:
                    pass

    df = df.dropna()
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] != df.shape[1]:
        dropped = list(set(df.columns) - set(numeric.columns))
        print(f"注意：已丢弃非数值列: {dropped}")
    return numeric


def compute_matrices(df: pd.DataFrame, method: Literal['pearson', 'kendall', 'spearman'] = "pearson") -> tuple[pd.DataFrame, pd.DataFrame]:
    """计算相关矩阵（相关性）和协方差矩阵。

    method: one of 'pearson', 'spearman', 'kendall'
    """
    corr = df.corr(method=method)
    cov = df.cov()
    return corr, cov


def normalize_data(df: pd.DataFrame, method: Optional[Literal['minmax', 'zscore']] = None) -> pd.DataFrame:
    """对数值 DataFrame 进行归一化。

    method: 'minmax' 或 'zscore'。None 返回原始数据。
    """
    if method is None:
        return df.copy()
    if method == 'minmax':
        denom = df.max() - df.min()
        denom = denom.replace(0, 1)
        return (df - df.min()) / denom
    if method == 'zscore':
        std = df.std(ddof=0)
        std = std.replace(0, 1)
        return (df - df.mean()) / std
    raise ValueError(f"Unknown normalization method: {method}")


def plot_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output: Optional[str] = None,
    annot: bool = True,
    cmap: str = "coolwarm",
    fmt: str = ".2f",
    figsize: tuple[int, int] = (10, 8),
):
    plt.figure(figsize=figsize)
    sns.set(style="white")
    ax = sns.heatmap(matrix, annot=annot, fmt=fmt, cmap=cmap, square=True)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, horizontalalignment='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_title(title)
    plt.tight_layout()
    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        plt.savefig(output, dpi=300)
        print(f"已保存: {output}")
    else:
        plt.show()
    plt.close()


def main(args: argparse.Namespace):
    df = load_data(args.file, index_col=args.index)
    if df.empty:
        print("No data found, exiting.")
        return

    # 原始矩阵
    corr, cov = compute_matrices(df, method=args.method)

    base = os.path.splitext(os.path.basename(args.file))[0]
    if args.plot in ("correlation", "both"):
        out = None
        if args.outdir:
            out = os.path.join(args.outdir, f"{base}_correlation_{args.method}.png")
        plot_heatmap(corr, title=f"Correlation ({args.method})", output=out, annot=args.annot)

    if args.plot in ("covariance", "both"):
        out = None
        if args.outdir:
            out = os.path.join(args.outdir, f"{base}_covariance.png")
        plot_heatmap(cov, title="Covariance", output=out, annot=args.annot, fmt=".2e")

    # 归一化后的版本（如果指定）
    if getattr(args, 'normalize', None) and args.normalize != 'none':
        norm_df = normalize_data(df, method=args.normalize)
        if args.outdir:
            os.makedirs(args.outdir, exist_ok=True)
            norm_csv = os.path.join(args.outdir, f"{base}_normalized_{args.normalize}.csv")
            norm_df.to_csv(norm_csv)
            print(f"已保存归一化数据: {norm_csv}")

        corr_n, cov_n = compute_matrices(norm_df, method=args.method)
        if args.plot in ("correlation", "both"):
            out = None
            if args.outdir:
                out = os.path.join(args.outdir, f"{base}_correlation_{args.method}_normalized_{args.normalize}.png")
            plot_heatmap(corr_n, title=f"Correlation (normalized {args.normalize}, {args.method})", output=out, annot=args.annot)

        if args.plot in ("covariance", "both"):
            out = None
            if args.outdir:
                out = os.path.join(args.outdir, f"{base}_covariance_normalized_{args.normalize}.png")
            plot_heatmap(cov_n, title=f"Covariance (normalized {args.normalize})", output=out, annot=args.annot, fmt=".2e")

    print("Completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算相关性并绘制协矩阵热力图")
    parser.add_argument("--file", "-f", required=True, help="CSV 文件路径")
    parser.add_argument("--index", "-i", default=None, help="可选索引列名")
    parser.add_argument("--method", "-m", choices=["pearson", "spearman", "kendall"], default="pearson", help="相关性计算方法")
    parser.add_argument("--plot", "-p", choices=["correlation", "covariance", "both"], default="both", help="要绘制的矩阵类型")
    parser.add_argument("--outdir", "-o", default=None, help="输出目录（不指定时只显示不保存）")
    parser.add_argument("--annot", action="store_true", help="在图上显示数值")
    parser.add_argument("--normalize", choices=["minmax", "zscore", "none"], default="none", help="是否生成归一化版本（minmax 或 zscore），默认 none）")
    main(parser.parse_args())
