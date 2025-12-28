import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from cov import load_data

def print_preview(df: pd.DataFrame, n: int = 5):
    """打印 DataFrame 的前 n 行预览。"""
    print(f"Data preview of {n} lines head:")
    print(df.head(n))
    print("\n")


def main(args):
    df = load_data(args.file, index_col=args.index)
    if df.empty:
        print("No data found, exiting.")
        return
    
    print_preview(df)

    df['Temperature_deviation'] = (df['Temperature'] - df['Temperature'].mean()).abs()
    df['Humidity_deviation'] = (df['Humidity'] - df['Humidity'].mean()).abs()
    df['Light_Intensity_deviation'] = (df['Light_Intensity'] - df['Light_Intensity'].mean()).abs()
    df['Egg_production_per_chicken'] = df['Total_egg_production'] / df['Amount_of_chicken']
    df['Egg_productivity'] = df['Total_egg_production'] / df['Amount_of_Feeding']

    print_preview(df)

    if args.outdir:
        base = os.path.splitext(os.path.basename(args.file))[0]
        os.makedirs(args.outdir, exist_ok=True)
        df.to_csv(os.path.join(args.outdir, f"{base}_process.csv"))

        # 输出所有数值特征的组图（每个子图为直方图 + KDE）并保存为一张图片
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if numeric_cols:
            n = len(numeric_cols)
            ncols = min(4, n)
            nrows = (n + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3 * nrows))
            # 标准化 axes 为扁平列表
            if nrows * ncols == 1:
                axes_flat = [axes]
            else:
                axes_flat = axes.flatten()

            for i, col in enumerate(numeric_cols):
                ax = axes_flat[i]
                sns.histplot(x=df[col].dropna(), kde=True, stat="density", bins=30, ax=ax)
                ax.set_title(col)
                ax.set_xlabel("")
                ax.set_ylabel("")

            # 隐藏多余的子图
            for j in range(len(numeric_cols), nrows * ncols):
                axes_flat[j].set_visible(False)

            fig.suptitle("Feature Distributions", fontsize=14)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            out_png = os.path.join(args.outdir, f"{base}_features_distributions.png")
            fig.savefig(out_png)
            plt.close(fig)

        # 输出汇总统计到 CSV
        stats = df[numeric_cols].describe().T
        stats['missing'] = df[numeric_cols].isna().sum()
        stats.to_csv(os.path.join(args.outdir, f"{base}_summary_stats.csv"))

    


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算相关性并绘制协矩阵热力图")
    parser.add_argument("--file", "-f", required=True, help="CSV 文件路径")
    parser.add_argument("--index", "-i", default=None, help="可选索引列名")
    parser.add_argument("--method", "-m", choices=["pearson", "spearman", "kendall"], default="pearson", help="相关性计算方法")
    parser.add_argument("--plot", "-p", choices=["correlation", "covariance", "both"], default="both", help="要绘制的矩阵类型")
    parser.add_argument("--outdir", "-o", default=None, help="输出目录（不指定时只显示不保存）")
    parser.add_argument("--annot", action="store_true", help="在图上显示数值")
    main(parser.parse_args())