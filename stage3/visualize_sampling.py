import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import argparse

# 我们的 11 个核心指标
METRICS_11 = [
    "green_view_ratio", "sky_openness", "water_openness",
    "artificial_element_ratio", "plant_layering",
    "visual_entropy_norm", "colour_entropy_norm",
    "rms_contrast", "brightness", "saturation", "color_density",
]

def read_csv_multi_encoding(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    raise ValueError(f"无法读取CSV: {path}")

def main():
    parser = argparse.ArgumentParser(description="抽样结果 2D 可视化")
    parser.add_argument("--pool_csv", type=str, required=True, help="原始大图库 CSV (比如几万张图的总表)")
    parser.add_argument("--sampled_csv", type=str, required=True, help="刚刚抽出来的 1000 张任务清单 CSV")
    parser.add_argument("--output_img", type=str, default="./sampling_visualization.png", help="输出的图表路径")
    args = parser.parse_args()

    print("=" * 60)
    print("🌌 正在将 11 维宇宙降维至 2 维平面...")
    print("=" * 60)

    # 1. 读取数据
    df_pool = read_csv_multi_encoding(args.pool_csv).dropna(subset=METRICS_11)
    df_sampled = read_csv_multi_encoding(args.sampled_csv).dropna(subset=METRICS_11)

    print(f"原始图库: {len(df_pool)} 张 | 抽样结果: {len(df_sampled)} 张")

    # 2. 提取特征并标准化 (必须使用图库的基准进行标准化)
    X_pool = df_pool[METRICS_11].values
    X_sampled = df_sampled[METRICS_11].values

    scaler = StandardScaler()
    X_pool_scaled = scaler.fit_transform(X_pool)
    X_sampled_scaled = scaler.transform(X_sampled) # 注意这里用 transform 保持标尺一致

    # 3. PCA 降维 (11维 -> 2维)
    pca = PCA(n_components=2, random_state=42)
    X_pool_pca = pca.fit_transform(X_pool_scaled)
    X_sampled_pca = pca.transform(X_sampled_scaled)

    # 计算这两个主成分解释了多少原始信息
    explained_variance = pca.explained_variance_ratio_ * 100

    # 4. 开始画图
    plt.figure(figsize=(12, 10), dpi=150)
    
    # 画底图 (几万张图的“灰尘”背景)
    plt.scatter(
        X_pool_pca[:, 0], X_pool_pca[:, 1], 
        alpha=0.2, color='lightgray', s=10, 
        label=f'Original Image Pool (n={len(df_pool)})'
    )

    # 画高亮图 (我们用 K-Means 抽出来的 1000 个“星星”)
    plt.scatter(
        X_sampled_pca[:, 0], X_sampled_pca[:, 1], 
        alpha=0.8, color='crimson', s=40, edgecolors='white', linewidth=0.5, marker='o',
        label=f'K-Means Sampled Experts Task (n={len(df_sampled)})'
    )

    # 美化图表
    plt.title("11D Landscape Metrics PCA Projection & Sampling Distribution", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel(f"Principal Component 1 ({explained_variance[0]:.1f}% Variance)", fontsize=12)
    plt.ylabel(f"Principal Component 2 ({explained_variance[1]:.1f}% Variance)", fontsize=12)
    plt.legend(loc='upper right', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 隐藏边框让图更现代
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 保存图片
    plt.tight_layout()
    plt.savefig(args.output_img)
    print(f"🎉 可视化图表已生成！请查看: {args.output_img}")

if __name__ == "__main__":
    main()