import os
import shutil
import argparse
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin_min

# 咱们项目雷打不动的 11 个核心指标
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
    raise ValueError(f"无法读取CSV，请检查文件编码: {path}")

def main():
    parser = argparse.ArgumentParser(description="Stage 3 前置：基于 11 维客观指标的 K-Means 智能抽样器")
    parser.add_argument("--input_csv", type=str, required=True, help="包含几万张大图库 11 个指标的总表 CSV")
    parser.add_argument("--image_dir", type=str, required=True, help="原始图片所在的绝对或相对路径")
    parser.add_argument("--output_csv", type=str, default="./expert_scoring_task.csv", help="输出给专家的 1000 张打分任务清单")
    parser.add_argument("--output_img_dir", type=str, default="./expert_scoring_images", help="抽出的 1000 张图复制到这个文件夹，方便打包发给专家")
    parser.add_argument("--n_samples", type=int, default=1000, help="需要抽取的样本数量（聚类簇数）")
    parser.add_argument(
        "--image_name_col",
        type=str,
        default="image_name",
        help="CSV 中存放图片文件名的列名（默认 image_name）",
    )
    args = parser.parse_args()

    print("=" * 60)
    print(f"🚀 开始执行智能抽样 (目标抽取: {args.n_samples} 张)")
    print("=" * 60)

    # 1. 读取总表并清洗缺失值
    df = read_csv_multi_encoding(args.input_csv)
    initial_len = len(df)
    df = df.dropna(subset=METRICS_11).reset_index(drop=True)
    print(f"📊 读取数据: 原始行数 {initial_len}，剔除 NaN 后有效行数 {len(df)}")
    
    if len(df) < args.n_samples:
        raise ValueError(f"❌ 你的图库有效图片数 ({len(df)}) 小于要抽取的数量 ({args.n_samples})！")

    # 提取 11 维特征矩阵
    X = df[METRICS_11].values

    # 2. 极其关键的一步：标准化 (Standardization)
    # 因为亮度可能是 0-255，绿视率是 0-1。如果不做标准化，K-Means 会变成只根据“亮度”来聚类的瞎子！
    print("⚖️ 正在进行特征空间标准化 (Z-score Normalization)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. K-Means 聚类
    print(f"🧠 正在 11 维空间中寻找 {args.n_samples} 个极具代表性的星系中心 (K-Means)... (可能需要几十秒)")
    # n_init="auto" 加速运算，random_state 保证每次跑出来的 1000 张图完全一样
    kmeans = KMeans(n_clusters=args.n_samples, random_state=42, n_init="auto")
    kmeans.fit(X_scaled)

    # 4. 寻找距离每个聚类中心最近的真实图片
    # cluster_centers_ 是算出来的虚拟中心点，我们要找现实中离它最近的那张图
    print("🎯 正在提取每个星系中心最纯粹的代表性图片...")
    closest_indices, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X_scaled)

    # 提取这 1000 张图片的行数据
    sampled_df = df.iloc[closest_indices].copy()
    
    # 5. 导出 CSV 任务清单
    sampled_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"✅ 任务清单已保存至: {args.output_csv}")

    # 6. 贴心服务：把图片物理拷贝出来，方便打包
    if args.output_img_dir:
        os.makedirs(args.output_img_dir, exist_ok=True)
        print(f"📁 正在将 {args.n_samples} 张物理图片复制到独立文件夹: {args.output_img_dir}")
        
        # 指定列名：从 CSV 的 image_name_col 列读取文件名，并从 image_dir 目录下按文件名复制
        name_col = str(args.image_name_col).strip()
        if not name_col:
            raise ValueError("❌ --image_name_col 不能为空")
        if name_col not in sampled_df.columns:
            raise ValueError(
                f"❌ CSV 缺少列 {name_col}，无法按文件名从 image_dir 复制图片。\n"
                f"可用列名示例: {list(sampled_df.columns)[:30]}"
            )

        success_cnt = 0
        missing_names = []
        duplicated_names = 0
        seen = set()

        for image_name in sampled_df[name_col].astype(str).tolist():
            name = str(image_name).strip()
            if not name or name.lower() == "nan":
                missing_names.append(str(image_name))
                continue

            # 去重：避免同名覆盖（默认跳过重复）
            if name in seen:
                duplicated_names += 1
                continue
            seen.add(name)

            src_path = os.path.normpath(os.path.join(args.image_dir, name))
            if not os.path.exists(src_path):
                missing_names.append(name)
                continue

            dst_path = os.path.join(args.output_img_dir, name)
            shutil.copy2(src_path, dst_path)
            success_cnt += 1

        print(f"🎉 复制完成！成功复制 {success_cnt}/{args.n_samples} 张图片。")
        if duplicated_names:
            print(f"⚠️ 检测到重复 {name_col}：跳过 {duplicated_names} 张（避免覆盖同名文件）。")
        if missing_names:
            print(f"⚠️ 找不到源文件的条目: {len(missing_names)}，示例前 10 条: {missing_names[:10]}")

    print("=" * 60)
    print("🏆 智能抽样大功告成！")
    print("这 1000 张图包含了图库中所有的极致美、极致丑、极致混乱和极致纯净，放心发给专家打分吧！")

if __name__ == "__main__":
    main()