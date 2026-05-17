import argparse
import os
import numpy as np
import pandas as pd
import joblib

# 保持与 Stage 1 完全一致的特征列表和极值边界
METRICS_11 = [
    "green_view_ratio", "sky_openness", "water_openness",
    "artificial_element_ratio", "plant_layering",
    "visual_entropy_norm", "colour_entropy_norm",
    "rms_contrast", "brightness", "saturation", "color_density",
]

TARGET_RANGES = {
    "green_view_ratio": (0.0, 1.0),
    "sky_openness": (0.0, 1.0),
    "water_openness": (0.0, 1.0),
    "artificial_element_ratio": (0.0, 1.0),
    "plant_layering": (0.0, 4.0),
    "visual_entropy_norm": (0.0, 1.0),
    "colour_entropy_norm": (0.0, 1.0),
    "rms_contrast": (0.0, 120.0),    
    "brightness": (0.0, 255.0),
    "saturation": (0.0, 255.0),
    "color_density": (0.0, 1.0),
}

def read_csv_multi_encoding(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"✅ 成功读取 {path} (编码: {enc})")
            return df
        except Exception:
            pass
    raise ValueError(f"无法读取CSV，请检查文件编码: {path}")

def main():
    p = argparse.ArgumentParser(description="MTL阶段二：严格使用Stage1的pkl文件转换总表标签")
    p.add_argument("--input_csv", type=str, required=True, help="原始未转换的 MTL 总表 CSV")
    p.add_argument("--pkl_dir", type=str, required=True, help="Stage 1 保存 .pkl 文件的 transformers 文件夹路径")
    p.add_argument("--output_csv", type=str, required=True, help="转换后输出的 MTL 总表路径")
    p.add_argument("--dropna", action="store_true", help="是否剔除含有任何指标缺失值(NaN)的行 (强烈建议MTL开启)")
    args = p.parse_args()

    # 1. 读取原始大表
    df = read_csv_multi_encoding(args.input_csv)
    initial_rows = len(df)

    # 2. 如果开启了 dropna，先把任何缺失了这 11 个指标哪怕一个的残次品图片扔掉
    # （因为 MTL 训练时，一张图必须喂给模型 11 个明确的标签去算 Loss）
    if args.dropna:
        df = df.dropna(subset=METRICS_11).reset_index(drop=True)
        print(f"🧹 清理缺失值：已剔除 {initial_rows - len(df)} 张指标不全的图片，剩余 {len(df)} 张。")

    print("=" * 60)
    print("🚀 开始应用 Stage 1 严密数学标尺进行 Transform...")
    print("=" * 60)

    # 3. 循环转换 11 个指标
    for metric in METRICS_11:
        if metric not in df.columns:
            raise ValueError(f"❌ 原始表中找不到必需的指标列: {metric}")

        pkl_path = os.path.join(args.pkl_dir, f"{metric}_label_transformers.pkl")
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"❌ 找不到对应的 pkl 文件: {pkl_path}。请确保路径正确！")

        # 加载字典
        tfs = joblib.load(pkl_path)
        scaler = tfs.get("minmax")
        pt = tfs.get("yeo_johnson") # 可能为 None

        # 提取当前列的数据 (过滤掉潜在的 NaN 行，虽然前面 dropna 可能已经处理过了)
        valid_mask = df[metric].notna()
        raw_vals = df.loc[valid_mask, metric].values.astype(np.float32)
        
        # ⚠️ 极其关键的安全锁：用 Stage 1 的物理边界强制截断！
        # 防止测试集里突然出现一个原表里没有的极端离群值，导致 Yeo-Johnson 抛出数学异常或算出一个飞天的数字
        min_val, max_val = TARGET_RANGES[metric]
        clipped_vals = np.clip(raw_vals, min_val, max_val).reshape(-1, 1)

        # 执行单向 Transform (绝对不能用 fit_transform)
        if pt is not None:
            trans_vals = pt.transform(clipped_vals).astype(np.float32)
        else:
            trans_vals = clipped_vals
            
        final_vals = scaler.transform(trans_vals).astype(np.float32)

        # 把转换后的 `0~1` 完美数值覆写回 DataFrame
        df.loc[valid_mask, metric] = final_vals.flatten()
        
        print(f"  -> [{metric:<25}] 转换完毕. 范围: {final_vals.min():.4f} ~ {final_vals.max():.4f}")

    # 4. 导出最终 MTL 训练用表
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print("=" * 60)
    print(f"🎉 MTL 总表已成功导出至: {args.output_csv}")
    print("这张表的数据分布与 Stage 1 的字典绝对咬合，你的预训练权重可以完美识别它！")

if __name__ == "__main__":
    main()