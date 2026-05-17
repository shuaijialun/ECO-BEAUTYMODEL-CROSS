"""
=============================================================================
问卷分发助手：专家打分任务智能切分脚本 (Survey Task Splitter)
=============================================================================
【核心功能】
将通过 K-Means 抽样得到的 1000 张精华图片和 CSV 总表，随机打乱后，
均匀等分成 N 份（默认 20 份），每份 50 张图。
它会自动创建 20 个独立的文件夹，每个文件夹就像一个“打包好的问卷弹药库”，包含：
1. 专属的 50 张物理图片 (方便直接全选拖拽上传到问卷星)
2. 这 50 张图对应的小 CSV 表格 (方便后期收回打分时做对照合并)

python split_survey_tasks.py `
    --input_csv ./expert_task.csv `
    --img_dir ./expert_scoring_images `
    --output_dir ./survey_groups `
    --num_groups 20
=============================================================================
"""

import os
import shutil
import argparse
import pandas as pd
import numpy as np

def read_csv_multi_encoding(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    raise ValueError(f"无法读取CSV，请检查文件编码: {path}")

def main():
    parser = argparse.ArgumentParser(description="专家打分任务智能切分工具")
    parser.add_argument("--input_csv", type=str, required=True, help="抽样生成的总任务 CSV")
    parser.add_argument("--img_dir", type=str, required=True, help="抽样出的 1000 张图片所在的文件夹")
    parser.add_argument("--output_dir", type=str, default="./survey_groups", help="输出的总目录")
    parser.add_argument("--num_groups", type=int, default=20, help="切分成的组数/问卷数")
    args = parser.parse_args()

    print("=" * 60)
    print(f"🔪 开始切分问卷任务：目标 {args.num_groups} 组...")
    print("=" * 60)

    # 1. 读取总表并寻找图片列
    df = read_csv_multi_encoding(args.input_csv)
    total_imgs = len(df)
    
    path_col = next((c for c in ["file_path", "image_path", "image", "path"] if c in df.columns), None)
    if not path_col:
        raise ValueError("❌ 未能在 CSV 中找到图片路径列 (请确保列名为 file_path 或 image_path 等)")

    # 2. 极其关键：全局随机打乱 (Shuffle)
    # 这能保证每个专家分到的 50 张图里，都有水、有树、有美、有丑，防止某人一直在看同类型的图
    print("🔀 正在执行全局随机打乱，确保各组样本特征分布均匀...")
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # 3. 计算切分边界
    # np.array_split 可以完美处理不能被整除的情况（比如 1000/20=50，如果 1005/20 也能平滑处理）
    chunks = np.array_split(df, args.num_groups)

    # 4. 创建输出主目录
    if os.path.exists(args.output_dir):
        print(f"⚠️ 发现已存在的输出目录 {args.output_dir}，正在清理旧数据...")
        shutil.rmtree(args.output_dir)
    os.makedirs(args.output_dir)

    # 5. 执行物理切分与拷贝
    success_total = 0
    for i, chunk_df in enumerate(chunks):
        group_idx = i + 1
        group_folder_name = f"Group_{group_idx:02d}" # 生成 Group_01, Group_02...
        group_dir = os.path.join(args.output_dir, group_folder_name)
        img_dest_dir = os.path.join(group_dir, "images")
        
        os.makedirs(img_dest_dir)

        # 导出该组的专属 CSV
        csv_dest = os.path.join(group_dir, f"{group_folder_name}_task.csv")
        chunk_df.to_csv(csv_dest, index=False, encoding="utf-8-sig")

        # 拷贝图片过去
        copied_in_this_group = 0
        for img_rel_path in chunk_df[path_col]:
            src_path = os.path.join(args.img_dir, os.path.basename(str(img_rel_path)))
            if os.path.exists(src_path):
                shutil.copy2(src_path, os.path.join(img_dest_dir, os.path.basename(src_path)))
                copied_in_this_group += 1
                success_total += 1
            else:
                print(f"⚠️ 找不到图片: {src_path}")

        print(f"📦 {group_folder_name} 生成完毕 | 包含图片: {copied_in_this_group} 张")

    print("=" * 60)
    print(f"🏆 全部切分完成！总计成功分装 {success_total}/{total_imgs} 张图片。")
    print(f"📁 请打开 {args.output_dir} 查看你的 20 个问卷弹药库！")

if __name__ == "__main__":
    main()