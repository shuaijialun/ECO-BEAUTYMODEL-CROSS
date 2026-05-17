"""
数据检查脚本
功能：检查CSV文件和图片数据是否准备就绪
"""

import pandas as pd
import os
from pathlib import Path

print("=" * 60)
print("第一步：检查数据准备情况")
print("=" * 60)

# ============================================================================
# 第一部分：检查CSV文件
# ============================================================================
csv_path = r'data\Labels\all_metrics_utf8.csv'
print(f"\n1. 检查CSV文件: {csv_path}")

if not os.path.exists(csv_path):
    print(f"❌ CSV文件不存在: {csv_path}")
    exit(1)

# 读取CSV文件
try:
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
except:
    try:
        df = pd.read_csv(csv_path, encoding='gbk')
    except:
        df = pd.read_csv(csv_path, encoding='latin-1')

print(f"✅ CSV文件读取成功")
print(f"   总行数: {len(df)}")
print(f"   列名: {df.columns.tolist()}")

# 检查必需的列
required_cols = ['image', 'green_view', 'sky_openness', 'water_openness', 
                 'natural_element', 'habitat_diversity']
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    print(f"❌ 缺少必需的列: {missing_cols}")
    exit(1)
print(f"✅ 所有必需的列都存在")

# 检查image_path列
if 'image_path' in df.columns:
    print(f"✅ image_path列存在")
else:
    print(f"⚠️  image_path列不存在，将自动从image列生成")

# 检查final_score列
if 'final_score' in df.columns:
    has_score = df['final_score'].notna().sum()
    print(f"✅ final_score列存在，有 {has_score} 个非空值")
    if has_score == 0:
        print(f"⚠️  所有final_score值都为空，微调阶段需要填充此列")
else:
    print(f"⚠️  final_score列不存在，微调阶段需要此列")

# ============================================================================
# 第二部分：检查图片文件
# ============================================================================
images_dir = 'data/images'
print(f"\n2. 检查图片文件夹: {images_dir}")

if not os.path.exists(images_dir):
    print(f"❌ 图片文件夹不存在: {images_dir}")
    exit(1)

# 统计图片数量
image_files = list(Path(images_dir).glob('*.jpg')) + list(Path(images_dir).glob('*.png'))
print(f"✅ 图片文件夹存在")
print(f"   图片文件数量: {len(image_files)}")

# 检查CSV中的图片是否存在
print(f"\n3. 检查CSV中的图片文件是否存在...")
missing_count = 0
sample_missing = []

# 确定图片列
image_col = 'image_path' if 'image_path' in df.columns else 'image'

for idx, row in df.head(100).iterrows():  # 只检查前100个
    if image_col == 'image_path':
        img_path = row['image_path']
        if pd.isna(img_path):
            continue
        full_path = os.path.join('data', img_path)
    else:
        img_name = row['image']
        if pd.isna(img_name):
            continue
        full_path = os.path.join(images_dir, img_name)
    
    if not os.path.exists(full_path):
        missing_count += 1
        if len(sample_missing) < 5:
            sample_missing.append(img_path if image_col == 'image_path' else img_name)

if missing_count > 0:
    print(f"⚠️  在前100个样本中发现 {missing_count} 个图片文件不存在")
    if sample_missing:
        print(f"   示例: {sample_missing[:3]}")
else:
    print(f"✅ 前100个样本的图片文件都存在")

# ============================================================================
# 第三部分：数据统计
# ============================================================================
print(f"\n4. 数据统计信息:")
print(f"   总样本数: {len(df)}")
print(f"   图片文件数: {len(image_files)}")

# 检查指标值的范围
print(f"\n5. 指标值范围检查:")
for col in ['green_view', 'sky_openness', 'water_openness', 'natural_element', 'habitat_diversity']:
    if col in df.columns:
        min_val = df[col].min()
        max_val = df[col].max()
        mean_val = df[col].mean()
        print(f"   {col}: 范围 [{min_val:.4f}, {max_val:.4f}], 均值 {mean_val:.4f}")

print("\n" + "=" * 60)
print("✅ 数据检查完成！可以开始下一步：划分数据集")
print("=" * 60)




