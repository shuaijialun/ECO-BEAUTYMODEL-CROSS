"""
快速修复CSV文件 - 添加image_path列
直接运行: python quick_fix_csv.py
"""

import pandas as pd
import sys

print("=" * 60)
print("修复CSV文件 - 添加image_path列")
print("=" * 60)

csv_path = 'data/labels.csv'

# 尝试读取文件
print("读取CSV文件...")
try:
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    print("✅ 使用utf-8-sig编码读取成功")
except:
    try:
        df = pd.read_csv(csv_path, encoding='gbk')
        print("✅ 使用gbk编码读取成功")
    except:
        df = pd.read_csv(csv_path, encoding='latin-1')
        print("✅ 使用latin-1编码读取成功")

print(f"总行数: {len(df)}")
print(f"当前列名: {df.columns.tolist()}")

# 检查是否已有image_path列
if 'image_path' in df.columns:
    print("✅ image_path列已存在")
    sys.exit(0)

# 找到image列
image_col = None
for col in ['image', 'img', 'filename', 'file_name']:
    if col in df.columns:
        image_col = col
        break

if image_col is None:
    # 尝试使用第二列
    if len(df.columns) >= 2:
        image_col = df.columns[1]
        print(f"⚠️  使用第二列作为图片列: {image_col}")
    else:
        print("❌ 无法找到图片列")
        sys.exit(1)

print(f"使用图片列: {image_col}")

# 添加image_path列
print("添加image_path列...")
df['image_path'] = df[image_col].apply(lambda x: f'images/{x}' if pd.notna(x) else None)

# 检查final_score列
if 'final_score' not in df.columns:
    print("⚠️  未找到final_score列（微调阶段需要）")
    df['final_score'] = None

# 重新排列列顺序：将image_path放在image之后
cols = list(df.columns)
if 'image_path' in cols:
    cols.remove('image_path')
    if image_col in cols:
        idx = cols.index(image_col)
        cols.insert(idx + 1, 'image_path')
    else:
        cols.insert(1, 'image_path')
    df = df[cols]

# 保存文件
print("保存文件...")
try:
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ 文件已更新: {csv_path}")
except:
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✅ 文件已更新（使用utf-8编码）: {csv_path}")

print("=" * 60)
print("处理完成！")
print(f"新列名: {df.columns.tolist()}")
print("=" * 60)




