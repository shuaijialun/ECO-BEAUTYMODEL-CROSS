# -*- coding: utf-8 -*-
"""
快速修复CSV文件，添加image_path列
"""
import pandas as pd
import os

# 读取CSV文件（尝试多种编码）
csv_path = 'data/labels.csv'
encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']

df = None
for enc in encodings:
    try:
        df = pd.read_csv(csv_path, encoding=enc)
        print(f'成功使用 {enc} 编码读取')
        break
    except:
        continue

if df is None:
    print('无法读取CSV文件')
    exit(1)

print(f'总行数: {len(df)}')
print(f'列名: {df.columns.tolist()}')

# 找到image列
image_col = None
for col in ['image', 'img', 'filename']:
    if col in df.columns:
        image_col = col
        break

if image_col is None and len(df.columns) > 1:
    image_col = df.columns[1]

print(f'使用图片列: {image_col}')

# 添加image_path列
df['image_path'] = df[image_col].apply(lambda x: f'images/{x}' if pd.notna(x) else None)

# 检查是否需要添加final_score列
if 'final_score' not in df.columns:
    print('注意：未找到final_score列，微调阶段需要此列')
    df['final_score'] = None

# 重新排列列顺序
cols = df.columns.tolist()
if 'image_path' in cols:
    cols.remove('image_path')
    if 'image' in cols:
        idx = cols.index('image')
        cols.insert(idx + 1, 'image_path')
    else:
        cols.insert(1, 'image_path')
    df = df[cols]

# 保存文件
try:
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'✅ 文件已更新: {csv_path}')
    print(f'新列名: {df.columns.tolist()}')
except Exception as e:
    print(f'保存失败: {e}')
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f'✅ 使用utf-8编码保存成功')




