"""
添加image_path列到CSV文件
功能：为labels.csv添加image_path列，指向images文件夹下的图片文件
"""

import pandas as pd
import os


# ============================================================================
# 第一部分：读取CSV文件
# 功能：尝试多种编码方式读取CSV文件
# ============================================================================
def read_csv_with_encoding(csv_path):
    """
    尝试多种编码方式读取CSV文件
    
    Args:
        csv_path: CSV文件路径
    
    Returns:
        DataFrame: 读取的数据框
    """
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312', 'latin-1']
    
    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            print(f'✅ 成功使用 {encoding} 编码读取文件')
            return df
        except Exception as e:
            continue
    
    raise ValueError('无法读取CSV文件，请检查文件编码')


# ============================================================================
# 第二部分：添加image_path列
# 功能：根据image列（或第一列）添加完整的图片路径
# ============================================================================
def add_image_path(df, images_dir='images', image_col=None):
    """
    添加image_path列
    
    Args:
        df: 数据框
        images_dir: 图片文件夹名称（相对于CSV文件）
        image_col: 包含图片文件名的列名，如果为None则自动检测
    
    Returns:
        DataFrame: 添加了image_path列的数据框
    """
    # 2.1 自动检测图片列
    if image_col is None:
        # 常见的图片列名
        possible_cols = ['image', 'img', 'filename', 'file_name', '图片', '文件名']
        for col in possible_cols:
            if col in df.columns:
                image_col = col
                break
        
        # 如果没找到，使用第二列（通常第一列是索引）
        if image_col is None and len(df.columns) > 1:
            image_col = df.columns[1]
            print(f'⚠️  未找到明确的图片列，使用第二列: {image_col}')
        elif image_col is None:
            raise ValueError('无法找到图片列，请手动指定image_col参数')
    
    print(f'使用图片列: {image_col}')
    
    # 2.2 添加image_path列
    # 如果image列的值已经包含路径，直接使用；否则添加images_dir前缀
    def create_path(image_name):
        if pd.isna(image_name):
            return None
        image_name = str(image_name).strip()
        # 如果已经是完整路径，直接返回
        if os.path.sep in image_name or '/' in image_name:
            return image_name
        # 否则添加images_dir前缀
        return os.path.join(images_dir, image_name)
    
    df['image_path'] = df[image_col].apply(create_path)
    
    # 2.3 检查图片文件是否存在
    print('=' * 60)
    print('检查图片文件...')
    print('=' * 60)
    
    csv_dir = os.path.dirname(os.path.abspath('data/labels.csv'))
    missing_count = 0
    total_count = len(df)
    
    for idx, path in enumerate(df['image_path']):
        if pd.isna(path):
            continue
        full_path = os.path.join(csv_dir, path)
        if not os.path.exists(full_path):
            missing_count += 1
            if missing_count <= 5:  # 只显示前5个缺失的文件
                print(f'⚠️  图片不存在: {path}')
    
    if missing_count > 0:
        print(f'⚠️  共有 {missing_count}/{total_count} 个图片文件不存在')
    else:
        print(f'✅ 所有图片文件都存在 ({total_count} 个)')
    
    return df


# ============================================================================
# 第三部分：检查并添加final_score列（如果需要）
# 功能：如果CSV中没有final_score列，添加一个占位列
# ============================================================================
def check_final_score(df, add_if_missing=False):
    """
    检查final_score列是否存在
    
    Args:
        df: 数据框
        add_if_missing: 如果缺失是否添加占位列
    
    Returns:
        DataFrame: 可能添加了final_score列的数据框
        bool: final_score列是否存在
    """
    has_final_score = 'final_score' in df.columns
    
    if not has_final_score:
        print('⚠️  CSV文件中没有final_score列')
        if add_if_missing:
            print('添加final_score占位列（值为NaN，需要后续填充）')
            df['final_score'] = None
        else:
            print('提示：微调阶段需要final_score列，请手动添加或使用--add_final_score参数')
    
    return df, has_final_score


# ============================================================================
# 第四部分：主函数
# 功能：整合所有功能，处理CSV文件
# ============================================================================
def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='为labels.csv添加image_path列')
    parser.add_argument('--csv_path', type=str, default='data/labels.csv',
                       help='CSV文件路径')
    parser.add_argument('--images_dir', type=str, default='images',
                       help='图片文件夹名称（相对于CSV文件）')
    parser.add_argument('--image_col', type=str, default=None,
                       help='包含图片文件名的列名（自动检测）')
    parser.add_argument('--add_final_score', action='store_true',
                       help='如果缺少final_score列，添加占位列')
    parser.add_argument('--output', type=str, default=None,
                       help='输出文件路径（默认覆盖原文件）')
    
    args = parser.parse_args()
    
    print('=' * 60)
    print('处理CSV文件')
    print('=' * 60)
    print(f'CSV文件: {args.csv_path}')
    print(f'图片文件夹: {args.images_dir}')
    
    # 4.1 读取CSV文件
    print('=' * 60)
    print('读取CSV文件...')
    print('=' * 60)
    df = read_csv_with_encoding(args.csv_path)
    print(f'总行数: {len(df)}')
    print(f'列名: {df.columns.tolist()}')
    print(f'前5行数据:')
    print(df.head())
    
    # 4.2 添加image_path列
    print('=' * 60)
    print('添加image_path列...')
    print('=' * 60)
    df = add_image_path(df, images_dir=args.images_dir, image_col=args.image_col)
    
    # 4.3 检查final_score列
    print('=' * 60)
    print('检查final_score列...')
    print('=' * 60)
    df, has_final_score = check_final_score(df, add_if_missing=args.add_final_score)
    
    # 4.4 重新排列列的顺序（将image_path放在前面）
    cols = df.columns.tolist()
    if 'image_path' in cols:
        cols.remove('image_path')
        # 将image_path放在image列之后
        if 'image' in cols:
            image_idx = cols.index('image')
            cols.insert(image_idx + 1, 'image_path')
        else:
            cols.insert(1, 'image_path')
        df = df[cols]
    
    # 4.5 保存文件
    output_path = args.output if args.output else args.csv_path
    print('=' * 60)
    print('保存文件...')
    print('=' * 60)
    
    # 尝试使用utf-8-sig编码保存（Excel兼容）
    try:
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f'✅ 文件已保存: {output_path}')
    except Exception as e:
        print(f'⚠️  使用utf-8-sig保存失败，尝试utf-8: {e}')
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f'✅ 文件已保存: {output_path}')
    
    # 4.6 显示结果摘要
    print('=' * 60)
    print('处理完成！')
    print('=' * 60)
    print(f'总行数: {len(df)}')
    print(f'列名: {df.columns.tolist()}')
    print(f'image_path列已添加')
    if has_final_score:
        print(f'✅ final_score列存在')
    else:
        print(f'⚠️  final_score列不存在（微调阶段需要）')
    print('=' * 60)


if __name__ == '__main__':
    main()




