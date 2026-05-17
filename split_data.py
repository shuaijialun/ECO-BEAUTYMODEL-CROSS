"""
数据划分工具脚本
功能：将数据集划分为训练集和验证集
"""

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================================
# 第一部分：参数解析
# 功能：定义命令行参数
# ============================================================================
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='划分数据集为训练集和验证集')
    parser.add_argument('--csv_path', type=str, default='data/labels.csv',
                       help='原始CSV文件路径')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='训练集比例（默认0.8，即80%）')
    parser.add_argument('--random_state', type=int, default=42,
                       help='随机种子，确保结果可复现')
    parser.add_argument('--output_train', type=str, default='data/train_labels.csv',
                       help='训练集CSV输出路径')
    parser.add_argument('--output_val', type=str, default='data/val_labels.csv',
                       help='验证集CSV输出路径')
    return parser.parse_args()


# ============================================================================
# 第二部分：主函数
# 功能：读取CSV文件，划分数据集，保存结果
# ============================================================================
def main():
    """主函数"""
    # 2.1 解析参数
    args = parse_args()
    
    # 2.2 读取CSV文件（尝试多种编码）
    print('=' * 60)
    print('读取数据...')
    print('=' * 60)
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
    df = None
    for enc in encodings:
        try:
            df = pd.read_csv(args.csv_path, encoding=enc)
            print(f'✅ 使用 {enc} 编码读取成功')
            break
        except:
            continue
    if df is None:
        raise ValueError('无法读取CSV文件，请检查文件编码')
    print(f'总样本数: {len(df)}')
    
    # 2.3 划分数据集
    print('=' * 60)
    print('划分数据集...')
    print('=' * 60)
    train_df, val_df = train_test_split(
        df,
        train_size=args.train_ratio,
        random_state=args.random_state,
        shuffle=True
    )
    
    print(f'训练集样本数: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)')
    print(f'验证集样本数: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)')
    
    # 2.4 保存结果
    print('=' * 60)
    print('保存结果...')
    print('=' * 60)
    try:
        train_df.to_csv(args.output_train, index=False, encoding='utf-8-sig')
        val_df.to_csv(args.output_val, index=False, encoding='utf-8-sig')
    except:
        train_df.to_csv(args.output_train, index=False, encoding='utf-8')
        val_df.to_csv(args.output_val, index=False, encoding='utf-8')
    print(f'✅ 训练集已保存: {args.output_train}')
    print(f'✅ 验证集已保存: {args.output_val}')
    print('=' * 60)


if __name__ == '__main__':
    main()

