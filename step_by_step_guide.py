"""
分步训练指南脚本
功能：一步一步指导完成整个训练流程
"""

import os
import sys

print("=" * 60)
print("Landscape-ViT 分步训练指南")
print("=" * 60)

# ============================================================================
# 第一步：检查数据
# ============================================================================
print("\n" + "=" * 60)
print("第一步：检查数据准备情况")
print("=" * 60)

csv_path = 'data/labels.csv'
images_dir = 'data/images'

# 检查文件是否存在
checks_passed = True

if not os.path.exists(csv_path):
    print(f"❌ CSV文件不存在: {csv_path}")
    checks_passed = False
else:
    print(f"✅ CSV文件存在: {csv_path}")

if not os.path.exists(images_dir):
    print(f"❌ 图片文件夹不存在: {images_dir}")
    checks_passed = False
else:
    image_count = len([f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))])
    print(f"✅ 图片文件夹存在: {images_dir} ({image_count} 张图片)")

if not checks_passed:
    print("\n❌ 数据检查未通过，请先准备数据")
    sys.exit(1)

print("\n✅ 数据检查通过！")

# ============================================================================
# 第二步：划分数据集
# ============================================================================
print("\n" + "=" * 60)
print("第二步：划分训练集和验证集")
print("=" * 60)

train_csv = 'data/train_labels.csv'
val_csv = 'data/val_labels.csv'

if os.path.exists(train_csv) and os.path.exists(val_csv):
    print(f"✅ 训练集和验证集已存在")
    print(f"   训练集: {train_csv}")
    print(f"   验证集: {val_csv}")
else:
    print(f"⚠️  训练集和验证集不存在，需要运行划分脚本")
    print(f"   运行命令: python split_data.py --csv_path {csv_path} --train_ratio 0.8")
    print(f"   这将生成: {train_csv} 和 {val_csv}")

# ============================================================================
# 第三步：预训练准备
# ============================================================================
print("\n" + "=" * 60)
print("第三步：准备预训练")
print("=" * 60)

checkpoints_dir = 'checkpoints'
logs_dir = 'logs'

os.makedirs(checkpoints_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)

print(f"✅ 创建必要的目录:")
print(f"   {checkpoints_dir}/ - 保存模型检查点")
print(f"   {logs_dir}/ - 保存训练日志")

print(f"\n📝 预训练命令:")
if os.path.exists(train_csv) and os.path.exists(val_csv):
    cmd = f"""python train_pretrain.py \\
    --train_csv {train_csv} \\
    --val_csv {val_csv} \\
    --images_dir {images_dir} \\
    --epochs 50 \\
    --batch_size 32 \\
    --lr 1e-4 \\
    --device cuda"""
else:
    cmd = f"""python train_pretrain.py \\
    --csv_path {csv_path} \\
    --images_dir {images_dir} \\
    --epochs 50 \\
    --batch_size 32 \\
    --lr 1e-4 \\
    --device cuda"""

print(cmd)

# ============================================================================
# 第四步：微调准备
# ============================================================================
print("\n" + "=" * 60)
print("第四步：准备微调（预训练完成后）")
print("=" * 60)

print(f"📝 微调命令（需要先完成预训练）:")
if os.path.exists(train_csv) and os.path.exists(val_csv):
    cmd = f"""python train_finetune.py \\
    --resume checkpoints/pretrain_epoch_X_best.pth \\
    --train_csv {train_csv} \\
    --val_csv {val_csv} \\
    --images_dir {images_dir} \\
    --freeze_epochs 5 \\
    --finetune_epochs 20 \\
    --freeze_lr 1e-3 \\
    --finetune_lr 1e-6 \\
    --batch_size 32 \\
    --device cuda"""
else:
    cmd = f"""python train_finetune.py \\
    --resume checkpoints/pretrain_epoch_X_best.pth \\
    --csv_path {csv_path} \\
    --images_dir {images_dir} \\
    --freeze_epochs 5 \\
    --finetune_epochs 20 \\
    --freeze_lr 1e-3 \\
    --finetune_lr 1e-6 \\
    --batch_size 32 \\
    --device cuda"""

print(cmd)
print(f"\n⚠️  注意：需要将 'pretrain_epoch_X_best.pth' 替换为实际的最佳模型文件名")

# ============================================================================
# 总结
# ============================================================================
print("\n" + "=" * 60)
print("训练流程总结")
print("=" * 60)
print("""
1. ✅ 检查数据（当前步骤）
2. ⏭️  划分数据集: python split_data.py --csv_path data/labels.csv --train_ratio 0.8
3. ⏭️  开始预训练: 运行上面的预训练命令
4. ⏭️  开始微调: 运行上面的微调命令（预训练完成后）
5. ⏭️  查看结果: tensorboard --logdir logs（预训练）或 tensorboard --logdir logs_finetune（微调）

提示：
- 如果GPU显存不足，可以减小batch_size（如16或8）
- 训练过程中可以随时按Ctrl+C停止
- 最佳模型会自动保存在checkpoints目录下
""")

print("=" * 60)




