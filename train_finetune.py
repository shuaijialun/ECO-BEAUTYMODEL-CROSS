"""
任务迁移训练脚本（阶段三：任务迁移）
功能：基于阶段二的联合表征模型，训练模型预测美学评分
训练策略：冻结Backbone，只微调回归器（指标瓶颈回归器）
"""

import argparse
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("警告: tensorboard未安装，将跳过日志记录")
from tqdm import tqdm
import numpy as np

from model import LandscapeModel
from stage1.dataset import create_dataloader
from visualize_training import TrainingVisualizer


def read_csv_multi_encoding(path):
    import pandas as pd
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f'✅ 使用编码 {enc} 读取CSV成功: {path}')
            return df
        except Exception as e:
            last_err = e
    raise ValueError(f'无法读取CSV文件（尝试多种编码均失败）: {path}, last_error={last_err}')


def split_csv_three_way(df, seed=42, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError('train_ratio/val_ratio/test_ratio 必须都为正数')
    s = train_ratio + val_ratio + test_ratio
    train_ratio, val_ratio, test_ratio = train_ratio / s, val_ratio / s, test_ratio / s
    n = len(df)
    if n < 3:
        raise ValueError(f'样本数过少，无法三分：n={n}')
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]
    if len(test_idx) == 0:
        test_idx = idx[-1:]
        train_idx = idx[:-2]
        val_idx = idx[-2:-1]
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    return df_train, df_val, df_test


def infer_num_metrics_from_checkpoint(resume_path: str) -> int:
    """
    从 checkpoint 的 metric_heads.* 键推断 num_metrics（不再依赖 joint_representation）。
    """
    num_metrics = 11
    if resume_path and os.path.exists(resume_path):
        try:
            ckpt = torch.load(resume_path, map_location='cpu', weights_only=False)
            state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            if isinstance(state, dict):
                indices = set()
                for k in state.keys():
                    if k.startswith('metric_heads.'):
                        parts = k.split('.')
                        if len(parts) >= 2 and parts[1].isdigit():
                            indices.add(int(parts[1]))
                if indices:
                    num_metrics = max(indices) + 1
        except Exception:
            pass
    return num_metrics


# 训练参数解析
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Landscape-ViT 任务迁移训练（阶段三）')
    
    # 数据相关参数
    parser.add_argument('--csv_path', type=str, default='testdata/AADB_full_with_attributes.csv',
                       help='标签CSV文件路径（如果指定了train_csv和val_csv则忽略）')
    parser.add_argument('--train_csv', type=str, default=None,
                       help='训练集CSV文件路径（如果指定则使用此文件）')
    parser.add_argument('--val_csv', type=str, default=None,
                       help='验证集CSV文件路径（如果指定则使用此文件）')
    parser.add_argument('--test_csv', type=str, default=None,
                       help='测试集CSV文件路径（如果指定则使用此文件；否则自动从csv_path划分）')
    parser.add_argument('--images_dir', type=str, default='testdata/images',
                       help='图像文件夹路径')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='三分划分：训练集比例（默认0.8）')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='三分划分：验证集比例（默认0.1）')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                       help='三分划分：测试集比例（默认0.1）')
    parser.add_argument('--split_seed', type=int, default=42,
                       help='三分划分随机种子（默认42，可复现）')
    
    # 模型相关参数
    parser.add_argument('--backbone', type=str, default='vit_base_patch16_224',
                       help='Backbone模型名称')
    parser.add_argument('--resume', type=str, default='checkpoints/joint_best.pth',
                       help='阶段二联合表征模型路径（默认：joint_best.pth）')
    
    # 训练相关参数
    parser.add_argument('--epochs', type=int, default=30,
                       help='训练轮数（阶段三：30+轮）')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='学习率（微调回归器，仅 score_head）')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减')
    
    # 其他参数
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载进程数')
    parser.add_argument('--device', type=str, default='cuda',
                       help='训练设备（cuda/cpu）')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='模型保存目录')
    parser.add_argument('--log_dir', type=str, default='./logs_transfer',
                       help='日志保存目录')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                       help='梯度裁剪阈值')
    parser.add_argument('--use_amp', action='store_true', default=True,
                       help='使用自动混合精度训练（AMP）以节省显存和加速训练')
    parser.add_argument('--accumulation_steps', type=int, default=2,
                       help='梯度累加步数（模拟更大的批次大小）')
    
    return parser.parse_args()


# 训练一个epoch
def train_epoch(model, dataloader, criterion, optimizer, device, epoch, grad_clip=1.0, 
                scaler=None, use_amp=False, accumulation_steps=1):
    model.train()
    total_loss = 0.0
    num_batches = 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [Train]')
    
    # 只在第一个批次或累积完成后清零梯度
    optimizer.zero_grad()
    
    for batch_idx, (images, scores) in enumerate(pbar):
        images = images.to(device)
        scores = scores.to(device).unsqueeze(1)
        
        # 使用自动混合精度
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                predictions = model(images, task='scoring')
                loss = criterion(predictions, scores)
                # 损失除以累积步数，保持正确的梯度缩放
                loss = loss / accumulation_steps
            
            # 检查NaN
            if torch.isnan(loss):
                print(f'警告: 检测到NaN损失，跳过此批次')
                continue
            
            # 缩放梯度并反向传播（累积梯度）
            scaler.scale(loss).backward()
            
            # 每 accumulation_steps 个批次更新一次参数
            if (batch_idx + 1) % accumulation_steps == 0:
                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            # 不使用混合精度
            predictions = model(images, task='scoring')
            loss = criterion(predictions, scores)
            # 损失除以累积步数，保持正确的梯度缩放
            loss = loss / accumulation_steps
            
            # 检查NaN
            if torch.isnan(loss):
                print(f'警告: 检测到NaN损失，跳过此批次')
                continue
            
            # 反向传播（累积梯度）
            loss.backward()
            
            # 每 accumulation_steps 个批次更新一次参数
            if (batch_idx + 1) % accumulation_steps == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps  # 恢复原始损失值用于记录
        num_batches += 1
        pbar.set_postfix({'loss': f'{loss.item() * accumulation_steps:.4f}'})
    
    # 处理最后一个不完整的累积批次
    if len(dataloader) % accumulation_steps != 0:
        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        optimizer.zero_grad()
    
    return total_loss / num_batches if num_batches > 0 else float('inf')


# 验证函数
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, scores in tqdm(dataloader, desc='[Val]'):
            images = images.to(device)
            scores = scores.to(device).unsqueeze(1)
            predictions = model(images, task='scoring')
            loss = criterion(predictions, scores)
            
            # 展平成一维，避免广播导致 R² 异常
            all_predictions.append(predictions.detach().cpu().numpy().ravel())
            all_targets.append(scores.detach().cpu().numpy().ravel())
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    ss_res = np.sum((all_targets - all_predictions) ** 2)
    ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
    r2_score = 1 - (ss_res / (ss_tot + 1e-8))
    
    return avg_loss, r2_score


# 保存检查点（只保存最佳模型）
def save_checkpoint(model, optimizer, scheduler, epoch, loss, r2, best_path, is_best=False, old_best_path=None):
    """
    保存检查点，只保留最佳模型
    
    Args:
        old_best_path: 旧的最佳模型路径，如果存在则删除
    """
    if is_best:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': loss,
            'r2_score': r2,
        }
        
        # 删除旧的最佳模型
        if old_best_path and os.path.exists(old_best_path):
            try:
                os.remove(old_best_path)
                print(f'🗑️  删除旧的最佳模型: {old_best_path}')
            except Exception as e:
                print(f'⚠️  删除旧模型失败: {e}')
        
        # 保存新的最佳模型
        torch.save(checkpoint, best_path)
        print(f'✅ 保存最佳模型: {best_path} (R²={r2:.4f})')


# ============================================================================
# 第五部分：主训练函数
# 功能：整合所有组件，执行完整的微调流程
# ============================================================================
def main():
    """主训练函数"""
    # 5.1 解析命令行参数
    args = parse_args()
    
    # 5.2 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 5.3 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    writer = SummaryWriter(log_dir=args.log_dir) if HAS_TENSORBOARD else None
    visualizer = TrainingVisualizer(save_dir=args.log_dir)
    
    # ========================================================================
    # 第六部分：数据准备
    # 功能：创建用于微调的数据加载器（使用综合评分标签）
    # ========================================================================
    print('=' * 60)
    print('加载数据...')
    print('=' * 60)
    
    # 6.1 确定训练/验证/测试 CSV 路径；若未提供则从 csv_path 自动三分
    train_csv = args.train_csv
    val_csv = args.val_csv
    test_csv = args.test_csv

    if not (train_csv and val_csv and test_csv):
        if not os.path.exists(args.csv_path):
            raise FileNotFoundError(f'未找到 csv_path: {args.csv_path}')

        df_all = read_csv_multi_encoding(args.csv_path)
        df_train, df_val, df_test = split_csv_three_way(
            df_all,
            seed=args.split_seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )

        os.makedirs(args.log_dir, exist_ok=True)
        train_csv = os.path.join(args.log_dir, 'stage3_train_split.csv')
        val_csv = os.path.join(args.log_dir, 'stage3_val_split.csv')
        test_csv = os.path.join(args.log_dir, 'stage3_test_split.csv')
        df_train.to_csv(train_csv, index=False, encoding='utf-8-sig')
        df_val.to_csv(val_csv, index=False, encoding='utf-8-sig')
        df_test.to_csv(test_csv, index=False, encoding='utf-8-sig')

        split_info = {
            'source_csv': args.csv_path,
            'seed': int(args.split_seed),
            'train_ratio': float(args.train_ratio),
            'val_ratio': float(args.val_ratio),
            'test_ratio': float(args.test_ratio),
            'train_csv': train_csv,
            'val_csv': val_csv,
            'test_csv': test_csv,
            'counts': {
                'train': int(len(df_train)),
                'val': int(len(df_val)),
                'test': int(len(df_test)),
            },
        }
        with open(os.path.join(args.log_dir, 'stage3_split_info.json'), 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)

        print('✅ 已自动完成阶段三三分划分：')
        print(f'  train: {train_csv} ({len(df_train)})')
        print(f'  val  : {val_csv} ({len(df_val)})')
        print(f'  test : {test_csv} ({len(df_test)})')
    else:
        print('✅ 使用用户指定的 train/val/test CSV：')
        print(f'  train: {train_csv}')
        print(f'  val  : {val_csv}')
        print(f'  test : {test_csv}')
        # 读取 train/val 用于计算评分量纲
        df_train = read_csv_multi_encoding(train_csv)
        df_val = read_csv_multi_encoding(val_csv)

    # 统一评分量纲（>1 则缩放到 0-1），与 score_head 的 Sigmoid 输出一致
    df_all_scores = None
    try:
        import pandas as pd  # noqa: F401
        df_all_scores = None
        if df_train is not None and df_val is not None:
            df_all_scores = np.concatenate([
                (df_train['score'] if 'score' in df_train.columns else df_train['final_score']).to_numpy(),
                (df_val['score'] if 'score' in df_val.columns else df_val['final_score']).to_numpy(),
            ], axis=0)
    except Exception:
        df_all_scores = None

    score_scale = 1.0
    if df_all_scores is not None and df_all_scores.size > 0:
        try:
            max_abs = float(np.max(np.abs(df_all_scores.astype(float))))
            if max_abs > 1.0 and not np.isclose(max_abs, 0.0):
                score_scale = max_abs
        except Exception:
            score_scale = 1.0

    # 如果是自动三分的情况，将 score_scale 写回 split_info 供预测脚本使用
    if not (args.train_csv and args.val_csv and args.test_csv):
        try:
            split_info_path = os.path.join(args.log_dir, 'stage3_split_info.json')
            if os.path.exists(split_info_path):
                with open(split_info_path, 'r', encoding='utf-8') as f:
                    info = json.load(f)
            else:
                info = {}
            info['score_scale'] = float(score_scale)
            with open(split_info_path, 'w', encoding='utf-8') as f:
                json.dump(info, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f'⚠️ 写入 score_scale 到 stage3_split_info.json 失败: {e}')

    if score_scale != 1.0:
        print(f'阶段三评分量纲缩放：检测到评分最大值约为 {score_scale:.4f}，将按 score/scale 归一化到 0-1')
    else:
        print('阶段三评分量纲缩放：评分已在 0-1 范围内（或无法检测），不做缩放')

    score_label_scales = {'__score__': score_scale}
    
    # 6.2 创建训练数据加载器（阶段三严禁 ColorJitter，避免污染已冻结的物理指标头）
    train_loader = create_dataloader(
        csv_path=train_csv,
        images_dir=args.images_dir,
        task='scoring',  # 使用综合评分任务
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        is_train=True,
        label_scales=score_label_scales,
        use_color_jitter=False
    )
    
    # 6.3 创建验证数据加载器
    val_loader = create_dataloader(
        csv_path=val_csv,
        images_dir=args.images_dir,
        task='scoring',
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        is_train=False,
        label_scales=score_label_scales
    )

    
    print(f'训练集批次数量: {len(train_loader)}')
    print(f'验证集批次数量: {len(val_loader)}')
    print(f'测试集CSV已生成（用于后续推理）: {test_csv}')
    
    # ========================================================================
    # 第七部分：模型初始化
    # 功能：创建模型并加载阶段二的联合表征权重
    # ========================================================================
    print('=' * 60)
    print('加载阶段二联合表征模型...')
    print('=' * 60)
    
    # 7.1 创建模型
    num_metrics = infer_num_metrics_from_checkpoint(args.resume)
    print(f'检测到 num_metrics={num_metrics}（来自 checkpoint 推断）')
    model = LandscapeModel(backbone_name=args.backbone, pretrained=False, num_metrics=num_metrics)
    model = model.to(device)
    
    # 7.2 加载阶段二权重：仅加载 backbone + metric_heads，score_head 使用当前定义
    if args.resume and os.path.exists(args.resume):
        print(f'从检查点加载: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model_state = model.state_dict()
        pretrain_state = checkpoint['model_state_dict']
        loaded_keys = []
        for key in model_state.keys():
            if key in pretrain_state and ('backbone' in key or 'metric_heads' in key):
                model_state[key] = pretrain_state[key]
                loaded_keys.append(key)
        model.load_state_dict(model_state)
        print(f'✅ 成功加载 {len(loaded_keys)} 个参数（backbone + metric_heads）')
        print('   score_head(11→32→1) 保持新初始化，阶段三仅微调此头')
    else:
        print(f'⚠️  警告: 未找到预训练权重文件 {args.resume}')
        print('   将从头开始训练（不推荐）')
    
    # 7.3 冻结backbone和metric_heads（阶段三：只微调回归器）
    model.freeze_backbone()
    model.freeze_metric_heads()
    print('✅ Backbone和Metric Heads已冻结')
    
    # 统计可训练参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'总参数量: {total_params:,}')
    print(f'可训练参数量: {trainable_params:,} (仅score_head)')
    
    # ========================================================================
    # 第八部分：损失函数和优化器设置（纯净瓶颈回归）
    # 功能：仅训练 score_head，将 11 个物理指标映射为美学评分
    # ========================================================================
    criterion = nn.MSELoss()
    
    # 阶段三优化策略：
    # - 必冻：backbone + metric_heads（上面已调用 freeze_backbone / freeze_metric_heads）
    # - 仅训：score_head（11→32→1），参数量极少
    optimizer = optim.Adam(
        model.score_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    print(f'✅ 阶段三仅微调: score_head (极轻量级，lr={args.lr})')
    
    # 轻量参数下使用标准 CosineAnnealingLR 即可
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # 创建GradScaler用于混合精度训练
    scaler = None
    use_amp = args.use_amp and device.type == 'cuda'
    if use_amp:
        scaler = GradScaler()
        print(f'✅ 启用自动混合精度训练（AMP）')
    
    # ========================================================================
    # 第九部分：任务迁移训练（阶段三）
    # 功能：冻结Backbone，只微调回归器，将物理认知映射为美学判断
    # ========================================================================
    print('=' * 60)
    print('开始第三阶段：任务迁移训练')
    print('=' * 60)
    print('训练策略：冻结Backbone，微调指标瓶颈回归器')
    print(f'训练轮数: {args.epochs}')
    print('目标：将理性的物理认知映射为主观的美学判断')
    print('=' * 60)
    
    # 训练循环
    best_val_loss = float('inf')
    best_r2 = -float('inf')
    best_model_path = os.path.join(args.save_dir, 'transfer_best.pth')
    old_best_path = None
    
    for epoch in range(args.epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, 
                                device, epoch, args.grad_clip, scaler, use_amp, 
                                args.accumulation_steps)
        
        # 验证
        val_loss, r2_score = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        if writer:
            writer.add_scalar('Loss/Train', train_loss, epoch)
            writer.add_scalar('Loss/Val', val_loss, epoch)
            writer.add_scalar('R2/Val', r2_score, epoch)
            writer.add_scalar('LR', current_lr, epoch)
        
        # 更新可视化
        visualizer.update(epoch + 1, train_loss, val_loss, current_lr)
        
        print(f'Epoch {epoch+1}/{args.epochs}:')
        print(f'  训练损失: {train_loss:.4f}')
        print(f'  验证损失: {val_loss:.4f}')
        print(f'  R²分数: {r2_score:.4f}')
        print(f'  学习率: {current_lr:.6f}')
        
        is_best = val_loss < best_val_loss
        if is_best:
            old_best_path = best_model_path if os.path.exists(best_model_path) else None
            best_val_loss = val_loss
            best_r2 = r2_score
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, r2_score,
                          best_model_path, is_best=True, old_best_path=old_best_path)
        else:
            print('  (未达到最佳，不保存)')
        
        print('-' * 60)
    
    if writer:
        writer.close()
    visualizer.close()
    print('=' * 60)
    print('第三阶段：任务迁移训练完成！')
    print(f'最佳验证损失: {best_val_loss:.4f}')
    print(f'最佳R²分数: {best_r2:.4f}')
    print(f'最佳模型已保存: {best_model_path}')
    print(f'训练曲线已保存: {args.log_dir}/training_curves.png')
    print('=' * 60)

    print('提示：测试集预测与导出CSV请使用 predict_score.py（读取上面生成的 stage3_test_split.csv）。')


if __name__ == '__main__':
    main()

