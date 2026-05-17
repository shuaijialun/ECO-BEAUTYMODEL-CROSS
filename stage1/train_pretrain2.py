"""阶段一独立表征预训练（控制层）"""
import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
import pandas as pd
import numpy as np
from tqdm import tqdm
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.model import LandscapeModel  # noqa: E402
from stage1.dataset import create_dataloader  # noqa: E402
from stage1.stage1_config import METRICS_11, COL2ZH, METRIC_CONFIGS  # noqa: E402
from stage1.utils import (  # noqa: E402
    WeightedMSELoss, build_train_loader,
    load_config, set_seed, EarlyStopping,
    create_optimizer_and_scheduler_for_metric, read_csv_multi_encoding,
)
from stage1.logger_stage1 import Stage1MetricLogger  # noqa: E402
from stage1.mathmetrics import calculate_all_metrics


def parse_args():
    p = argparse.ArgumentParser(description='Stage1 独立表征预训练')
    p.add_argument('--config', type=str, default='stage1/stage1_config.yaml', help='配置文件路径')
    return p.parse_args()


def train_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
    model_metric_idx,
    label_metric_idx,
    metric_name,
    grad_clip=1.0,
    scaler=None,
    use_amp=False,
    accumulation_steps=1,
):
    model.train()
    total_loss, num_batches = 0.0, 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1} [{metric_name}]')
    optimizer.zero_grad()
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type='cuda'):
                # 只预测当前指标
                prediction = model(images, task='metric_single', metric_idx=model_metric_idx)
                loss = criterion(prediction.squeeze(), labels[:, label_metric_idx])
                # 损失除以累积步数，保持正确的梯度缩放
                loss = loss / accumulation_steps
            if torch.isnan(loss):
                continue
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            prediction = model(images, task='metric_single', metric_idx=model_metric_idx)
            loss = criterion(prediction.squeeze(), labels[:, label_metric_idx]) / accumulation_steps
            if torch.isnan(loss):
                continue
            loss.backward()
            if (batch_idx + 1) % accumulation_steps == 0:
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


# 验证函数（单个指标）
def validate(model, dataloader, criterion, device, model_metric_idx, label_metric_idx, metric_name):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f'[Val {metric_name}]'):
            images = images.to(device)
            labels = labels.to(device)
            
            # 只验证当前指标
            prediction = model(images, task='metric_single', metric_idx=model_metric_idx)
            loss = criterion(prediction.squeeze(), labels[:, label_metric_idx])
            
            # 注意：这里必须把预测和标签都展平成一维，否则会因为广播导致R²异常巨大
            all_predictions.append(prediction.detach().cpu().numpy().ravel())
            all_targets.append(labels[:, label_metric_idx].detach().cpu().numpy().ravel())
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    
    # 计算多种指标（R^2 / PLCC / SRCC / MAE）
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    metrics = calculate_all_metrics(all_predictions, all_targets)
    r2_score = metrics.get('r2', float('nan'))
    
    return avg_loss, r2_score


# 最新状态快照文件名（用于断点续训）
LATEST_CHECKPOINT_NAME = 'pretrain_stage1_latest.pth'


def save_latest_checkpoint(
    save_dir,
    model,
    metric_idx,
    metric_en_name,
    epoch,
    optimizer,
    scheduler,
    scaler,
    best_val_loss_metric,
    best_r2_metric,
    early_stopper,
    metric_en_names,
    num_metrics,
):
    """保存最新状态快照，用于中断后从断点恢复。"""
    path = os.path.join(save_dir, LATEST_CHECKPOINT_NAME)
    ckpt = {
        'model_state_dict': model.state_dict(),
        'metric_idx': metric_idx,
        'metric_en_name': metric_en_name,
        'epoch': epoch,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss_metric': best_val_loss_metric,
        'best_r2_metric': best_r2_metric,
        'early_stopper_best': early_stopper.best,
        'early_stopper_num_bad_epochs': early_stopper.num_bad_epochs,
        'metric_columns': metric_en_names,
        'num_metrics': num_metrics,
    }
    if scaler is not None:
        ckpt['scaler_state_dict'] = scaler.state_dict()
    torch.save(ckpt, path)


def load_latest_checkpoint_if_resume(save_dir, device):
    """
    若存在最新快照则询问是否恢复，返回 (checkpoint_dict 或 None, 是否恢复)。
    """
    path = os.path.join(save_dir, LATEST_CHECKPOINT_NAME)
    if not os.path.isfile(path):
        return None, False
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as e:
        print(f'⚠️ 加载最新快照失败: {e}')
        return None, False
    try:
        user_input = input(f'发现最新状态快照: {path}\n是否从断点恢复训练？(y/n，回车=n): ').strip().lower()
        if user_input in ('y', 'yes'):
            return ckpt, True
    except Exception:
        pass
    return None, False


def save_checkpoint(model, optimizer, scheduler, epoch, loss, r2, best_path, is_best=False, old_best_path=None):
    """保存当前指标最佳模型。"""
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


def main():
    args = parse_args()

    # 固定随机种子：尽可能最先执行，先用默认值确保全流程可复现
    # 随后加载 config 后再用 config 中的 seed 覆盖（如果不同）
    set_seed(42)

    cfg = load_config(args.config)
    data_cfg = cfg.get('data', {})
    model_cfg = cfg.get('model', {})
    train_cfg = cfg.get('train', {})
    log_cfg = cfg.get('log', {})

    # data
    csv_path = data_cfg.get('csv_path', 'data/Labels/all_metrics_utf8.csv')
    train_csv = data_cfg.get('train_csv', None)
    val_csv = data_cfg.get('val_csv', None)
    images_dir = data_cfg.get('images_dir', 'data/images')
    val_ratio = float(data_cfg.get('val_ratio', 0.2))
    seed = int(data_cfg.get('seed', 42))

    # model
    backbone = model_cfg.get('backbone', 'vit_base_patch16_224')
    pretrained = bool(model_cfg.get('pretrained', True))

    # train
    epochs = int(train_cfg.get('epochs', 20))
    batch_size = int(train_cfg.get('batch_size', 32))
    lr = float(train_cfg.get('lr', 1e-4))
    weight_decay = float(train_cfg.get('weight_decay', 1e-4))
    grad_clip = float(train_cfg.get('grad_clip', 1.0))
    use_amp_cfg = bool(train_cfg.get('use_amp', True))
    accumulation_steps = int(train_cfg.get('accumulation_steps', 2))
    warmup_epochs = int(train_cfg.get('warmup_epochs', 0))
    early_stop_patience = int(train_cfg.get('early_stop_patience', 0))
    num_workers = int(train_cfg.get('num_workers', 4))
    pin_memory = bool(train_cfg.get('pin_memory', True))
    prefetch_factor = int(train_cfg.get('prefetch_factor', 2))
    persistent_workers = bool(train_cfg.get('persistent_workers', True))

    # log / device
    device_str = log_cfg.get('device', 'cuda')
    save_dir = log_cfg.get('save_dir', './checkpoints')
    log_dir = log_cfg.get('log_dir', './logs')

    resume = train_cfg.get('resume', None)

    print(f'✅ 已从配置文件 {args.config} 加载超参数')

    # 固定随机种子
    set_seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    writer = None

    print('=' * 60)
    print('加载数据...')
    print('=' * 60)
    has_split_files = (train_csv is not None and val_csv is not None and
                       os.path.exists(train_csv) and os.path.exists(val_csv))
    if not has_split_files:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f'未找到训练/验证CSV（{train_csv}, {val_csv}），且 csv_path 也不存在：{csv_path}'
            )

        print('未检测到 train_csv/val_csv，从 csv_path 自动划分。')
        df = read_csv_multi_encoding(csv_path)

        n = len(df)
        if n < 2:
            raise ValueError(f'csv_path 样本数过少，无法划分：{n}')

        rng = np.random.RandomState(seed)
        indices = np.arange(n)
        rng.shuffle(indices)

        val_size = max(1, int(n * val_ratio))
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]
        if len(train_idx) == 0:
            # 极端情况下保证训练集至少1条
            train_idx = val_idx[:1]
            val_idx = val_idx[1:]

        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)
    else:
        df_train = read_csv_multi_encoding(train_csv)
        df_val = read_csv_multi_encoding(val_csv)

    # 统一量纲：对所有指标列计算最大绝对值，将 >1 的指标缩放到 0-1
    # 合并 train/val 以在整个数据集上计算范围
    df_all = pd.concat([df_train, df_val], axis=0).reset_index(drop=True)
    cols_all = set(df_all.columns.astype(str))
    metrics_11 = METRICS_11
    # 只保留新的 11 个物理/视觉指标，不再支持旧版 5 指标
    if not all(c in cols_all for c in metrics_11):
        missing = [c for c in metrics_11 if c not in cols_all]
        raise ValueError(
            '当前 CSV 不包含完整的 11 个指标列，请检查 data/Labels/all_metrics_utf8.csv。\n'
            f'缺少的列: {missing}'
        )
    metric_columns = metrics_11
    label_scales = {}
    for col in metric_columns:
        max_abs = float(df_all[col].abs().max())
        if max_abs <= 1.0 or np.isclose(max_abs, 0.0):
            label_scales[col] = 1.0
        else:
            label_scales[col] = max_abs
    print('标签量纲: ' + ', '.join(f'{k}={v:.2f}' for k, v in list(label_scales.items())[:3]) + (' ...' if len(label_scales) > 3 else ''))

    # 如需将划分后的CSV写出到日志目录，便于复现
    if not has_split_files:
        train_csv = os.path.join(log_dir, 'stage1_train_split.csv')
        val_csv = os.path.join(log_dir, 'stage1_val_split.csv')
        df_train.to_csv(train_csv, index=False, encoding='utf-8-sig')
        df_val.to_csv(val_csv, index=False, encoding='utf-8-sig')
        print(f'✅ 已生成训练集CSV: {train_csv} (n={len(df_train)})')
        print(f'✅ 已生成验证集CSV: {val_csv} (n={len(df_val)})')

    # 默认训练loader（含ColorJitter），但会在每个指标训练时按配置动态选择是否禁用
    train_loader_default = create_dataloader(
        csv_path=train_csv, images_dir=images_dir, task='metrics',
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        is_train=True,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
    )
    val_loader = create_dataloader(
        csv_path=val_csv, images_dir=images_dir, task='metrics',
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        is_train=False,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
    )
    print(f'训练集批次数量: {len(train_loader_default)}')
    print(f'验证集批次数量: {len(val_loader)}')

    metric_columns = getattr(train_loader_default.dataset, 'metric_columns', None)
    if not metric_columns:
        raise RuntimeError('无法从数据集中获取 metric_columns，请检查 dataset.py 的指标列识别逻辑。')
    num_metrics = len(metric_columns)
    print(f'检测到指标数量: {num_metrics}')
    print('指标列顺序: ' + ', '.join(metric_columns))
    
    # 模型初始化
    print('=' * 60)
    print('初始化模型...')
    print('=' * 60)
    model = LandscapeModel(backbone_name=backbone, pretrained=pretrained, num_metrics=num_metrics)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'总参数量: {total_params:,}')
    print(f'可训练参数量: {trainable_params:,}')
    
    start_epoch, best_val_loss = 0, float('inf')
    if resume:
        print(f'从检查点恢复: {resume}')
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        # 阶段一按指标分别创建 optimizer/scheduler，这里只恢复模型参数；优化器按指标重新初始化
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = int(checkpoint.get('epoch', 0)) + 1
        best_val_loss = float(checkpoint.get('loss', best_val_loss))
        print(f'从 epoch {start_epoch} 继续（仅恢复模型权重）')

    # 最新状态快照（断点续训）：若存在则询问是否从快照恢复
    resume_latest_ckpt = None
    metric_en_names = list(metric_columns)
    metric_names = [COL2ZH.get(c, c) for c in metric_en_names]

    latest_path = os.path.join(save_dir, LATEST_CHECKPOINT_NAME)
    if os.path.isfile(latest_path):
        ckpt, do_resume = load_latest_checkpoint_if_resume(save_dir, device)
        if do_resume and ckpt is not None:
            # 校验 num_metrics 一致
            ckpt_num = ckpt.get('num_metrics')
            if ckpt_num is not None and int(ckpt_num) != num_metrics:
                print(f'⚠️ 快照的指标数 {ckpt_num} 与当前 {num_metrics} 不一致，跳过恢复。')
            else:
                model.load_state_dict(ckpt['model_state_dict'])
                resume_latest_ckpt = ckpt
                print(f'✅ 已加载最新快照，将从 指标 {ckpt["metric_idx"]+1}/{num_metrics} ({ckpt.get("metric_en_name", "")}) 第 {ckpt["epoch"]+2} 轮 继续训练。')

    print('=' * 60)
    print('开始独立表征预训练（渐进式学习 - 阶段一）')
    print('=' * 60)
    print('训练策略：每个指标独立训练，避免任务干扰')
    print('架构：Encoder-Decoder结构')
    print(f'每个指标训练轮数: {epochs}')
    print('=' * 60)

    # 起始指标 & 训练指标集合：
    # - 若从快照恢复，则从快照中的 metric_idx 开始，默认训练该指标及之后所有指标
    # - 否则允许用户选择要训练的指标列表；未选择则按顺序训练全部
    if resume_latest_ckpt is not None:
        start_index = int(resume_latest_ckpt['metric_idx'])
        selected_indices = list(range(start_index, num_metrics))
        print(f'\n从断点恢复：起始指标序号 = {start_index} ({metric_names[start_index]} / {metric_en_names[start_index]})')
        print(f'本次将训练的指标序号: {selected_indices}')
    else:
        print('\n可训练的指标列表（按当前CSV列顺序）：')
        for idx, (en, zh) in enumerate(zip(metric_en_names, metric_names)):
            print(f'  {idx}: {zh} ({en})')
        # 先让用户选择要训练的指标集合
        selected_indices = list(range(num_metrics))
        try:
            sel_str = input('\n请输入要训练的指标序号列表（用逗号分隔，如 0,2,5；回车=全部）: ').strip()
            if sel_str:
                tmp = []
                for part in sel_str.split(','):
                    part = part.strip()
                    if not part:
                        continue
                    try:
                        v = int(part)
                    except ValueError:
                        continue
                    if 0 <= v < num_metrics:
                        tmp.append(v)
                if tmp:
                    selected_indices = sorted(set(tmp))
        except Exception:
            selected_indices = list(range(num_metrics))
        # 再决定起始序号：默认为所选指标中的最小值
        start_index = selected_indices[0] if selected_indices else 0
        try:
            user_input = input(f'\n请输入起始指标的序号（回车默认 {start_index}）: ').strip()
            if user_input != '':
                start_index = int(user_input)
        except Exception:
            pass
        if start_index < 0:
            start_index = 0
        if start_index >= num_metrics:
            print(f'起始序号 {start_index} 超出范围 [0, {num_metrics-1}]，本次不进行训练。')
            if writer:
                writer.close()
            return
        # 将 start_index 之前的指标从选中集合中移除（视为已完成）
        selected_indices = [i for i in selected_indices if i >= start_index]
        if not selected_indices:
            print('选择的指标在起始序号之前，本次不进行训练。')
            if writer:
                writer.close()
            return
        print(f'\n本次将训练的指标序号: {selected_indices}')

    selected_set = set(selected_indices)

    for metric_idx, (metric_name, metric_en_name) in enumerate(zip(metric_names, metric_en_names)):
        # 跳过未被选中的指标
        if metric_idx not in selected_set:
            print(f'跳过未选指标 {metric_idx+1}/{num_metrics}: {metric_name} ({metric_en_name})')
            continue
        # 跳过起始序号之前的指标（假定它们已经训练完成）
        if metric_idx < start_index:
            print(f'跳过已完成的指标 {metric_idx+1}/{num_metrics}: {metric_name} ({metric_en_name})')
            continue

        print('\n' + '=' * 60)
        print(f'开始训练指标 {metric_idx+1}/{num_metrics}: {metric_name} ({metric_en_name})')
        print('=' * 60)

        # ===== 动态配置：学习率 / loss / 数据增强 =====
        metric_cfg = METRIC_CONFIGS.get(metric_en_name, METRIC_CONFIGS.get('default', {}))
        lr_scale = float(metric_cfg.get('lr_scale', 1.0))
        # 阶段一 Loss 写死：无论 YAML 如何配置，都强制使用 SmoothL1Loss
        loss_type = 'smooth_l1'
        use_color_jitter = bool(metric_cfg.get('use_color_jitter', True))
        csv_path_override = metric_cfg.get('csv_path', None)
        freeze_backbone = bool(metric_cfg.get('freeze_backbone', False))
        # 标签在 DataLoader 中的列索引：
        # - 全局 CSV：labels 含 11 指标，按全局 metric_idx 取列
        # - 单指标 CSV：labels 仅含当前一列，固定用局部索引 0
        label_metric_idx = 0 if csv_path_override else metric_idx

        effective_lr = lr * lr_scale

        # 为当前指标构建日志管理器（文本日志 + stdout/stderr 拦截）
        train_cfg_for_log = {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "effective_lr": effective_lr,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "use_amp": use_amp_cfg,
            "accumulation_steps": accumulation_steps,
            "num_workers": num_workers,
            "warmup_epochs": warmup_epochs,
            "early_stop_patience": early_stop_patience,
        }

        # 日志里仍打印“配置视角”的 loss_type，但明确说明已被代码强制覆盖
        metric_cfg_for_log = dict(metric_cfg) if isinstance(metric_cfg, dict) else {}
        metric_cfg_for_log['loss_type'] = loss_type
        metric_cfg_for_log['loss_note'] = 'stage1 loss 写死在代码中，忽略 yaml 的 loss_type'

        with Stage1MetricLogger(
            base_log_dir=log_dir,
            metric_en_name=metric_en_name,
            train_cfg=train_cfg_for_log,
            metric_cfg=metric_cfg_for_log,
        ) as metric_logger:
            print(
                f'动态配置: lr_scale={lr_scale}, effective_lr={effective_lr:.2e}, '
                f'loss_type={loss_type}(FORCED), use_color_jitter={use_color_jitter}, '
                f'freeze_backbone={freeze_backbone}'
            )

            # 为当前指标创建独立的 TensorBoard 日志目录：与文本日志共用同一目录
            if HAS_TENSORBOARD:
                metric_log_dir = metric_logger.get_run_dir()
                writer = SummaryWriter(log_dir=metric_log_dir)
                print(f'📁 当前指标日志目录: {metric_log_dir}')
            else:
                writer = None

            # Loss 写死：SmoothL1Loss（不再允许按 yaml 切换）
            criterion = nn.SmoothL1Loss()

            # === 数据加载：支持按指标单独 CSV（metric_configs[metric].csv_path），否则用全局 train/val ===
            if csv_path_override:
                # 为当前指标构建专用 train/val CSV 与量纲（仅包含该指标列）
                df_metric = read_csv_multi_encoding(csv_path_override)
                if metric_en_name not in df_metric.columns.astype(str).tolist():
                    raise ValueError(
                        f'csv_path={csv_path_override} 中未找到指标列 {metric_en_name}，'
                        '请确认单指标 CSV 的列名与 metrics_11 一致。'
                    )
                n_m = len(df_metric)
                if n_m < 2:
                    raise ValueError(f'{csv_path_override} 样本数过少，无法划分：{n_m}')
                rng_m = np.random.RandomState(seed)
                idx_all = np.arange(n_m)
                rng_m.shuffle(idx_all)
                val_size_m = max(1, int(n_m * val_ratio))
                val_idx_m = idx_all[:val_size_m]
                train_idx_m = idx_all[val_size_m:]
                if len(train_idx_m) == 0:
                    train_idx_m = val_idx_m[:1]
                    val_idx_m = val_idx_m[1:]
                df_train_m = df_metric.iloc[train_idx_m].reset_index(drop=True)
                df_val_m = df_metric.iloc[val_idx_m].reset_index(drop=True)
                # 单指标量纲
                max_abs_m = float(df_metric[metric_en_name].abs().max())
                scale_m = 1.0 if max_abs_m <= 1.0 or np.isclose(max_abs_m, 0.0) else max_abs_m
                label_scales_m = {metric_en_name: scale_m}
                # 写出专用 train/val CSV（便于复现）
                train_csv_m = os.path.join(log_dir, f'stage1_{metric_en_name}_train_split.csv')
                val_csv_m = os.path.join(log_dir, f'stage1_{metric_en_name}_val_split.csv')
                df_train_m.to_csv(train_csv_m, index=False, encoding='utf-8-sig')
                df_val_m.to_csv(val_csv_m, index=False, encoding='utf-8-sig')
                # 构建 DataLoader
                train_loader = create_dataloader(
                    csv_path=train_csv_m,
                    images_dir=images_dir,
                    task='metrics',
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    is_train=True,
                    use_color_jitter=use_color_jitter,
                    pin_memory=pin_memory,
                    prefetch_factor=prefetch_factor,
                    persistent_workers=persistent_workers,
                )
                val_loader_metric = create_dataloader(
                    csv_path=val_csv_m,
                    images_dir=images_dir,
                    task='metrics',
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    is_train=False,
                    pin_memory=pin_memory,
                    prefetch_factor=prefetch_factor,
                    persistent_workers=persistent_workers,
                )
                current_val_loader = val_loader_metric
            else:
                # 使用全局 train/val（从 data.csv_path 拆分而来），并按 need 开关 ColorJitter
                if use_color_jitter:
                    train_loader = train_loader_default
                else:
                    train_loader = build_train_loader(
                        csv_path=train_csv,
                        images_dir=images_dir,
                        batch_size=batch_size,
                        num_workers=num_workers,
                        use_color_jitter=False,
                        pin_memory=pin_memory,
                        prefetch_factor=prefetch_factor,
                        persistent_workers=persistent_workers,
                    )
                current_val_loader = val_loader

            # === 数据量打印（每个指标开始前）===
            try:
                n_train = len(train_loader.dataset)
            except Exception:
                n_train = -1
            try:
                n_val = len(current_val_loader.dataset)
            except Exception:
                n_val = -1
            print(
                f'📊 数据量: train={n_train} 张, val={n_val} 张 | '
                f'train_batches={len(train_loader)}, val_batches={len(current_val_loader)}'
            )

            # 按指标选择性冻结 backbone
            for p in model.backbone.parameters():
                p.requires_grad = not freeze_backbone

            # 为每个指标创建独立的优化器和调度器（工具层封装：AdamW + ReduceLROnPlateau）
            optimizer, scheduler = create_optimizer_and_scheduler_for_metric(
                model=model,
                metric_idx=metric_idx,
                lr=effective_lr,
                weight_decay=weight_decay,
                epochs=epochs,
                warmup_epochs=warmup_epochs,
                include_backbone=(not freeze_backbone),
                eta_min_ratio=0.01,
            )

            # 写入 TXT：当前指标的 optimizer / loss（便于复现实验与排查差异）
            metric_logger.log_optimizer_and_loss(optimizer=optimizer, criterion=criterion)

            # 创建GradScaler用于混合精度训练
            scaler = None
            use_amp = use_amp_cfg and device.type == 'cuda'
            if use_amp:
                scaler = GradScaler()
                print(f'✅ 启用自动混合精度训练（AMP）')

            # 每个指标的最佳模型路径
            best_model_path_metric = os.path.join(save_dir, f'pretrain_{metric_en_name}_best.pth')
            best_val_loss_metric = float('inf')
            best_r2_metric = -float('inf')
            old_best_path_metric = None
            # 早停器（工具层封装）
            early_stopper = EarlyStopping(patience=early_stop_patience, min_delta=0.0)

            # 断点续训：若从最新快照恢复且当前正是该指标，则从下一轮开始并恢复优化器/调度器/早停状态
            epoch_start = 0
            if resume_latest_ckpt is not None and resume_latest_ckpt.get('metric_idx') == metric_idx:
                epoch_start = int(resume_latest_ckpt['epoch']) + 1
                if epoch_start >= epochs:
                    print(f'  快照显示该指标已训练完 {epochs} 轮，跳过。')
                    if writer is not None:
                        writer.close()
                        writer = None
                    resume_latest_ckpt = None  # 本指标已用完快照，后续指标不再视为恢复
                    continue
                try:
                    optimizer.load_state_dict(resume_latest_ckpt['optimizer_state_dict'])
                    scheduler.load_state_dict(resume_latest_ckpt['scheduler_state_dict'])
                    if scaler is not None and 'scaler_state_dict' in resume_latest_ckpt:
                        scaler.load_state_dict(resume_latest_ckpt['scaler_state_dict'])
                    best_val_loss_metric = float(resume_latest_ckpt.get('best_val_loss_metric', best_val_loss_metric))
                    best_r2_metric = float(resume_latest_ckpt.get('best_r2_metric', best_r2_metric))
                    early_stopper.best = resume_latest_ckpt.get('early_stopper_best')
                    early_stopper.num_bad_epochs = int(resume_latest_ckpt.get('early_stopper_num_bad_epochs', 0))
                except Exception as e:
                    print(f'  ⚠️ 恢复优化器/调度器状态失败: {e}，从第 1 轮重新开始该指标。')
                    epoch_start = 0
                print(f'  从第 {epoch_start + 1}/{epochs} 轮继续训练（断点续训）')
                resume_latest_ckpt = None  # 仅恢复一次

            # 训练当前指标（带早停 + ReduceLROnPlateau）
            for epoch in range(epoch_start, epochs):
                train_loss = train_epoch(
                    model, train_loader, criterion, optimizer, device,
                    epoch, metric_idx, label_metric_idx, metric_name, grad_clip, scaler, use_amp,
                    accumulation_steps,
                )
                val_loss, r2_score = validate(
                    model, current_val_loader, criterion, device,
                    metric_idx, label_metric_idx, metric_name,
                )

                # ReduceLROnPlateau：基于验证损失更新学习率
                scheduler.step(val_loss)

                current_lr = optimizer.param_groups[0]['lr']

                if writer:
                    writer.add_scalar(f'Loss/Train_{metric_en_name}', train_loss,
                                      metric_idx * epochs + epoch)
                    writer.add_scalar(f'Loss/Val_{metric_en_name}', val_loss,
                                      metric_idx * epochs + epoch)
                    writer.add_scalar(f'R2/Val_{metric_en_name}', r2_score,
                                      metric_idx * epochs + epoch)
                    writer.add_scalar(f'LR_{metric_en_name}', current_lr,
                                      metric_idx * epochs + epoch)

                print(f'Epoch {epoch+1}/{epochs} [{metric_name}]:')
                print(f'  训练损失: {train_loss:.4f}')
                print(f'  验证损失: {val_loss:.4f}')
                print(f'  R²分数: {r2_score:.4f}')
                print(f'  学习率: {current_lr:.6f}')

                # 文字版 epoch 总结写入实验日志
                metric_logger.log_epoch_summary(
                    epoch=epoch,
                    total_epochs=epochs,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    r2_score=r2_score,
                    lr=current_lr,
                )

                # 由 EarlyStopping 统一判断是否刷新最佳 / 是否早停
                is_best, should_stop = early_stopper.step(val_loss)
                if is_best:
                    old_best_path_metric = best_model_path_metric if os.path.exists(best_model_path_metric) else None
                    best_val_loss_metric = val_loss
                    best_r2_metric = r2_score
                    # 文本日志记录 best model 事件
                    metric_logger.log_best_model_saved()
                    save_checkpoint(
                        model, optimizer, scheduler, epoch, val_loss, r2_score,
                        best_model_path_metric, is_best=True, old_best_path=old_best_path_metric,
                    )
                    # 总体权重改由离线脚本合并，见 stage1/merge_stage1_checkpoints.py（默认 pretrain_all_metrics_merged.pth）
                else:
                    print('  (未达到最佳，不保存)')

                # ===== 早停机制 =====
                if should_stop:
                    print(f'  早停触发：连续 {early_stop_patience} 轮验证集未提升，提前结束该指标训练。')
                    break

                # 每轮结束保存最新状态快照（供断点续训）
                save_latest_checkpoint(
                    save_dir=save_dir,
                    model=model,
                    metric_idx=metric_idx,
                    metric_en_name=metric_en_name,
                    epoch=epoch,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_val_loss_metric=best_val_loss_metric,
                    best_r2_metric=best_r2_metric,
                    early_stopper=early_stopper,
                    metric_en_names=metric_en_names,
                    num_metrics=num_metrics,
                )

                print('-' * 60)

            print(f'\n✅ {metric_name} 训练完成！最佳验证损失: {best_val_loss_metric:.4f}, 最佳R²: {best_r2_metric:.4f}')

            # 关闭当前指标的 SummaryWriter
            if writer is not None:
                writer.close()
                writer = None
    
    # 多指标总体权重不在此写入，请训练结束后运行 merge_stage1_checkpoints.py，例如：
    #   python stage1/merge_stage1_checkpoints.py --config <与训练相同的 yaml>
    print(f'\n提示: 各指标 best 已保存在 {save_dir}/pretrain_<指标>_best.pth')
    print('      合并为 pretrain_all_metrics_merged.pth（默认）请运行:')
    print('      python stage1/merge_stage1_checkpoints.py --config ' + str(args.config))

    # 全部完成后删除最新快照，避免下次误从“已完成”状态恢复
    if os.path.isfile(latest_path):
        try:
            os.remove(latest_path)
            print(f'已删除断点快照: {latest_path}')
        except Exception as e:
            print(f'⚠️ 删除快照失败: {e}')
    
    print('=' * 60)
    print('独立表征预训练完成！')
    print(f'所有{num_metrics}个指标已独立训练完成')
    print('每个指标的最佳模型已保存在 checkpoints 目录（pretrain_<指标>_best.pth）')
    print('请运行 stage1/merge_stage1_checkpoints.py 生成 pretrain_all_metrics_merged.pth（默认）')
    print('=' * 60)
    print('下一步：使用训练好的模型进行联合表征优化（阶段二）')
    print('=' * 60)


if __name__ == '__main__':
    main()

