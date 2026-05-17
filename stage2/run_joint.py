"""
Stage2 启动入口（建议运行这个文件）

说明：
- 由于 Windows 多进程 spawn + 编辑器自动保存的原因，`stage2/train_joint.py` 历史上容易被“旧代码片段”回写导致重复。
- 这个 `run_joint.py` 只做控制台入口，其他组件都在 `stage2/` 下模块中，适合作为稳定启动点。
"""

import argparse
import datetime
import os
import sys
from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.model import LandscapeModel  # noqa: E402
from stage1.utils import EarlyStopping, set_seed  # noqa: E402
from visualize_training import TrainingVisualizer  # noqa: E402

from stage2.config_stage2 import load_stage2_cfg  # noqa: E402
from stage2.data_stage2 import (  # noqa: E402
    read_train_val_csv_multi_encoding,
    compute_label_scales,
    build_stage2_loaders,
    map_loss_weights,
    prepare_stage2_train_val_paths,
)
from stage2.trainer_stage2 import (  # noqa: E402
    train_epoch,
    validate,
    save_best_checkpoint,
    save_last_checkpoint,
    append_and_plot_history,
)
from stage2.ema import ModelEMA  # noqa: E402
from stage2.lr_scheduler_stage2 import WarmupCosinePerParamGroupScheduler  # noqa: E402


def _metric_head_param_iter(model):
    return chain.from_iterable(h.parameters() for h in model.metric_heads)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage2 Joint Training 启动入口")
    parser.add_argument("--config", type=str, default="stage2/stage2_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 固定随机种子：尽可能最先执行，先用默认值确保全流程可复现
    # 随后加载 config 后再用 cfg.seed 覆盖（如果不同）
    set_seed(42)
    cfg = load_stage2_cfg(args.config)
    set_seed(cfg.seed)

    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    writer = SummaryWriter(log_dir=cfg.log_dir) if HAS_TENSORBOARD else None
    visualizer = TrainingVisualizer(save_dir=cfg.log_dir)

    train_csv, val_csv = prepare_stage2_train_val_paths(
        csv_path=cfg.csv_path,
        train_csv=cfg.train_csv,
        val_csv=cfg.val_csv,
        auto_split_from_csv=cfg.auto_split_from_csv,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        split_dropna_metrics=cfg.split_dropna_metrics,
        attach_mtl_labels=cfg.attach_mtl_labels,
        images_dir=cfg.images_dir,
        log_dir=cfg.log_dir,
    )
    df_all = read_train_val_csv_multi_encoding(train_csv, val_csv)
    preprocessed_effective = cfg.preprocessed_labels or cfg.attach_mtl_labels
    label_scales = compute_label_scales(df_all, preprocessed_labels=preprocessed_effective)
    train_loader, val_loader, metric_columns = build_stage2_loaders(
        train_csv=train_csv,
        val_csv=val_csv,
        images_dir=cfg.images_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        use_color_jitter=cfg.use_color_jitter,
    )
    print(
        f"[Stage2] 实际训练 CSV: train={train_csv}, val={val_csv} | "
        f"auto_split={cfg.auto_split_from_csv}, attach_mtl={cfg.attach_mtl_labels}, "
        f"preprocessed_labels={preprocessed_effective}"
    )
    print(f"[Stage2] label_scales（预处理后恒为 1.0）: {label_scales}")
    eff_bs = cfg.batch_size * max(1, cfg.accumulation_steps)
    print(
        f"[Stage2] batch_size={cfg.batch_size} × accumulation_steps={cfg.accumulation_steps} "
        f"≈ 等效 batch {eff_bs}（降 OOM 可减小 batch_size 或关闭 use_ema）"
    )
    loss_weights = map_loss_weights(metric_columns, cfg.loss_weights)

    model = LandscapeModel(
        backbone_name=cfg.backbone,
        pretrained=cfg.pretrained,
        num_metrics=len(metric_columns),
    ).to(device)

    if cfg.resume and os.path.exists(cfg.resume):
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model_state = model.state_dict()
        pre_state = ckpt.get("model_state_dict", ckpt)
        for k in list(model_state.keys()):
            if k in pre_state and ("backbone" in k or "metric_heads" in k):
                model_state[k] = pre_state[k]
        model.load_state_dict(model_state)

    if cfg.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    # loss function（来自配置，默认 smooth_l1）
    loss_fn_name = str(getattr(cfg, "loss_fn", "smooth_l1")).lower().strip()
    if loss_fn_name == "smooth_l1":
        criterion = nn.SmoothL1Loss()
    elif loss_fn_name == "mse":
        criterion = nn.MSELoss()
    else:
        print(f"⚠️ 未知 loss_fn={loss_fn_name}，默认使用 SmoothL1Loss")
        criterion = nn.SmoothL1Loss()

    wd = float(cfg.weight_decay)
    if cfg.freeze_backbone:
        param_groups = [
            {
                "params": list(_metric_head_param_iter(model)),
                "lr": float(cfg.lr_metric_heads),
                "weight_decay": wd,
            },
        ]
        base_lrs = [float(cfg.lr_metric_heads)]
        print(
            f"[Stage2] AdamW | 仅 metric_heads | lr={cfg.lr_metric_heads:g}, weight_decay={wd:g}"
        )
    else:
        param_groups = [
            {
                "params": list(model.backbone.parameters()),
                "lr": float(cfg.lr_backbone),
                "weight_decay": wd,
            },
            {
                "params": list(_metric_head_param_iter(model)),
                "lr": float(cfg.lr_metric_heads),
                "weight_decay": wd,
            },
        ]
        base_lrs = [float(cfg.lr_backbone), float(cfg.lr_metric_heads)]
        print(
            f"[Stage2] AdamW 分层 | backbone lr={cfg.lr_backbone:g}, "
            f"metric_heads lr={cfg.lr_metric_heads:g}, weight_decay={wd:g}"
        )

    optimizer = optim.AdamW(param_groups)
    scheduler = WarmupCosinePerParamGroupScheduler(
        optimizer=optimizer,
        base_lrs=base_lrs,
        total_epochs=cfg.epochs,
        warmup_epochs=cfg.warmup_epochs,
        eta_min_ratio=0.01,
    )

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = None
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (TypeError, AttributeError):
            from torch.cuda.amp import GradScaler as _LegacyGradScaler

            scaler = _LegacyGradScaler()

    # EMA 模型（权重平滑，只用于评估与 best 保存）
    ema: ModelEMA | None = None
    if cfg.use_ema:
        ema = ModelEMA(model, decay=cfg.ema_decay, device=device)
        print(f"✅ 启用 EMA 权重平滑, decay={cfg.ema_decay}")

    # 尝试从 joint_last.pth 恢复（中断续训）
    best_loss = float("inf")
    best_r2 = -float("inf")
    best_plcc = -float("inf")
    best_srcc = -float("inf")
    best_path = os.path.join(cfg.save_dir, "joint_best.pth")
    last_path = os.path.join(cfg.save_dir, "joint_last.pth")

    # 文本日志（与阶段一类似的 experiment.txt，带时间戳和超参数）
    txt_log_path = os.path.join(cfg.log_dir, "experiment.txt")
    txt_f = open(txt_log_path, "a", encoding="utf-8")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prefix = f"[{ts}] "
    txt_f.write(f"{prefix}🚀 实验开始: Stage2 Joint Training\n")

    # 设备信息
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        txt_f.write(f"{prefix}设备: CUDA:{idx} - {name}\n")
    else:
        txt_f.write(f"{prefix}设备: CPU\n")

    # 关键训练配置
    txt_f.write(
        f"{prefix}⚙️ 配置: Batch Size={cfg.batch_size}, "
        f"lr_backbone={cfg.lr_backbone}, lr_metric_heads={cfg.lr_metric_heads}, "
        f"freeze_backbone={cfg.freeze_backbone}\n"
    )
    txt_f.write(f"{prefix}  accumulation_steps: {cfg.accumulation_steps}\n")
    txt_f.write(f"{prefix}  warmup_epochs: {cfg.warmup_epochs}\n")
    txt_f.write(f"{prefix}  epochs: {cfg.epochs}\n")
    txt_f.write(f"{prefix}  grad_clip: {cfg.grad_clip}\n")
    txt_f.write(f"{prefix}  num_workers: {cfg.num_workers}\n")
    txt_f.write(f"{prefix}  use_amp: {cfg.use_amp}\n")
    txt_f.write(f"{prefix}  weight_decay: {cfg.weight_decay}\n")
    txt_f.write(f"{prefix}  use_color_jitter: {cfg.use_color_jitter}\n")
    txt_f.write(f"{prefix}  use_ema: {cfg.use_ema}, ema_decay: {cfg.ema_decay}\n")
    txt_f.write(
        f"{prefix}  early_stop: enabled={cfg.early_stop_enabled}, "
        f"patience={cfg.early_stop_patience}\n"
    )

    # Optimizer / Loss 信息（TXT 里明确记录，便于对齐不同实验）
    txt_f.write(f"{prefix}🧠 Optimizer: {optimizer.__class__.__name__} (分层 param_groups)\n")
    try:
        for i, pg in enumerate(optimizer.param_groups):
            txt_f.write(
                f"{prefix}  param_groups[{i}]: lr={pg.get('lr')}, weight_decay={pg.get('weight_decay')}, "
                f"betas={pg.get('betas')}, eps={pg.get('eps')}\n"
            )
    except Exception:
        pass
    txt_f.write(f"{prefix}🧠 Scheduler: {scheduler.__class__.__name__}\n")
    txt_f.write(f"{prefix}🧠 Loss: {criterion.__class__.__name__}\n")

    # 数据与模型配置摘要
    txt_f.write(f"{prefix}  train_csv: {cfg.train_csv}\n")
    txt_f.write(f"{prefix}  val_csv  : {cfg.val_csv}\n")
    txt_f.write(f"{prefix}  images   : {cfg.images_dir}\n")
    txt_f.write(f"{prefix}  backbone : {cfg.backbone}, resume: {cfg.resume}\n")
    txt_f.write(f"{prefix}  freeze_backbone: {cfg.freeze_backbone}\n")

    # Loss 调音台（按数据集 metric_columns 的顺序记录，确保与训练一致）
    txt_f.write(f"{prefix}Loss 调音台:\n")
    for name, w in zip(metric_columns, loss_weights):
        txt_f.write(f"{prefix}  {name}: {float(w)}\n")
    txt_f.write("\n")

    start_epoch = 0
    early_stopper = EarlyStopping(
        patience=(cfg.early_stop_patience if cfg.early_stop_enabled else 0),
        min_delta=0.0,
    )
    if os.path.exists(last_path):
        # 询问是否从第 1 个 epoch 重新开始训练（默认 N = 继续从 joint_last 续训）
        try:
            resp = input("检测到 joint_last.pth，是否从第 1 个 epoch 重新开始训练？(y/N): ").strip().lower()
        except Exception:
            resp = "n"
        if resp == "y":
            print("👉  用户选择从第 1 个 epoch 重新开始训练（忽略 joint_last.pth）。")
        else:
            try:
                ckpt_last = torch.load(last_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt_last["model_state_dict"])
                optimizer.load_state_dict(ckpt_last["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt_last["scheduler_state_dict"])
                start_epoch = int(ckpt_last.get("epoch", 0)) + 1
                print(f"🔄  从 joint_last.pth 恢复训练，继续从 epoch {start_epoch+1} 开始")
            except Exception as e:
                print(
                    f"⚠️  恢复 joint_last.pth 失败（若刚改为分层学习率，请删除 last 后重训）: {e}"
                )

    for epoch in range(start_epoch, cfg.epochs):
        tr_loss, tr_metric_losses = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            grad_clip=cfg.grad_clip,
            scaler=scaler,
            use_amp=use_amp,
            accumulation_steps=cfg.accumulation_steps,
            loss_weights=loss_weights,
            metric_columns=metric_columns,
        )
        # 验证与指标统计：如果启用 EMA，则用 ema_model 进行评估
        eval_model = ema.ema_model if ema is not None else model
        va_loss, r2, plcc, srcc, va_metric_losses = validate(
            model=eval_model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            loss_weights=loss_weights,
            metric_columns=metric_columns,
        )
        scheduler.step(epoch)
        lr = scheduler.get_last_lr()

        # 每个 epoch 结束，更新一次 EMA（对当前训练后权重做一次平滑）
        if ema is not None:
            ema.update(model)

        if writer:
            # 总览
            writer.add_scalar("Loss/Train_Total", tr_loss, epoch)
            writer.add_scalar("Loss/Val_Total", va_loss, epoch)
            writer.add_scalar("Metrics/R2", r2, epoch)
            writer.add_scalar("Metrics/PLCC", plcc, epoch)
            writer.add_scalar("Metrics/SRCC", srcc, epoch)
            if isinstance(lr, (list, tuple)):
                if len(lr) >= 2:
                    writer.add_scalar("LR/backbone", float(lr[0]), epoch)
                    writer.add_scalar("LR/metric_heads", float(lr[1]), epoch)
                elif len(lr) == 1:
                    writer.add_scalar("LR/metric_heads", float(lr[0]), epoch)
            else:
                writer.add_scalar("LR", float(lr), epoch)

            # 拆箱监控：逐指标 Loss（与拆箱监控.md一致）
            for name in metric_columns:
                if name in tr_metric_losses:
                    writer.add_scalar(f"Train_Single_Loss/{name}", tr_metric_losses[name], epoch)
                if name in va_metric_losses:
                    writer.add_scalar(f"Val_Single_Loss/{name}", va_metric_losses[name], epoch)

        if isinstance(lr, (list, tuple)):
            lr_val = float(lr[0])
            lr_str = "/".join(f"{float(x):.2e}" for x in lr)
        else:
            lr_val = float(lr)
            lr_str = f"{lr_val:.2e}"
        append_and_plot_history(
            visualizer,
            cfg.log_dir,
            epoch,
            tr_loss,
            va_loss,
            r2,
            lr_val,
            plcc=plcc,
            srcc=srcc,
        )

        # 每个 epoch 结束后控制台打印（Loss + 宏平均 R2/PLCC/SRCC）
        print(
            f"Epoch {epoch+1}/{cfg.epochs} | "
            f"train_loss={tr_loss:.4f} val_loss={va_loss:.4f} | "
            f"R2={r2:.4f} PLCC={plcc:.4f} SRCC={srcc:.4f} | "
            f"lr={lr_str}"
        )

        # 文本日志按 epoch 记录一行概要（带时间戳）
        ts_ep = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        txt_f.write(
            f"[{ts_ep}] Epoch {epoch+1}/{cfg.epochs} 完结 | "
            f"Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | "
            f"R2: {r2:.4f} | PLCC: {plcc:.4f} | SRCC: {srcc:.4f} | LR: {lr_str}\n"
        )

        # TXT：拆箱监控逐指标 loss（每个 epoch 追加一段）
        txt_f.write(f"[{ts_ep}] Train_Single_Loss:\n")
        for name in metric_columns:
            if name in tr_metric_losses:
                txt_f.write(f"[{ts_ep}]   {name}: {float(tr_metric_losses[name]):.6f}\n")
        txt_f.write(f"[{ts_ep}] Val_Single_Loss:\n")
        for name in metric_columns:
            if name in va_metric_losses:
                txt_f.write(f"[{ts_ep}]   {name}: {float(va_metric_losses[name]):.6f}\n")

        if va_loss < best_loss:
            best_loss = va_loss
            best_r2 = r2
            best_plcc = plcc
            best_srcc = srcc
            # best 始终保存 EMA 权重（如果启用），否则保存原模型
            save_best_checkpoint(eval_model, optimizer, scheduler, epoch, va_loss, r2, best_path)
        # last 一律保存原始训练模型，用于 resume
        save_last_checkpoint(model, optimizer, scheduler, epoch, va_loss, r2, last_path)

        # 早停：按 val_loss 连续无提升判断
        _, should_stop = early_stopper.step(va_loss)
        if should_stop:
            msg = (
                f"触发早停：连续 {cfg.early_stop_patience} 个 epoch 验证集无提升，"
                f"在 epoch {epoch+1} 提前结束训练。"
            )
            print(msg)
            txt_f.write(f"[{ts_ep}] {msg}\n")
            break

    if writer:
        writer.close()
    visualizer.close()

    # 训练结束后的汇总打印与 TXT 日志
    ts_end = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    txt_f.write(
        f"\n[{ts_end}] Final | best_val_loss={best_loss:.4f}, "
        f"best_R2={best_r2:.4f}, best_PLCC={best_plcc:.4f}, best_SRCC={best_srcc:.4f}\n"
    )
    txt_f.write(f"[{ts_end}] best_path: {best_path}\n")
    txt_f.write(f"[{ts_end}] last_path: {last_path}\n")
    txt_f.write("\n")
    txt_f.close()

    print("=" * 60)
    print("阶段二训练完成")
    print(f"best_val_loss: {best_loss:.4f}")
    print(f"best_R2:   {best_r2:.4f}")
    print(f"best_PLCC: {best_plcc:.4f}")
    print(f"best_SRCC: {best_srcc:.4f}")
    print(f"best_path: {best_path}")
    print(f"last_path: {last_path}")
    print("=" * 60)
if __name__ == "__main__":
    main()

