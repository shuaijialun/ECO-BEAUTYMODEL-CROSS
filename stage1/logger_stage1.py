"""阶段一训练日志：按指标建目录 logs/<metric_en_name>/，写 experiment.txt 与异常。"""
from __future__ import annotations
import datetime
import logging
import os
from typing import Dict, Any, List
import torch


class Stage1MetricLogger:
    """单指标上下文日志：启动信息、配置、每轮总结、未捕获异常。"""

    def __init__(
        self,
        base_log_dir: str,
        metric_en_name: str,
        train_cfg: Dict[str, Any],
        metric_cfg: Dict[str, Any],
    ) -> None:
        self.base_log_dir = base_log_dir
        self.metric_en_name = metric_en_name
        self.train_cfg = train_cfg
        self.metric_cfg = metric_cfg

        self.run_dir: str | None = None
        self.logger: logging.Logger | None = None
        self._handlers: List[logging.Handler] = []

    # 公开给外部，用于复用同一目录创建 TensorBoard 日志
    def get_run_dir(self) -> str:
        if self.run_dir is None:
            # 理论上 __enter__ 已经初始化
            raise RuntimeError("Stage1MetricLogger 尚未初始化 run_dir，请在 with 块中使用。")
        return self.run_dir

    def __enter__(self) -> "Stage1MetricLogger":
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        # 日志目录：固定为 logs/<metric_en_name>/
        self.run_dir = os.path.join(self.base_log_dir, self.metric_en_name)
        os.makedirs(self.run_dir, exist_ok=True)

        # 配置 logger
        self.logger = logging.getLogger(f"stage1.{self.metric_en_name}.{ts}")
        self.logger.setLevel(logging.INFO)

        log_txt_path = os.path.join(self.run_dir, "experiment.txt")
        # 追加写入，多次实验日志按时间顺序累积
        fh = logging.FileHandler(log_txt_path, mode="a", encoding="utf-8")
        # 日志格式示例：[2026-03-06 14:30:00] 消息
        fmt = logging.Formatter("[%(asctime)s] %(message)s")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)
        self._handlers.append(fh)

        # 记录启动信息和配置
        self._log_header()

        return self

    def _log_header(self) -> None:
        assert self.logger is not None
        # 启动行
        self.logger.info("🚀 实验开始: ViT预训练 (metric=%s)", self.metric_en_name)

        # 设备 / 显卡信息
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            self.logger.info(f"设备: CUDA:{idx} - {name}")
        else:
            self.logger.info("设备: CPU")

        # 记录关键训练配置
        # 关键配置摘要行（示例中只展示 Batch Size 与 LR）
        bs = self.train_cfg.get("batch_size", "?")
        lr = self.train_cfg.get("lr", "?")
        self.logger.info("⚙️ 配置: Batch Size=%s, LR=%s", bs, lr)

        # 其余配置可选择性记录为多行详情（便于排查）
        for k in sorted(self.train_cfg.keys()):
            if k in ("batch_size", "lr"):
                continue
            self.logger.info("  %s: %s", k, self.train_cfg[k])

        # 记录当前指标的动态配置（如 lr_scale / loss_type 等）
        if self.metric_cfg:
            self.logger.info("指标动态配置:")
            for k, v in self.metric_cfg.items():
                self.logger.info(f"  {k}: {v}")

    def log_epoch_summary(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float,
        r2_score: float,
        lr: float,
    ) -> None:
        """记录每个 Epoch 的文字版总结（不重复记录中间的 print 细节）。"""
        assert self.logger is not None
        self.logger.info(
            "Epoch %d/%d 完结 | Train Loss: %.4f | Val Loss: %.4f | R2: %.4f | LR: %.6f",
            epoch + 1,
            total_epochs,
            float(train_loss),
            float(val_loss),
            float(r2_score),
            float(lr),
        )

    def log_best_model_saved(self) -> None:
        """记录发现新的最佳模型。"""
        assert self.logger is not None
        self.logger.info("✅ 发现新 Best Model，已保存！")

    def log_optimizer_and_loss(self, optimizer: object, criterion: object) -> None:
        """
        记录“运行时组件信息”（优化器与 Loss），用于排查训练行为差异。
        注意：optimizer/criterion 在训练脚本中往往是在 __enter__ 之后才创建，因此单独提供此方法。
        """
        assert self.logger is not None

        opt_name = getattr(optimizer, "__class__", type("x", (), {})).__name__
        loss_name = getattr(criterion, "__class__", type("x", (), {})).__name__

        self.logger.info("🧠 Optimizer: %s", opt_name)
        try:
            # param_groups 通常包含 lr/weight_decay/betas/eps 等关键信息
            pg0 = getattr(optimizer, "param_groups", [{}])[0] or {}
            opt_lr = pg0.get("lr", None)
            opt_wd = pg0.get("weight_decay", None)
            opt_betas = pg0.get("betas", None)
            opt_eps = pg0.get("eps", None)
            self.logger.info("  optimizer.param_groups[0]: lr=%s, weight_decay=%s, betas=%s, eps=%s", opt_lr, opt_wd, opt_betas, opt_eps)
        except Exception:
            # 不阻塞训练
            pass

        self.logger.info("🧠 Loss: %s", loss_name)

    def __exit__(self, exc_type, exc, tb) -> None:
        # 记录未捕获的异常（Traceback）
        if exc_type is not None and self.logger is not None:
            self.logger.error("训练过程中出现未处理异常：", exc_info=(exc_type, exc, tb))

        # 关闭所有 handler
        if self.logger is not None:
            for h in self._handlers:
                try:
                    h.close()
                    self.logger.removeHandler(h)
                except Exception:
                    pass

        self._handlers.clear()

