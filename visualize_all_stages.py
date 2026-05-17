"""
三阶段训练过程整合可视化脚本
功能：整合可视化三个阶段（独立表征、联合优化、任务迁移）的训练过程
"""

import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 可选：从TensorBoard日志中补充R²等信息
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def load_json_history(json_path):
    """从JSON文件加载训练历史"""
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"读取JSON文件失败 {json_path}: {e}")
        return None


def load_r2_from_tensorboard(log_dir, tag='R2/Val'):
    """从指定日志目录的TensorBoard事件文件中读取R²曲线（如果可用）"""
    if not HAS_TENSORBOARD or not os.path.exists(log_dir):
        return None
    try:
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        scalar_tags = event_acc.Tags().get('scalars', [])
        if tag not in scalar_tags:
            return None
        events = event_acc.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        return {'steps': steps, 'values': values}
    except Exception as e:
        print(f"读取TensorBoard R²失败 {log_dir}: {e}")
        return None


def plot_all_stages(pretrain_history, joint_history, transfer_history, save_path='./visualization_all_stages.png'):
    """绘制三个阶段的整合可视化图表"""
    
    # 创建大图表
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
    
    # 颜色方案
    colors = {
        'stage1': '#2E86AB',  # 蓝色 - 阶段一
        'stage2': '#A23B72',  # 紫色 - 阶段二
        'stage3': '#F18F01',  # 橙色 - 阶段三
        'metric_colors': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    }
    
    # ========================================================================
    # 图1: 阶段一 - 独立表征训练损失（5个指标）
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    if pretrain_history:
        metric_names = ['绿视率', '天空开敞度', '水体开阔度', '生境多样性', '自然要素率']
        
        # 尝试从历史中提取每个指标的损失
        if 'val_loss' in pretrain_history:
            epochs = pretrain_history.get('epoch', list(range(1, len(pretrain_history['val_loss']) + 1)))
            # 如果只有一个总损失，显示总损失
            if len(epochs) > 0:
                ax1.plot(epochs, pretrain_history['val_loss'], 
                        label='总体验证损失', color=colors['stage1'], linewidth=2, alpha=0.8)
        
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('验证损失', fontsize=11)
        ax1.set_title('阶段一：独立表征训练\n(5个指标独立训练)', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9, loc='upper right')
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=12)
        ax1.set_title('阶段一：独立表征训练', fontsize=12, fontweight='bold')
    
    # ========================================================================
    # 图2: 阶段二 - 联合优化训练损失
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    if joint_history:
        max_len = 0
        if 'val_loss' in joint_history:
            max_len = len(joint_history['val_loss'])
        elif 'val_metrics_loss' in joint_history:
            max_len = len(joint_history['val_metrics_loss'])
        
        epochs = joint_history.get('epoch', list(range(1, max_len + 1)))
        
        if 'val_metrics_loss' in joint_history:
            val_metrics = joint_history['val_metrics_loss']
            if len(val_metrics) == len(epochs):
                ax2.plot(epochs, val_metrics, 
                        label='指标损失', color='#2E86AB', linewidth=2, marker='o', markersize=3)
        
        if 'val_score_loss' in joint_history:
            val_score = joint_history['val_score_loss']
            if len(val_score) == len(epochs):
                ax2.plot(epochs, val_score, 
                        label='评分损失', color='#A23B72', linewidth=2, marker='s', markersize=3)
        
        if 'val_loss' in joint_history:
            val_total = joint_history['val_loss']
            if len(val_total) == len(epochs):
                ax2.plot(epochs, val_total, 
                        label='总损失', color='#C73E1D', linewidth=2, linestyle='--', alpha=0.8)
        
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('验证损失', fontsize=11)
        ax2.set_title('阶段二：联合优化训练\n(多任务学习)', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=9, loc='upper right')
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=12)
        ax2.set_title('阶段二：联合优化训练', fontsize=12, fontweight='bold')
    
    # ========================================================================
    # 图3: 阶段三 - 任务迁移训练损失
    # ========================================================================
    ax3 = fig.add_subplot(gs[0, 2])
    if transfer_history:
        epochs = transfer_history.get('epoch', list(range(1, len(transfer_history.get('train_loss', [])) + 1)))
        
        if 'train_loss' in transfer_history:
            train_loss = transfer_history['train_loss']
            if len(train_loss) == len(epochs):
                ax3.plot(epochs, train_loss, 
                        label='训练损失', color=colors['stage3'], linewidth=2, marker='o', markersize=3)
        
        if 'val_loss' in transfer_history:
            val_loss = transfer_history['val_loss']
            if len(val_loss) == len(epochs):
                ax3.plot(epochs, val_loss, 
                        label='验证损失', color='#C73E1D', linewidth=2, marker='s', markersize=3)
        
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('损失', fontsize=11)
        ax3.set_title('阶段三：任务迁移训练\n(美学评分预测)', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=9, loc='upper right')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=12)
        ax3.set_title('阶段三：任务迁移训练', fontsize=12, fontweight='bold')
    
    # ========================================================================
    # 图4: 三阶段训练损失对比（连续）
    # ========================================================================
    ax4 = fig.add_subplot(gs[1, :])
    offset = 0
    
    if pretrain_history and 'train_loss' in pretrain_history:
        epochs_pretrain = pretrain_history.get('epoch', list(range(len(pretrain_history['train_loss']))))
        ax4.plot(epochs_pretrain, pretrain_history['train_loss'], 
                label='阶段一：独立训练', color=colors['stage1'], linewidth=2.5, alpha=0.8)
        offset = len(pretrain_history['train_loss'])
    
    if joint_history and 'train_loss' in joint_history:
        epochs_joint = joint_history.get('epoch', list(range(len(joint_history['train_loss']))))
        epochs_joint_adjusted = [e + offset for e in epochs_joint]
        ax4.plot(epochs_joint_adjusted, joint_history['train_loss'], 
                label='阶段二：联合训练', color=colors['stage2'], linewidth=2.5, alpha=0.8)
        offset += len(joint_history['train_loss'])
    
    if transfer_history and 'train_loss' in transfer_history:
        epochs_transfer = transfer_history.get('epoch', list(range(len(transfer_history['train_loss']))))
        epochs_transfer_adjusted = [e + offset for e in epochs_transfer]
        ax4.plot(epochs_transfer_adjusted, transfer_history['train_loss'], 
                label='阶段三：任务迁移', color=colors['stage3'], linewidth=2.5, alpha=0.8)
    
    # 添加阶段分隔线
    if pretrain_history and 'train_loss' in pretrain_history:
        stage1_end = len(pretrain_history['train_loss'])
        ax4.axvline(x=stage1_end, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax4.text(stage1_end, ax4.get_ylim()[1] * 0.95, '阶段一结束', 
                ha='right', va='top', fontsize=9, rotation=90, alpha=0.7)
    
    if joint_history and 'train_loss' in joint_history:
        stage2_end = offset
        ax4.axvline(x=stage2_end, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax4.text(stage2_end, ax4.get_ylim()[1] * 0.95, '阶段二结束', 
                ha='right', va='top', fontsize=9, rotation=90, alpha=0.7)
    
    ax4.set_xlabel('累计Epoch', fontsize=12)
    ax4.set_ylabel('训练损失', fontsize=12)
    ax4.set_title('三阶段训练损失对比（连续）', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10, loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图5: 三阶段验证损失对比（连续）
    # ========================================================================
    ax5 = fig.add_subplot(gs[2, :])
    offset = 0
    
    if pretrain_history and 'val_loss' in pretrain_history:
        epochs_pretrain = pretrain_history.get('epoch', list(range(len(pretrain_history['val_loss']))))
        ax5.plot(epochs_pretrain, pretrain_history['val_loss'], 
                label='阶段一：独立训练', color=colors['stage1'], linewidth=2.5, alpha=0.8)
        offset = len(pretrain_history['val_loss'])
    
    if joint_history and 'val_loss' in joint_history:
        epochs_joint = joint_history.get('epoch', list(range(len(joint_history['val_loss']))))
        epochs_joint_adjusted = [e + offset for e in epochs_joint]
        ax5.plot(epochs_joint_adjusted, joint_history['val_loss'], 
                label='阶段二：联合训练', color=colors['stage2'], linewidth=2.5, alpha=0.8)
        offset += len(joint_history['val_loss'])
    
    if transfer_history and 'val_loss' in transfer_history:
        epochs_transfer = transfer_history.get('epoch', list(range(len(transfer_history['val_loss']))))
        epochs_transfer_adjusted = [e + offset for e in epochs_transfer]
        ax5.plot(epochs_transfer_adjusted, transfer_history['val_loss'], 
                label='阶段三：任务迁移', color=colors['stage3'], linewidth=2.5, alpha=0.8)
    
    # 添加阶段分隔线
    if pretrain_history and 'val_loss' in pretrain_history:
        stage1_end = len(pretrain_history['val_loss'])
        ax5.axvline(x=stage1_end, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    if joint_history and 'val_loss' in joint_history:
        stage2_end = offset
        ax5.axvline(x=stage2_end, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    ax5.set_xlabel('累计Epoch', fontsize=12)
    ax5.set_ylabel('验证损失', fontsize=12)
    ax5.set_title('三阶段验证损失对比（连续）', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10, loc='upper right')
    ax5.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图6: R²分数对比（阶段二和阶段三）
    # ========================================================================
    ax6 = fig.add_subplot(gs[3, 0])
    offset = 0
    
    if pretrain_history and 'val_loss' in pretrain_history:
        offset = len(pretrain_history['val_loss'])
    
    if joint_history and 'r2_score' in joint_history:
        r2_scores = joint_history['r2_score']
        if isinstance(r2_scores, list) and len(r2_scores) > 0:
            epochs_joint = joint_history.get('epoch', list(range(1, len(r2_scores) + 1)))
            epochs_joint_adjusted = [e + offset for e in epochs_joint]
            if len(epochs_joint_adjusted) == len(r2_scores):
                ax6.plot(epochs_joint_adjusted, r2_scores, 
                        label='阶段二：R²', color=colors['stage2'], linewidth=2, marker='o', markersize=4)
    
    if transfer_history and 'r2_score' in transfer_history:
        r2_scores = transfer_history['r2_score']
        if isinstance(r2_scores, list) and len(r2_scores) > 0:
            epochs_transfer = transfer_history.get('epoch', list(range(1, len(r2_scores) + 1)))
            offset_transfer = offset
            if joint_history and 'val_loss' in joint_history:
                offset_transfer += len(joint_history['val_loss'])
            epochs_transfer_adjusted = [e + offset_transfer for e in epochs_transfer]
            if len(epochs_transfer_adjusted) == len(r2_scores):
                ax6.plot(epochs_transfer_adjusted, r2_scores, 
                        label='阶段三：R²', color=colors['stage3'], linewidth=2, marker='s', markersize=4)
    
    ax6.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax6.set_xlabel('累计Epoch', fontsize=11)
    ax6.set_ylabel('R²分数', fontsize=11)
    ax6.set_title('R²分数对比', fontsize=12, fontweight='bold')
    ax6.legend(fontsize=9, loc='best')
    ax6.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图7: 学习率对比（三阶段）
    # ========================================================================
    ax7 = fig.add_subplot(gs[3, 1])
    offset = 0
    
    if pretrain_history and 'lr' in pretrain_history:
        epochs_pretrain = pretrain_history.get('epoch', list(range(len(pretrain_history['lr']))))
        ax7.plot(epochs_pretrain, pretrain_history['lr'], 
                label='阶段一', color=colors['stage1'], linewidth=2, alpha=0.8)
        offset = len(pretrain_history['lr'])
    
    if joint_history and 'lr' in joint_history:
        epochs_joint = joint_history.get('epoch', list(range(len(joint_history['lr']))))
        epochs_joint_adjusted = [e + offset for e in epochs_joint]
        ax7.plot(epochs_joint_adjusted, joint_history['lr'], 
                label='阶段二', color=colors['stage2'], linewidth=2, alpha=0.8)
        offset += len(joint_history['lr'])
    
    if transfer_history and 'lr' in transfer_history:
        epochs_transfer = transfer_history.get('epoch', list(range(len(transfer_history['lr']))))
        epochs_transfer_adjusted = [e + offset for e in epochs_transfer]
        ax7.plot(epochs_transfer_adjusted, transfer_history['lr'], 
                label='阶段三', color=colors['stage3'], linewidth=2, alpha=0.8)
    
    ax7.set_xlabel('累计Epoch', fontsize=11)
    ax7.set_ylabel('学习率', fontsize=11)
    ax7.set_title('学习率调度对比', fontsize=12, fontweight='bold')
    ax7.set_yscale('log')
    ax7.legend(fontsize=9, loc='upper right')
    ax7.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图8: 最佳指标汇总
    # ========================================================================
    ax8 = fig.add_subplot(gs[3, 2])
    ax8.axis('off')
    
    # 收集最佳指标
    summary_text = "训练过程汇总\n" + "=" * 30 + "\n\n"
    
    if pretrain_history:
        summary_text += "阶段一：独立表征训练\n"
        if 'val_loss' in pretrain_history:
            best_loss = min(pretrain_history['val_loss'])
            best_epoch = pretrain_history['val_loss'].index(best_loss) + 1
            summary_text += f"  最佳验证损失: {best_loss:.4f}\n"
            summary_text += f"  最佳Epoch: {best_epoch}\n"
        summary_text += "\n"
    
    if joint_history:
        summary_text += "阶段二：联合优化训练\n"
        if 'val_loss' in joint_history:
            best_loss = min(joint_history['val_loss'])
            best_epoch = joint_history['val_loss'].index(best_loss) + 1
            summary_text += f"  最佳验证损失: {best_loss:.4f}\n"
            summary_text += f"  最佳Epoch: {best_epoch}\n"
        if 'r2_score' in joint_history and isinstance(joint_history['r2_score'], list):
            best_r2 = max(joint_history['r2_score'])
            summary_text += f"  最佳R²分数: {best_r2:.4f}\n"
        summary_text += "\n"
    
    if transfer_history:
        summary_text += "阶段三：任务迁移训练\n"
        if 'val_loss' in transfer_history:
            best_loss = min(transfer_history['val_loss'])
            best_epoch = transfer_history['val_loss'].index(best_loss) + 1
            summary_text += f"  最佳验证损失: {best_loss:.4f}\n"
            summary_text += f"  最佳Epoch: {best_epoch}\n"
        if 'r2_score' in transfer_history and isinstance(transfer_history['r2_score'], list):
            best_r2 = max(transfer_history['r2_score'])
            summary_text += f"  最佳R²分数: {best_r2:.4f}\n"
    
    ax8.text(0.1, 0.9, summary_text, transform=ax8.transAxes, 
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 添加总标题
    fig.suptitle('渐进式学习三阶段训练过程整合可视化', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # 保存图片
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'✅ 整合可视化图表已保存: {save_path}')
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='整合可视化三个阶段训练过程')
    parser.add_argument('--pretrain_log_dir', type=str, default='./logs',
                       help='阶段一日志目录')
    parser.add_argument('--joint_log_dir', type=str, default='./logs_joint',
                       help='阶段二日志目录')
    parser.add_argument('--transfer_log_dir', type=str, default='./logs_transfer',
                       help='阶段三日志目录')
    parser.add_argument('--output', type=str, default='./visualization_all_stages.png',
                       help='输出图片路径')
    
    args = parser.parse_args()
    
    print('=' * 60)
    print('加载三阶段训练历史数据...')
    print('=' * 60)
    
    # 加载阶段一历史
    pretrain_history = None
    pretrain_json = os.path.join(args.pretrain_log_dir, 'training_history.json')
    if os.path.exists(pretrain_json):
        print(f'📊 加载阶段一历史: {pretrain_json}')
        pretrain_history = load_json_history(pretrain_json)
        if pretrain_history:
            print(f'   ✅ 成功加载，包含 {len(pretrain_history.get("epoch", []))} 个epoch')
    else:
        print(f'   ⚠️  未找到: {pretrain_json}')
    
    # 加载阶段二历史
    joint_history = None
    joint_json = os.path.join(args.joint_log_dir, 'training_history.json')
    if os.path.exists(joint_json):
        print(f'📊 加载阶段二历史: {joint_json}')
        joint_history = load_json_history(joint_json)
        if joint_history:
            print(f'   ✅ 成功加载，包含 {len(joint_history.get("epoch", []))} 个epoch')
    else:
        print(f'   ⚠️  未找到: {joint_json}')
    
    # 加载阶段三历史
    transfer_history = None
    transfer_json = os.path.join(args.transfer_log_dir, 'training_history.json')
    if os.path.exists(transfer_json):
        print(f'📊 加载阶段三历史: {transfer_json}')
        transfer_history = load_json_history(transfer_json)
        if transfer_history:
            print(f'   ✅ 成功加载，包含 {len(transfer_history.get("epoch", []))} 个epoch')
            # 如果没有r2_score，尝试从TensorBoard中补充
            if ('r2_score' not in transfer_history or
                    not isinstance(transfer_history.get('r2_score'), list) or
                    len(transfer_history.get('r2_score', [])) == 0):
                tb_r2 = load_r2_from_tensorboard(args.transfer_log_dir, tag='R2/Val')
                if tb_r2 and len(tb_r2['values']) > 0:
                    transfer_history['r2_score'] = tb_r2['values']
                    print(f'   ✅ 从TensorBoard补充了阶段三的 {len(tb_r2["values"])} 个R²点')
    else:
        print(f'   ⚠️  未找到: {transfer_json}')
    
    if not pretrain_history and not joint_history and not transfer_history:
        print('❌ 错误: 未找到任何训练历史数据')
        return
    
    print('=' * 60)
    print('生成整合可视化图表...')
    print('=' * 60)
    
    # 生成可视化
    plot_all_stages(pretrain_history, joint_history, transfer_history, args.output)
    
    print('=' * 60)
    print('可视化完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
