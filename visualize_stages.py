"""
训练阶段可视化脚本
功能：可视化独立训练阶段和联合训练阶段的训练过程，进行对比分析
"""

import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("警告: tensorboard未安装，将只使用JSON日志文件")


def load_json_history(json_path):
    """从JSON文件加载训练历史"""
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"读取JSON文件失败 {json_path}: {e}")
        return None


def load_tensorboard_logs(log_dir):
    """从TensorBoard日志加载训练历史"""
    if not HAS_TENSORBOARD or not os.path.exists(log_dir):
        return None
    
    try:
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        
        # 获取所有标量标签
        scalar_tags = event_acc.Tags()['scalars']
        
        history = {}
        for tag in scalar_tags:
            scalar_events = event_acc.Scalars(tag)
            history[tag] = {
                'steps': [s.step for s in scalar_events],
                'values': [s.value for s in scalar_events]
            }
        
        return history if history else None
    except Exception as e:
        print(f"读取TensorBoard日志失败 {log_dir}: {e}")
        return None


def extract_metrics_from_tensorboard(tb_history, metric_names):
    """从TensorBoard历史中提取特定指标"""
    metrics = {}
    for name in metric_names:
        # 尝试不同的标签格式
        possible_tags = [
            f'Loss/Train_{name}',
            f'Loss/Val_{name}',
            f'Train_{name}',
            f'Val_{name}',
            name
        ]
        
        for tag in possible_tags:
            if tag in tb_history:
                metrics[name] = {
                    'steps': tb_history[tag]['steps'],
                    'values': tb_history[tag]['values']
                }
                break
    
    return metrics


def plot_stage_comparison(pretrain_history, joint_history, pretrain_tb=None, joint_tb=None, save_path='./visualization_stages.png'):
    """绘制两个阶段的对比图"""
    
    # 从TensorBoard补充数据（如果有）
    if pretrain_tb:
        # 补充独立训练阶段的详细数据
        pass
    
    if joint_tb:
        # 补充联合训练阶段的详细数据
        if 'Loss/Val_Metrics' in joint_tb:
            if 'val_metrics_loss' not in joint_history:
                joint_history['val_metrics_loss'] = joint_tb['Loss/Val_Metrics']['values']
        if 'Loss/Val_Score' in joint_tb:
            if 'val_score_loss' not in joint_history:
                joint_history['val_score_loss'] = joint_tb['Loss/Val_Score']['values']
        if 'R2/Val' in joint_tb:
            if 'r2_score' not in joint_history:
                joint_history['r2_score'] = joint_tb['R2/Val']['values']
    
    # 创建图表
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # ========================================================================
    # 图1: 独立训练阶段 - 5个指标的损失曲线
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    if pretrain_history:
        metric_names = ['绿视率', '天空开敞度', '水体开阔度', '生境多样性', '自然要素率']
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
        
        for i, (name, color) in enumerate(zip(metric_names, colors)):
            # 从历史中提取每个指标的损失
            if 'metrics' in pretrain_history:
                # 如果有分指标的历史
                metric_key = f'metric_{i}_val_loss'
                if metric_key in pretrain_history['metrics']:
                    epochs = pretrain_history['metrics'][metric_key]['epochs']
                    losses = pretrain_history['metrics'][metric_key]['values']
                    ax1.plot(epochs, losses, label=name, color=color, linewidth=2, alpha=0.8)
            
            # 或者使用总损失（如果只有总损失）
            if 'val_loss' in pretrain_history and i == 0:
                epochs = pretrain_history.get('epoch', list(range(len(pretrain_history['val_loss']))))
                ax1.plot(epochs, pretrain_history['val_loss'], 
                        label='总体验证损失', color='red', linewidth=2, linestyle='--', alpha=0.6)
                break
        
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('验证损失', fontsize=11)
        ax1.set_title('阶段一：独立表征训练\n(5个指标独立训练)', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9, loc='upper right')
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, '无独立训练数据', ha='center', va='center', fontsize=12)
        ax1.set_title('阶段一：独立表征训练', fontsize=12, fontweight='bold')
    
    # ========================================================================
    # 图2: 联合训练阶段 - 多任务损失曲线
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    if joint_history:
        # 确定epochs
        max_len = 0
        if 'val_loss' in joint_history:
            max_len = len(joint_history['val_loss'])
        elif 'val_metrics_loss' in joint_history:
            max_len = len(joint_history['val_metrics_loss'])
        elif 'val_score_loss' in joint_history:
            max_len = len(joint_history['val_score_loss'])
        
        epochs = joint_history.get('epoch', list(range(1, max_len + 1)))
        
        if 'val_metrics_loss' in joint_history:
            val_metrics = joint_history['val_metrics_loss']
            if len(val_metrics) == len(epochs):
                ax2.plot(epochs, val_metrics, 
                        label='指标损失', color='#2E86AB', linewidth=2, marker='o', markersize=4)
        if 'val_score_loss' in joint_history:
            val_score = joint_history['val_score_loss']
            if len(val_score) == len(epochs):
                ax2.plot(epochs, val_score, 
                        label='评分损失', color='#A23B72', linewidth=2, marker='s', markersize=4)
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
        ax2.text(0.5, 0.5, '无联合训练数据', ha='center', va='center', fontsize=12)
        ax2.set_title('阶段二：联合优化训练', fontsize=12, fontweight='bold')
    
    # ========================================================================
    # 图3: 训练损失对比
    # ========================================================================
    ax3 = fig.add_subplot(gs[1, 0])
    if pretrain_history and 'train_loss' in pretrain_history:
        epochs_pretrain = pretrain_history.get('epoch', list(range(len(pretrain_history['train_loss']))))
        ax3.plot(epochs_pretrain, pretrain_history['train_loss'], 
                label='阶段一：独立训练', color='#2E86AB', linewidth=2, alpha=0.8)
    
    if joint_history and 'train_loss' in joint_history:
        epochs_joint = joint_history.get('epoch', list(range(len(joint_history['train_loss']))))
        # 调整epoch编号，使其从阶段一结束后开始
        offset = len(pretrain_history['train_loss']) if pretrain_history else 0
        epochs_joint_adjusted = [e + offset for e in epochs_joint]
        ax3.plot(epochs_joint_adjusted, joint_history['train_loss'], 
                label='阶段二：联合训练', color='#A23B72', linewidth=2, alpha=0.8)
    
    if pretrain_history or joint_history:
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('训练损失', fontsize=11)
        ax3.set_title('训练损失对比', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=9, loc='upper right')
        ax3.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图4: 验证损失对比
    # ========================================================================
    ax4 = fig.add_subplot(gs[1, 1])
    if pretrain_history and 'val_loss' in pretrain_history:
        epochs_pretrain = pretrain_history.get('epoch', list(range(len(pretrain_history['val_loss']))))
        ax4.plot(epochs_pretrain, pretrain_history['val_loss'], 
                label='阶段一：独立训练', color='#2E86AB', linewidth=2, alpha=0.8)
    
    if joint_history and 'val_loss' in joint_history:
        epochs_joint = joint_history.get('epoch', list(range(len(joint_history['val_loss']))))
        offset = len(pretrain_history['val_loss']) if pretrain_history else 0
        epochs_joint_adjusted = [e + offset for e in epochs_joint]
        ax4.plot(epochs_joint_adjusted, joint_history['val_loss'], 
                label='阶段二：联合训练', color='#A23B72', linewidth=2, alpha=0.8)
    
    if pretrain_history or joint_history:
        ax4.set_xlabel('Epoch', fontsize=11)
        ax4.set_ylabel('验证损失', fontsize=11)
        ax4.set_title('验证损失对比', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=9, loc='upper right')
        ax4.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图5: 学习率对比
    # ========================================================================
    ax5 = fig.add_subplot(gs[2, 0])
    if pretrain_history and 'lr' in pretrain_history:
        epochs_pretrain = pretrain_history.get('epoch', list(range(len(pretrain_history['lr']))))
        ax5.plot(epochs_pretrain, pretrain_history['lr'], 
                label='阶段一：独立训练', color='#2E86AB', linewidth=2, alpha=0.8)
    
    if joint_history and 'lr' in joint_history:
        epochs_joint = joint_history.get('epoch', list(range(len(joint_history['lr']))))
        offset = len(pretrain_history['lr']) if pretrain_history else 0
        epochs_joint_adjusted = [e + offset for e in epochs_joint]
        ax5.plot(epochs_joint_adjusted, joint_history['lr'], 
                label='阶段二：联合训练', color='#A23B72', linewidth=2, alpha=0.8)
    
    if pretrain_history or joint_history:
        ax5.set_xlabel('Epoch', fontsize=11)
        ax5.set_ylabel('学习率', fontsize=11)
        ax5.set_title('学习率调度对比', fontsize=12, fontweight='bold')
        ax5.set_yscale('log')
        ax5.legend(fontsize=9, loc='upper right')
        ax5.grid(True, alpha=0.3)
    
    # ========================================================================
    # 图6: R²分数（如果有）
    # ========================================================================
    ax6 = fig.add_subplot(gs[2, 1])
    if joint_history and 'r2_score' in joint_history:
        r2_scores = joint_history['r2_score']
        if isinstance(r2_scores, list) and len(r2_scores) > 0:
            epochs_joint = joint_history.get('epoch', list(range(1, len(r2_scores) + 1)))
            if len(epochs_joint) == len(r2_scores):
                ax6.plot(epochs_joint, r2_scores, 
                        label='R²分数', color='#6A994E', linewidth=2, marker='o', markersize=4)
                ax6.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                ax6.set_xlabel('Epoch', fontsize=11)
                ax6.set_ylabel('R²分数', fontsize=11)
                ax6.set_title('阶段二：R²分数变化', fontsize=12, fontweight='bold')
                ax6.legend(fontsize=9, loc='best')
                ax6.grid(True, alpha=0.3)
            else:
                ax6.text(0.5, 0.5, 'R²数据长度不匹配', ha='center', va='center', fontsize=12)
                ax6.set_title('阶段二：R²分数变化', fontsize=12, fontweight='bold')
        else:
            ax6.text(0.5, 0.5, '无R²分数数据', ha='center', va='center', fontsize=12)
            ax6.set_title('阶段二：R²分数变化', fontsize=12, fontweight='bold')
    else:
        ax6.text(0.5, 0.5, '无R²分数数据', ha='center', va='center', fontsize=12)
        ax6.set_title('阶段二：R²分数变化', fontsize=12, fontweight='bold')
    
    # 添加总标题
    fig.suptitle('渐进式学习训练过程可视化\n阶段一：独立表征训练 vs 阶段二：联合优化训练', 
                 fontsize=14, fontweight='bold', y=0.995)
    
    # 保存图片
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'✅ 可视化图表已保存: {save_path}')
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='可视化独立训练和联合训练阶段')
    parser.add_argument('--pretrain_log_dir', type=str, default='./logs',
                       help='独立训练阶段日志目录')
    parser.add_argument('--joint_log_dir', type=str, default='./logs_joint',
                       help='联合训练阶段日志目录')
    parser.add_argument('--output', type=str, default='./visualization_stages.png',
                       help='输出图片路径')
    parser.add_argument('--use_tensorboard', action='store_true',
                       help='使用TensorBoard日志（如果可用）')
    
    args = parser.parse_args()
    
    print('=' * 60)
    print('加载训练历史数据...')
    print('=' * 60)
    
    # 加载独立训练阶段历史
    pretrain_history = None
    pretrain_tb = None
    pretrain_json = os.path.join(args.pretrain_log_dir, 'training_history.json')
    if os.path.exists(pretrain_json):
        print(f'📊 加载独立训练JSON历史: {pretrain_json}')
        pretrain_history = load_json_history(pretrain_json)
    
    if args.use_tensorboard and HAS_TENSORBOARD:
        print(f'📊 尝试加载独立训练TensorBoard日志: {args.pretrain_log_dir}')
        pretrain_tb = load_tensorboard_logs(args.pretrain_log_dir)
        if pretrain_tb:
            print(f'   ✅ 成功加载TensorBoard日志')
    
    # 加载联合训练阶段历史
    joint_history = None
    joint_tb = None
    joint_json = os.path.join(args.joint_log_dir, 'training_history.json')
    if os.path.exists(joint_json):
        print(f'📊 加载联合训练JSON历史: {joint_json}')
        joint_history = load_json_history(joint_json)
    
    if args.use_tensorboard and HAS_TENSORBOARD:
        print(f'📊 尝试加载联合训练TensorBoard日志: {args.joint_log_dir}')
        joint_tb = load_tensorboard_logs(args.joint_log_dir)
        if joint_tb:
            print(f'   ✅ 成功加载TensorBoard日志')
    
    if not pretrain_history and not joint_history:
        print('❌ 错误: 未找到任何训练历史数据')
        print(f'   请检查以下路径:')
        print(f'   - {pretrain_json}')
        print(f'   - {joint_json}')
        return
    
    print('=' * 60)
    print('生成可视化图表...')
    print('=' * 60)
    
    # 生成可视化
    plot_stage_comparison(pretrain_history, joint_history, pretrain_tb, joint_tb, args.output)
    
    print('=' * 60)
    print('可视化完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
