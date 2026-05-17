# python
import os
import argparse
from PIL import Image
from glob import glob
import csv
import pandas as pd

import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from model import LandscapeModel

# 简单无标签图片Dataset
class ImageFolderNoLabel(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, os.path.basename(path), path


class ImageCSVWithScore(Dataset):
    """
    读取带 score/final_score 标签的 CSV，并返回 (image_tensor, image_path, true_score)
    """
    def __init__(self, csv_path, images_dir, transform=None):
        self.images_dir = images_dir
        self.transform = transform

        # 多编码读取，兼容中文环境
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
        df = None
        for enc in encodings:
            try:
                df = pd.read_csv(csv_path, encoding=enc)
                break
            except Exception:
                continue
        if df is None:
            df = pd.read_csv(csv_path)

        self.df = df.reset_index(drop=True)
        if 'score' not in self.df.columns and 'final_score' not in self.df.columns:
            raise ValueError('CSV必须包含 score 或 final_score 列')

        # 支持 file_path/image_path/image/image_name
        possible = [c for c in ['file_path', 'image_path', 'image', 'image_name'] if c in self.df.columns]
        if not possible:
            raise ValueError('CSV必须包含 file_path/image_path/image/image_name 其中之一')
        self.path_col = possible[0]

        # 预解析路径
        self.image_paths = []
        self.scores = []
        for _, row in self.df.iterrows():
            raw = str(row[self.path_col]).strip()
            if os.path.isabs(raw):
                p = raw
            else:
                p = os.path.join(self.images_dir, raw)
                if not os.path.exists(p):
                    # 退化：只用文件名拼一次
                    p2 = os.path.join(self.images_dir, os.path.basename(raw))
                    p = p2
            if not os.path.exists(p):
                continue
            if 'score' in row and pd.notna(row['score']):
                s = float(row['score'])
            else:
                s = float(row['final_score'])
            self.image_paths.append(p)
            self.scores.append(s)

        if len(self.image_paths) == 0:
            raise FileNotFoundError('CSV中没有任何可用图片路径（请检查 images_dir 与 CSV 路径列）')

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, path, float(self.scores[idx])

def safe_load_model(model, resume_path, device):
    if not resume_path or not os.path.exists(resume_path):
        print(f'⚠️  未找到检查点: {resume_path}')
        return model

    try:
        checkpoint = torch.load(resume_path, map_location=device)
    except Exception as e:
        print(f'⚠️  加载检查点失败: {e}')
        return model

    # 兼容 checkpoint 可能直接就是 state_dict 的情况
    pretrain_state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model_state = model.state_dict()

    loaded = []
    for k, v in pretrain_state.items():
        if k in model_state and getattr(v, 'shape', None) == model_state[k].shape:
            model_state[k] = v
            loaded.append(k)

    model.load_state_dict(model_state)
    print(f'✅ 成功加载 {len(loaded)} 个参数的预训练权重（来自 {resume_path}）')
    return model


def build_model_from_checkpoint(backbone, resume_path, device):
    """
    根据 checkpoint 推断 num_metrics，避免结构不匹配导致只加载部分权重。
    """
    num_metrics = 5
    if resume_path and os.path.exists(resume_path):
        try:
            ckpt = torch.load(resume_path, map_location='cpu', weights_only=False)
            state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            w = state.get('joint_representation.0.weight', None)
            if isinstance(w, torch.Tensor) and w.ndim == 2 and w.shape[1] % 256 == 0:
                num_metrics = int(w.shape[1] // 256)
        except Exception:
            pass
    model = LandscapeModel(backbone_name=backbone, pretrained=False, num_metrics=num_metrics).to(device)
    model = safe_load_model(model, resume_path, device)
    model.eval()
    return model

def parse_args():
    p = argparse.ArgumentParser(description='利用微调模型对文件夹图片进行美学评分预测')
    p.add_argument('--images_dir', type=str, default='testdata/images', help='待预测图片文件夹（默认 testdata/images）')
    p.add_argument('--csv_path', type=str, default=None, help='带标签的CSV（score/final_score），用于按测试集输出预测（优先于images_dir扫描）')
    p.add_argument('--resume', type=str, default='checkpoints/transfer_best.pth', help='微调后模型路径')
    p.add_argument('--backbone', type=str, default='vit_base_patch16_224', help='Backbone 名称')
    p.add_argument('--batch_size', type=int, default=32, help='推理批次大小')
    p.add_argument('--device', type=str, default='cuda', help='设备：cuda 或 cpu')
    p.add_argument('--out_csv', type=str, default='predictions.csv', help='输出 CSV 文件路径')
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 预处理：Resize 224x224 + Normalize
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # 创建模型并加载权重（按 checkpoint 自动推断 num_metrics）
    model = build_model_from_checkpoint(args.backbone, args.resume, device)

    # 如果提供 csv_path，则按 CSV 做推理并输出 true/pred（恢复到原始量纲）
    if args.csv_path:
        dataset = ImageCSVWithScore(args.csv_path, args.images_dir, transform=transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

        # 优先从阶段三划分信息中读取 score_scale（与训练时一致）
        score_scale = 1.0
        split_info_path = os.path.join(os.path.dirname(args.csv_path), 'stage3_split_info.json')
        if os.path.exists(split_info_path):
            try:
                with open(split_info_path, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                if isinstance(info, dict) and 'score_scale' in info:
                    score_scale = float(info['score_scale'])
                    print(f'从 stage3_split_info.json 读取评分缩放因子 score_scale={score_scale:.4f}')
            except Exception as e:
                print(f'⚠️ 读取 stage3_split_info.json 失败，将退化为从 CSV 自行估计量纲: {e}')

        # 如果 split_info 中没有，退化为根据当前 CSV 的评分最大值估计
        if score_scale == 1.0:
            try:
                scores_col = dataset.scores
                if len(scores_col) > 0:
                    max_abs = float(max(abs(float(s)) for s in scores_col))
                    if max_abs > 1.0 and max_abs > score_scale:
                        score_scale = max_abs
                        print(f'根据 CSV 评分最大值估计 score_scale={score_scale:.4f}')
            except Exception:
                pass

        rows = []
        with torch.no_grad():
            for images, paths, true_scores in loader:
                images = images.to(device)
                preds = model(images, task='scoring')
                preds = preds.detach().cpu().numpy()
                if preds.ndim > 1:
                    preds = preds.reshape(preds.shape[0], -1)[:, 0]
                for pth, t, p in zip(paths, true_scores, preds):
                    # 模型输出在 0-1，将其恢复到原始量纲
                    p_unscaled = float(p) * float(score_scale)
                    rows.append([pth, float(t), p_unscaled])

        with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['path', 'true_score', 'pred_score'])
            for pth, t, p in rows:
                writer.writerow([pth, f'{t:.4f}', f'{p:.4f}'])
        print(f'✅ 推理完成（按CSV），已保存: {args.out_csv}，共 {len(rows)} 条')
        return

    # 否则：扫描 images_dir，无标签推理
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    image_paths = []
    for e in exts:
        image_paths.extend(glob(os.path.join(args.images_dir, e)))
    image_paths = sorted(image_paths)
    if len(image_paths) == 0:
        print(f'⚠️  未在 {args.images_dir} 中找到图片文件')
        return

    dataset = ImageFolderNoLabel(image_paths, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    results = []
    with torch.no_grad():
        for images, basenames, paths in loader:
            images = images.to(device)
            preds = model(images, task='scoring')
            preds = preds.detach().cpu().numpy()
            if preds.ndim > 1:
                preds = preds.reshape(preds.shape[0], -1)[:, 0]
            for name, path, score in zip(basenames, paths, preds):
                results.append((path, name, float(score)))

    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'filename', 'pred_score'])
        for row in results:
            writer.writerow([row[0], row[1], f'{row[2]:.4f}'])

    print(f'✅ 推理完成（无标签），结果已保存到 {args.out_csv}，共预测 {len(results)} 张图片')

if __name__ == '__main__':
    main()