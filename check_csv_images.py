"""
检查 data/Labels/all_metrics_utf8.csv 中的图片路径与 data/images 下实际文件是否对应。
逻辑与 stage1/dataset.py 的 _resolve_image_path + 文件名索引 一致。
"""
import os
import sys
import io

# 保证 Windows 控制台输出 UTF-8，便于查看中文
if sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# 项目根目录
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "stage1"))

import pandas as pd
from dataset import _build_filename_index

def main():
    csv_path = os.path.join(ROOT, "data", "Labels", "all_metrics_utf8.csv")
    images_dir = os.path.join(ROOT, "data", "images")

    if not os.path.isfile(csv_path):
        print(f"CSV 不存在: {csv_path}")
        return
    if not os.path.isdir(images_dir):
        print(f"图片目录不存在: {images_dir}")
        return

    # 读取 CSV（多编码）
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            print(f"已用编码 {enc} 读取 CSV，共 {len(df)} 行")
            break
        except Exception as e:
            continue
    else:
        print("无法读取 CSV")
        return

    # 路径列
    path_col = None
    for c in ["file_path", "image_path", "image", "image_name"]:
        if c in df.columns:
            path_col = c
            break
    if not path_col:
        print("CSV 中未找到 file_path / image_path / image / image_name 列")
        return

    # 建立 data/images 下 文件名 -> 完整路径 索引（与 dataset 一致）
    filename_index, total_scanned = _build_filename_index(images_dir)
    total_files = len(filename_index)
    if total_scanned == total_files:
        print(f"data/images 下共索引到 {total_files} 个图片文件")
    else:
        print(f"data/images 下扫描 {total_scanned} 个文件，{total_files} 个唯一文件名")

    # 逐行检查：先看 CSV 中的路径是否存在，再用文件名索引兜底
    resolved_as_path = 0   # 直接路径存在
    resolved_as_basename = 0 # 通过文件名在索引中找到
    missing = 0
    missing_examples = []

    for idx, row in df.iterrows():
        raw = row.get(path_col)
        if pd.isna(raw) or not str(raw).strip():
            missing += 1
            if len(missing_examples) < 5:
                missing_examples.append(f"(空或NaN, row={idx+2})")
            continue

        raw = str(raw).strip()
        candidates = []

        if os.path.isabs(raw):
            candidates.append(raw)
        else:
            norm = raw.replace("\\", "/")
            images_norm = images_dir.replace("\\", "/")
            if images_norm in norm or norm.startswith(images_norm):
                candidates.append(os.path.normpath(raw))
            candidates.append(os.path.join(images_dir, raw))
            basename = os.path.basename(raw)
            if basename:
                candidates.append(os.path.join(images_dir, basename))

        found = False
        for p in candidates:
            if os.path.isfile(p):
                found = True
                if p == raw or os.path.normpath(p) == os.path.normpath(raw):
                    resolved_as_path += 1
                else:
                    resolved_as_basename += 1
                break

        if not found:
            basename = os.path.basename(raw)
            if basename and basename in filename_index:
                found = True
                resolved_as_basename += 1
            else:
                missing += 1
                if len(missing_examples) < 10:
                    missing_examples.append(raw[:80] + ("..." if len(raw) > 80 else ""))

    total = len(df)
    ok = resolved_as_path + resolved_as_basename
    print()
    print("=" * 60)
    print("检查结果（与 dataset 解析逻辑一致）")
    print("=" * 60)
    print(f"CSV 总行数:        {total}")
    print(f"能对应到实际文件:  {ok}  ({100*ok/total:.2f}%)")
    print(f"  - 直接路径存在:   {resolved_as_path}")
    print(f"  - 通过文件名索引: {resolved_as_basename}")
    print(f"无法找到文件:      {missing}  ({100*missing/total:.2f}%)")
    if missing_examples:
        print(f"缺失示例（前几条）:")
        for ex in missing_examples:
            print(f"  {ex}")
    print("=" * 60)

    if missing == 0:
        print("结论: CSV 中所有行的图片路径均可对应到 data/images 下的实际文件。")
    else:
        print("结论: 存在部分行无法找到对应图片，训练时这些样本会被 dataset 过滤掉。")

if __name__ == "__main__":
    main()
