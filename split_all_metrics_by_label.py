import argparse
import os
import json

import pandas as pd


METRICS_11 = [
    "green_view_ratio",
    "sky_openness",
    "water_openness",
    "artificial_element_ratio",
    "plant_layering",
    "visual_entropy_norm",
    "colour_entropy_norm",
    "rms_contrast",
    "brightness",
    "saturation",
    "color_density",
]

PATH_COLUMNS_CANDIDATES = ["file_path", "image_path", "image", "image_name"]


def read_csv_multi_encoding(path: str) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"✅ 读取CSV成功: {path} (encoding={enc})")
            return df
        except Exception as e:
            last_err = e
    raise ValueError(f"无法读取CSV: {path}. last_error={last_err}")


def main():
    p = argparse.ArgumentParser(description="按每个标签列拆分 all_metrics_utf8.csv")
    p.add_argument(
        "--csv_path",
        type=str,
        default=os.path.join("data", "Labels", "all_metrics_utf8.csv"),
        help="输入CSV路径（默认 data/Labels/all_metrics_utf8.csv）",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join("data", "Labels", "label_metrics"),
        help="输出目录（默认 data/Labels/label_metrics）",
    )
    args = p.parse_args()

    if not os.path.exists(args.csv_path):
        raise FileNotFoundError(f"找不到输入CSV: {args.csv_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    df = read_csv_multi_encoding(args.csv_path)
    cols = set(df.columns.astype(str))

    metrics = [m for m in METRICS_11 if m in cols]
    if not metrics:
        raise ValueError(
            "未在CSV中找到任何 11 指标列。"
            f"期望包含: {METRICS_11}\n"
            f"实际列名: {list(df.columns)}"
        )

    path_cols = [c for c in PATH_COLUMNS_CANDIDATES if c in cols]
    if not path_cols:
        raise ValueError(
            f"未在CSV中找到图片路径列（候选: {PATH_COLUMNS_CANDIDATES}）。"
            f"实际列名: {list(df.columns)}"
        )

    # 保留一些非指标元信息列（如果存在）
    keep_meta = []
    for c in ["序号", "ÐòºÅ", "id", "ID", "index"]:
        if c in cols:
            keep_meta.append(c)

    summary = {
        "source_csv": os.path.abspath(args.csv_path),
        "output_dir": os.path.abspath(args.output_dir),
        "rows": int(len(df)),
        "path_columns": path_cols,
        "metrics_written": [],
    }

    for m in metrics:
        out_cols = keep_meta + path_cols + [m]
        out_cols = [c for c in out_cols if c in df.columns]
        out_df = df[out_cols].copy()

        out_path = os.path.join(args.output_dir, f"{m}.csv")
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        summary["metrics_written"].append(
            {"metric": m, "csv": os.path.abspath(out_path), "columns": out_cols}
        )
        print(f"✅ 已生成: {out_path} (rows={len(out_df)})")

    summary_path = os.path.join(args.output_dir, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"✅ 汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()

