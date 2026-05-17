import os
import time
import pandas as pd


def main() -> None:
    csv_path = r"D:\deeplearning\testmodel 1229\data\Labels\all_metrics_utf8.csv"
    path_col = "file_path"
    images_root = r"D:\deeplearning\testmodel 1229\data\images_256"

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if path_col not in df.columns:
        raise ValueError(f"找不到列 {path_col}，现有列: {list(df.columns)}")

    paths = df[path_col].astype(str).tolist()
    keep = []
    missing = []

    for i, p in enumerate(paths):
        p = str(p).strip()
        if (not p) or p.lower() == "nan":
            missing.append((i, p, "<empty>"))
            keep.append(False)
            continue
        fp = p if os.path.isabs(p) else os.path.join(images_root, p)
        ok = os.path.exists(fp)
        keep.append(ok)
        if not ok:
            missing.append((i, p, fp))

    missing_n = len(missing)
    print("rows:", len(df))
    print("missing_rows:", missing_n)
    for t in missing[:30]:
        print("MISS", t[0], t[1], "->", t[2])

    ts = time.strftime("%Y%m%d_%H%M%S")
    backup_path = csv_path.replace(".csv", f".bak_before_drop_{ts}.csv")
    out_path = csv_path.replace(".csv", f".drop_missing_{ts}.csv")

    df.to_csv(backup_path, index=False, encoding="utf-8-sig")
    df2 = df.loc[keep].reset_index(drop=True)
    df2.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("BACKUP:", backup_path)
    print("CLEAN :", out_path)


if __name__ == "__main__":
    main()

