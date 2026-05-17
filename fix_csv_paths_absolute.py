import os
import time
import pandas as pd


def norm(p: str) -> str:
    return os.path.normpath(str(p)).rstrip("\\/")


def commonpath_ok(a: str, b: str) -> bool:
    try:
        return os.path.commonpath([a, b]) == b
    except Exception:
        return False


def to_abs_path(p: str, old_root: str, new_root: str) -> str:
    p = str(p).strip()
    if not p or p.lower() == "nan":
        return p

    old_root_n = norm(old_root)
    new_root_n = norm(new_root)

    # 相对路径：直接挂到 new_root 下
    if not os.path.isabs(p):
        return os.path.normpath(os.path.join(new_root_n, p))

    p_n = os.path.normpath(p)

    # 已经是 new_root 下：保持不变
    if commonpath_ok(p_n, new_root_n):
        return p_n

    # 在 old_root 下：替换根目录
    if commonpath_ok(p_n, old_root_n):
        rel = os.path.relpath(p_n, old_root_n)
        return os.path.normpath(os.path.join(new_root_n, rel))

    # 其他绝对路径：不强行改（避免误伤）
    return p_n


def main() -> None:
    csv_path = r"D:\deeplearning\testmodel 1229\data\Labels\all_metrics_utf8.csv"
    path_col = "file_path"

    old_root = r"D:\deeplearning\testmodel 1229\data\images"
    new_root = r"D:\deeplearning\testmodel 1229\data\images_256"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)
    if not os.path.isdir(new_root):
        raise FileNotFoundError(f"new_root 不存在: {new_root}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if path_col not in df.columns:
        raise ValueError(f"找不到列 {path_col}，现有列: {list(df.columns)}")

    backup_path = csv_path.replace(".csv", f".bak_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(backup_path, index=False, encoding="utf-8-sig")
    print("BACKUP:", backup_path)

    df[path_col] = [to_abs_path(p, old_root=old_root, new_root=new_root) for p in df[path_col].tolist()]

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("WROTE:", csv_path)


if __name__ == "__main__":
    main()

