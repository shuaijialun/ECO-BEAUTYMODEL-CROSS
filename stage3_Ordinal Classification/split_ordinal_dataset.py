from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
LABEL_COL = "Ordinal_Label"
DEFAULT_ENCODINGS = (
    "utf-8",
    "utf-8-sig",
    "gb18030",
    "gbk",
    "cp936",
    "utf-16",
    "utf-16-le",
    "utf-16-be",
    "big5",
    "latin1",
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Stratified 80/10/10 split for the ordinal image classification dataset."
    )
    parser.add_argument(
        "--input_csv",
        type=Path,
        default=project_root / "Final_Dataset_image_and_path.csv",
        help="Input CSV path. Default: project_root/Final_Dataset_image_and_path.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=project_root,
        help="Directory for train_set.csv, val_set.csv, and test_set.csv. Default: project root.",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default="",
        help="Optional input CSV encoding. If omitted, the script tries several common encodings.",
    )
    return parser.parse_args()


def read_csv_with_fallback(csv_path: Path, encoding: Optional[str] = None) -> tuple[pd.DataFrame, str]:
    encodings = (encoding,) if encoding else DEFAULT_ENCODINGS
    errors: list[str] = []

    for enc in encodings:
        if not enc:
            continue
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            return df, enc
        except UnicodeDecodeError as exc:
            errors.append(f"{enc}: {exc}")
        except UnicodeError as exc:
            errors.append(f"{enc}: {exc}")

    tried = ", ".join(enc for enc in encodings if enc)
    detail = "\n".join(errors[-5:])
    raise UnicodeDecodeError(
        "csv",
        b"",
        0,
        1,
        f"Could not decode {csv_path} with encodings: {tried}. Recent errors:\n{detail}",
    )


def validate_dataset(df: pd.DataFrame) -> None:
    if LABEL_COL not in df.columns:
        raise ValueError(f"Missing required label column: {LABEL_COL}")

    if df[LABEL_COL].isna().any():
        missing = int(df[LABEL_COL].isna().sum())
        raise ValueError(f"{LABEL_COL} contains {missing} missing values. Please clean them before splitting.")

    labels = pd.to_numeric(df[LABEL_COL], errors="raise")
    if not labels.eq(labels.astype(int)).all():
        raise ValueError(f"{LABEL_COL} must contain integer labels 1 to 5.")

    unique_labels = sorted(labels.astype(int).unique().tolist())
    expected_labels = [1, 2, 3, 4, 5]
    if unique_labels != expected_labels:
        raise ValueError(
            f"{LABEL_COL} must contain exactly labels {expected_labels}; found {unique_labels}."
        )

    min_count = int(labels.value_counts().min())
    if min_count < 10:
        raise ValueError(
            "At least 10 samples per class are recommended for a stable 80/10/10 stratified split; "
            f"the smallest class has {min_count} samples."
        )

    df[LABEL_COL] = labels.astype(int)


def print_label_distribution(name: str, df: pd.DataFrame) -> None:
    counts = df[LABEL_COL].value_counts().sort_index()
    percentages = df[LABEL_COL].value_counts(normalize=True).sort_index() * 100

    print(f"\n{name} label distribution (n={len(df)}):")
    print("label | count | percent")
    print("-----------------------")
    for label in range(1, 6):
        count = int(counts.get(label, 0))
        percent = float(percentages.get(label, 0.0))
        print(f"{label:>5} | {count:>5} | {percent:>6.2f}%")


def main() -> None:
    args = parse_args()
    input_csv = args.input_csv.resolve()
    output_dir = args.output_dir.resolve()

    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df, used_encoding = read_csv_with_fallback(input_csv, args.encoding.strip() or None)
    validate_dataset(df)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df[LABEL_COL],
        shuffle=True,
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df[LABEL_COL],
        shuffle=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_set.csv"
    val_path = output_dir / "val_set.csv"
    test_path = output_dir / "test_set.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    val_df.to_csv(val_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

    print(f"Input CSV: {input_csv}")
    print(f"Input encoding: {used_encoding}")
    print(f"Output directory: {output_dir}")
    print(f"Saved train: {train_path}")
    print(f"Saved validation: {val_path}")
    print(f"Saved test: {test_path}")

    print_label_distribution("Original", df)
    print_label_distribution("Train", train_df)
    print_label_distribution("Validation", val_df)
    print_label_distribution("Test", test_df)


if __name__ == "__main__":
    main()
