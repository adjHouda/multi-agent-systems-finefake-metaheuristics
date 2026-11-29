"""
data_pipeline.py

Purpose:
    Prepare FineFake and FakeNewsNet datasets for fake-news detection.

Standard output columns:
    text       : News text or title
    label      : 1 = fake, 0 = real
    image_path : Image location (empty for text-only samples)
    has_image  : True if an image is available
    platform   : Source platform, when available
    dataset    : Dataset name
"""

import argparse
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# Common helper functions
# ---------------------------------------------------------

def find_column(df, candidates):
    """
    Find the first available column from a list of possible names.
    This helps handle differences in dataset column names.
    """
    columns = {str(col).lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in columns:
            return columns[candidate.lower()]

    return None


def normalize_text(value):
    """Convert missing values to empty strings and clean text."""
    if pd.isna(value):
        return ""

    return str(value).strip()


def save_prepared(df, output_path):
    """
    Save the prepared dataset and display basic information.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove rows without usable text or labels.
    df["text"] = df["text"].apply(normalize_text)
    df = df[df["text"] != ""].copy()

    # Ensure labels are integers.
    df["label"] = df["label"].astype(int)

    # Add image availability information.
    df["image_path"] = df["image_path"].fillna("").astype(str)
    df["has_image"] = df["image_path"].apply(
        lambda path: bool(path.strip()) and Path(path).is_file()
    )

    df.to_csv(output_path, index=False)

    print("\nDataset preparation completed.")
    print("Output:", output_path)
    print("Number of samples:", len(df))
    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index())
    print("\nImage availability:")
    print(df["has_image"].value_counts())
    print("\nFirst samples:")
    print(df[["text", "label", "image_path"]].head(3))


# ---------------------------------------------------------
# FineFake preparation
# ---------------------------------------------------------

def prepare_finefake(pkl_path, images_dir, output_path, fake_label=0):
    """
    Prepare FineFake from its original pickle file.

    By default, the raw dataset is assumed to use:
        0 = fake
        1 = real

    We convert it to our common convention:
        1 = fake
        0 = real

    Change --fake-label if the raw dataset uses another convention.
    """

    print("Loading FineFake pickle file...")

    df = pd.read_pickle(pkl_path)

    print("Original shape:", df.shape)
    print("Available columns:", list(df.columns))

    # Find the news text column.
    text_col = find_column(
        df,
        ["text", "content", "title", "news", "article", "description"]
    )

    if text_col is None:
        raise ValueError(
            "Could not identify the text column. "
            "Please inspect the pickle file and specify the correct column."
        )

    # Find the label column.
    label_col = find_column(df, ["label", "labels", "class", "target"])

    if label_col is None:
        raise ValueError("Could not identify the label column.")

    # Find the image path column, if it exists.
    image_col = find_column(
        df,
        ["image_path", "image", "img_path", "image_file"]
    )

    # Find the platform column, if it exists.
    platform_col = find_column(
        df,
        ["platform", "source", "social_media"]
    )

    # Convert labels to numeric values.
    raw_labels = pd.to_numeric(df[label_col], errors="coerce")

    if raw_labels.isna().any():
        raise ValueError("FineFake contains missing or non-numeric labels.")

    unique_labels = set(raw_labels.unique())

    if unique_labels != {0, 1}:
        raise ValueError(
            f"Expected binary labels 0 and 1, found {unique_labels}. "
            "Inspect the original labels before continuing."
        )

    # Convert raw labels to our convention: 1 = fake, 0 = real.
    labels = (raw_labels == fake_label).astype(int)

    # Prepare image paths.
    image_paths = []

    images_dir = Path(images_dir) if images_dir else None

    for value in df[image_col] if image_col else [""] * len(df):
        if pd.isna(value) or str(value).strip() == "":
            image_paths.append("")
            continue

        path = Path(str(value))

        # If the path is relative, try resolving it inside images_dir.
        if not path.is_absolute() and images_dir is not None:
            path = images_dir / path

        image_paths.append(str(path))

    # Construct a clean dataframe.
    prepared = pd.DataFrame({
        "text": df[text_col].apply(normalize_text),
        "label": labels,
        "image_path": image_paths,
        "platform": (
            df[platform_col].fillna("unknown").astype(str)
            if platform_col else "unknown"
        ),
        "dataset": "FineFake"
    })

    save_prepared(prepared, output_path)


# ---------------------------------------------------------
# FakeNewsNet preparation
# ---------------------------------------------------------

def prepare_fakenewsnet(root, output_path):
    """
    Prepare FakeNewsNet using its existing CSV files.

    We use news titles and labels only.
    We do NOT crawl Twitter or news websites.

    Expected files:
        gossipcop_fake.csv
        gossipcop_real.csv
        politifact_fake.csv
        politifact_real.csv
    """

    root = Path(root)

    # Each filename indicates whether its news is fake or real.
    csv_files = [
        ("gossipcop_fake.csv", 1, "gossipcop"),
        ("gossipcop_real.csv", 0, "gossipcop"),
        ("politifact_fake.csv", 1, "politifact"),
        ("politifact_real.csv", 0, "politifact")
    ]

    all_data = []

    for filename, label, platform in csv_files:

        file_path = root / filename

        if not file_path.exists():
            print("Warning: File not found:", file_path)
            continue

        print("Reading:", filename)

        df = pd.read_csv(file_path)

        # Find the title column.
        title_col = find_column(
            df,
            ["title", "text", "news_title", "content"]
        )

        if title_col is None:
            raise ValueError(
                f"No title/text column found in {filename}. "
                f"Available columns: {list(df.columns)}"
            )

        # Convert the CSV into our common format.
        prepared = pd.DataFrame({
            "text": df[title_col].apply(normalize_text),
            "label": label,
            "image_path": "",
            "platform": platform,
            "dataset": "FakeNewsNet"
        })

        all_data.append(prepared)

    if not all_data:
        raise FileNotFoundError(
            "No FakeNewsNet CSV files were found. "
            "Check the dataset directory."
        )

    combined = pd.concat(all_data, ignore_index=True)

    save_prepared(combined, output_path)


# ---------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Prepare fake-news datasets."
    )

    subparsers = parser.add_subparsers(
        dest="dataset_type",
        required=True
    )

    # FineFake command.
    finefake_parser = subparsers.add_parser("finefake")

    finefake_parser.add_argument("--pkl", required=True)
    finefake_parser.add_argument("--images", default="")
    finefake_parser.add_argument("--out", default="prepared/finefake.csv")
    finefake_parser.add_argument(
        "--fake-label",
        type=int,
        default=0,
        choices=[0, 1]
    )

    # FakeNewsNet command.
    fnn_parser = subparsers.add_parser("fakenewsnet-csv")

    fnn_parser.add_argument("--root", required=True)
    fnn_parser.add_argument("--out", default="prepared/fakenewsnet.csv")

    args = parser.parse_args()

    if args.dataset_type == "finefake":
        prepare_finefake(
            args.pkl,
            args.images,
            args.out,
            args.fake_label
        )

    elif args.dataset_type == "fakenewsnet-csv":
        prepare_fakenewsnet(
            args.root,
            args.out
        )


if __name__ == "__main__":
    main()
