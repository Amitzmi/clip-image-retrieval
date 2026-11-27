"""
Loads the Flickr30k images + captions and prepares a clean pandas DataFrame.

The Kaggle "flickr-image-dataset" results.csv is pipe-delimited (|) and has
columns: image_name | comment_number | comment
Some rows have malformed extra "|" characters in the comment text, so we
parse defensively.
"""

import os
import pandas as pd
from config import CAPTIONS_CSV, IMAGES_DIR, MAX_IMAGES


def load_captions_df() -> pd.DataFrame:
    """Returns a DataFrame with columns: image_name, comment_number, comment"""
    if not os.path.exists(CAPTIONS_CSV):
        raise FileNotFoundError(
            f"Could not find {CAPTIONS_CSV}. Download the dataset from "
            "https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset "
            "and update DATASET_ROOT in config.py"
        )

    rows = []
    with open(CAPTIONS_CSV, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()  # skip header line
        for line in f:
            line = line.strip()
            if not line:
                continue
            # split into at most 3 parts on "|" since captions can contain "|"
            parts = line.split("|", 2)
            if len(parts) != 3:
                continue
            image_name, comment_number, comment = parts
            rows.append(
                {
                    "image_name": image_name.strip(),
                    "comment_number": comment_number.strip(),
                    "comment": comment.strip(),
                }
            )

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["comment"])
    df = df[df["comment"].str.len() > 0]
    return df


def get_unique_images(df: pd.DataFrame) -> list:
    """Returns sorted list of unique image filenames that actually exist on disk."""
    unique_images = sorted(df["image_name"].unique())
    existing = [
        name for name in unique_images
        if os.path.exists(os.path.join(IMAGES_DIR, name))
    ]
    missing = len(unique_images) - len(existing)
    if missing > 0:
        print(f"Warning: {missing} images listed in CSV were not found on disk and will be skipped.")

    if MAX_IMAGES is not None:
        existing = existing[:MAX_IMAGES]
        print(f"Subsampling to MAX_IMAGES={MAX_IMAGES} for faster development.")

    return existing


def get_one_caption_per_image(df: pd.DataFrame, image_names: list) -> pd.DataFrame:
    """
    For evaluation we often want exactly one reference caption per image
    (comment_number == '0'). Falls back to first available caption if '0' missing.
    """
    df = df[df["image_name"].isin(image_names)]
    first_caps = (
        df.sort_values("comment_number")
        .groupby("image_name", as_index=False)
        .first()
    )
    return first_caps


if __name__ == "__main__":
    df = load_captions_df()
    print(f"Loaded {len(df)} caption rows.")
    images = get_unique_images(df)
    print(f"Found {len(images)} usable images.")
    print(df.head())
