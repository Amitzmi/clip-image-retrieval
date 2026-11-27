"""
Downloads the Flickr30k dataset from Kaggle using kagglehub and locates
the captions CSV and the images folder.

The resolved paths are cached in dataset_paths.json so later runs are instant
(kagglehub itself also caches the download, so nothing is re-downloaded).

Run directly to test:
    python download_dataset.py
"""

import json
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PATHS_CACHE = os.path.join(PROJECT_ROOT, "dataset_paths.json")

# Optional: keep the (several GB) download on a drive of your choice.
# Uncomment and edit if you don't want it on C:
os.environ["KAGGLEHUB_CACHE"] = r"E:\Project\kaggle_cache"

KAGGLE_DATASET = "hsankesara/flickr-image-dataset"


def _locate(root):
    """Walk the downloaded folder and find results.csv and the main image folder."""
    captions_csv, images_dir, best_count = None, None, 0
    for dirpath, _, filenames in os.walk(root):
        if "results.csv" in filenames:
            captions_csv = os.path.join(dirpath, "results.csv")
        n_jpg = sum(1 for f in filenames if f.lower().endswith(".jpg"))
        if n_jpg > best_count:
            best_count, images_dir = n_jpg, dirpath
    return captions_csv, images_dir


def download_flickr30k(force=False):
    """Returns (captions_csv_path, images_dir_path). Downloads on first use."""
    if not force and os.path.exists(PATHS_CACHE):
        with open(PATHS_CACHE) as f:
            p = json.load(f)
        if os.path.exists(p.get("captions_csv", "")) and os.path.isdir(p.get("images_dir", "")):
            return p["captions_csv"], p["images_dir"]

    import kagglehub  # imported here so the rest of the project works without it

    print(f"Downloading {KAGGLE_DATASET} from Kaggle (several GB, first run only)...")
    root = kagglehub.dataset_download(KAGGLE_DATASET)
    print("Downloaded to:", root)

    captions_csv, images_dir = _locate(root)
    if captions_csv is None or images_dir is None:
        raise RuntimeError(
            f"Could not find results.csv / images inside {root}. "
            "Check the folder manually and set the paths in config.py."
        )

    with open(PATHS_CACHE, "w") as f:
        json.dump({"captions_csv": captions_csv, "images_dir": images_dir}, f, indent=2)

    return captions_csv, images_dir


if __name__ == "__main__":
    csv_path, img_dir = download_flickr30k()
    print("CAPTIONS_CSV =", csv_path)
    print("IMAGES_DIR   =", img_dir)
