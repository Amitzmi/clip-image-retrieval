"""
Central configuration for the CLIP retrieval project.
Edit the paths below to match where you downloaded the Kaggle dataset.
"""

import os

# ---------------------------------------------------------------
# PATHS -- change these to match your local / Kaggle / Colab setup
# ---------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Dataset is downloaded automatically from Kaggle (hsankesara/flickr-image-dataset)
# via kagglehub on first run, then cached. See download_dataset.py.
# To use a manually downloaded copy instead, replace the line below with e.g.:
#   CAPTIONS_CSV = r"E:\data\flickr30k_images\results.csv"
#   IMAGES_DIR   = r"E:\data\flickr30k_images\flickr30k_images"
from download_dataset import download_flickr30k

CAPTIONS_CSV, IMAGES_DIR = download_flickr30k()

# Where computed embeddings get cached (so you don't recompute every run)
EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, "embeddings")
IMAGE_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "image_embeddings.npy")
TEXT_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "text_embeddings.npy")
IMAGE_NAMES_PATH = os.path.join(EMBEDDINGS_DIR, "image_names.npy")
CAPTIONS_PATH = os.path.join(EMBEDDINGS_DIR, "captions.npy")
CAPTION_IMG_MAP_PATH = os.path.join(EMBEDDINGS_DIR, "caption_image_map.npy")

# Where FAISS indexes get saved
INDEX_DIR = os.path.join(PROJECT_ROOT, "index")
IMAGE_INDEX_PATH = os.path.join(INDEX_DIR, "image_index.faiss")
TEXT_INDEX_PATH = os.path.join(INDEX_DIR, "text_index.faiss")

# ---------------------------------------------------------------
# MODEL SETTINGS
# ---------------------------------------------------------------
# Good default: fast, small, well-documented. Swap to "openai/clip-vit-large-patch14"
# for better accuracy if you have a GPU and don't mind the extra compute.
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBED_DIM = 512  # 512 for base-patch32, 768 for large-patch14

# ---------------------------------------------------------------
# RUN SETTINGS
# ---------------------------------------------------------------
BATCH_SIZE = 64

def _get_device():
    if os.environ.get("FORCE_CPU") == "1":
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

DEVICE = _get_device()

# For a class project you usually don't need all 31,783 images.
# Set to None to use the full dataset, or an int to subsample for faster iteration.
MAX_IMAGES = None   # e.g. set to 5000 while developing, None for final run
