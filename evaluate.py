"""
Evaluates the retrieval system using Recall@K, the standard metric for
image-text retrieval papers (e.g. as reported in the original CLIP paper).

For text->image: for each caption, is the correct source image within the
top-K retrieved images?

Run:
    python evaluate.py
"""

import numpy as np
from tqdm import tqdm

from vector_index import load_index
from config import (
    IMAGE_EMB_PATH, TEXT_EMB_PATH, IMAGE_INDEX_PATH,
    IMAGE_NAMES_PATH, CAPTIONS_PATH, CAPTION_IMG_MAP_PATH,
)


def recall_at_k_text_to_image(k_values=(1, 5, 10), sample_size=1000):
    """
    Samples `sample_size` captions and checks whether the ground-truth
    source image appears in the top-K results for that caption's embedding.
    """
    image_index = load_index(IMAGE_INDEX_PATH, IMAGE_EMB_PATH)
    image_names = np.load(IMAGE_NAMES_PATH, allow_pickle=True)
    text_embs = np.load(TEXT_EMB_PATH).astype("float32")
    caption_image_map = np.load(CAPTION_IMG_MAP_PATH, allow_pickle=True)

    name_to_idx = {name: i for i, name in enumerate(image_names)}

    n = len(text_embs)
    rng = np.random.default_rng(42)
    sample_idxs = rng.choice(n, size=min(sample_size, n), replace=False)

    max_k = max(k_values)
    hits = {k: 0 for k in k_values}
    total = 0

    for idx in tqdm(sample_idxs, desc="Evaluating text->image"):
        query = text_embs[idx:idx + 1]
        gt_image = caption_image_map[idx]
        if gt_image not in name_to_idx:
            continue
        gt_idx = name_to_idx[gt_image]

        _, retrieved = image_index.search(query, max_k)
        retrieved = retrieved[0]

        for k in k_values:
            if gt_idx in retrieved[:k]:
                hits[k] += 1
        total += 1

    print(f"\nText -> Image Retrieval (n={total} queries)")
    for k in k_values:
        recall = hits[k] / total if total > 0 else 0.0
        print(f"  Recall@{k}: {recall * 100:.2f}%")

    return {k: hits[k] / total for k in k_values}


if __name__ == "__main__":
    recall_at_k_text_to_image(k_values=(1, 5, 10), sample_size=1000)
