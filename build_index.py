"""
Builds FAISS indexes over the cached image and text embeddings.

We use IndexFlatIP (exact inner-product search). Since embeddings are
L2-normalized, inner product == cosine similarity. This is exact (no
approximation) which is fine for tens of thousands of vectors -- more
than enough for a Flickr30k-scale project. If you scale to millions of
vectors later, swap to IndexIVFFlat or IndexHNSWFlat for speed.

Run:
    python build_index.py
"""

import os
import numpy as np
from vector_index import HAVE_FAISS, faiss

from config import (
    IMAGE_EMB_PATH, TEXT_EMB_PATH, IMAGE_INDEX_PATH, TEXT_INDEX_PATH,
    INDEX_DIR, EMBED_DIM,
)


def build_flat_ip_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def main():
    if not HAVE_FAISS:
        print("FAISS cannot be loaded on this machine, so no .faiss files are needed.\n"
              "search.py and evaluate.py will build an exact NumPy index from the saved embeddings.")
        return
    os.makedirs(INDEX_DIR, exist_ok=True)

    print("Loading cached embeddings...")
    image_embs = np.load(IMAGE_EMB_PATH).astype("float32")
    text_embs = np.load(TEXT_EMB_PATH).astype("float32")

    assert image_embs.shape[1] == EMBED_DIM, (
        f"Embedding dim mismatch: got {image_embs.shape[1]}, expected {EMBED_DIM}. "
        "Update EMBED_DIM in config.py if you changed CLIP_MODEL_NAME."
    )

    print(f"Building image index over {image_embs.shape[0]} vectors...")
    image_index = build_flat_ip_index(image_embs)
    faiss.write_index(image_index, IMAGE_INDEX_PATH)
    print(f"Saved -> {IMAGE_INDEX_PATH}")

    print(f"Building text index over {text_embs.shape[0]} vectors...")
    text_index = build_flat_ip_index(text_embs)
    faiss.write_index(text_index, TEXT_INDEX_PATH)
    print(f"Saved -> {TEXT_INDEX_PATH}")

    print("\nDone. Next step: run search.py or app.py")


if __name__ == "__main__":
    main()
