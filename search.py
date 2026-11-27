"""
Core retrieval functions:
  - search_by_text(query_text, k)   -> top-k matching images
  - search_by_image(query_image, k) -> top-k matching captions (reverse search)

Run directly for a quick command-line demo:
    python search.py --text "a dog running on the beach"
    python search.py --image path/to/query.jpg
"""

import argparse
import os
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from vector_index import load_index
from config import (
    CLIP_MODEL_NAME, DEVICE, IMAGES_DIR,
    IMAGE_INDEX_PATH, TEXT_INDEX_PATH, IMAGE_EMB_PATH, TEXT_EMB_PATH,
    IMAGE_NAMES_PATH, CAPTIONS_PATH, CAPTION_IMG_MAP_PATH,
)

_model = None
_processor = None
_image_index = None
_text_index = None
_image_names = None
_captions = None
_caption_image_map = None


def _lazy_load():
    """Load model/index/metadata once and cache in module-level globals."""
    global _model, _processor, _image_index, _text_index
    global _image_names, _captions, _caption_image_map

    if _model is None:
        print(f"Loading {CLIP_MODEL_NAME} on {DEVICE} ...")
        _model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE).eval()
        _processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    if _image_index is None:
        _image_index = load_index(IMAGE_INDEX_PATH, IMAGE_EMB_PATH)
        _text_index = load_index(TEXT_INDEX_PATH, TEXT_EMB_PATH)
        _image_names = np.load(IMAGE_NAMES_PATH, allow_pickle=True)
        _captions = np.load(CAPTIONS_PATH, allow_pickle=True)
        _caption_image_map = np.load(CAPTION_IMG_MAP_PATH, allow_pickle=True)


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    return x / norms


@torch.no_grad()
def embed_text(query: str) -> np.ndarray:
    _lazy_load()
    inputs = _processor(text=[query], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    out = _model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    feats = _model.text_projection(out.pooler_output).cpu().numpy().astype("float32")
    return _normalize(feats)


@torch.no_grad()
def embed_image(image: Image.Image) -> np.ndarray:
    _lazy_load()
    inputs = _processor(images=[image], return_tensors="pt").to(DEVICE)
    out = _model.vision_model(pixel_values=inputs["pixel_values"])
    feats = _model.visual_projection(out.pooler_output).cpu().numpy().astype("float32")
    return _normalize(feats)


def search_by_text(query_text: str, k: int = 5):
    """Text -> Image search. Returns list of (image_name, score)."""
    _lazy_load()
    q = embed_text(query_text)
    scores, idxs = _image_index.search(q, k)
    results = [
        (_image_names[i], float(s))
        for i, s in zip(idxs[0], scores[0]) if i != -1
    ]
    return results


def search_by_image(query_image_path: str, k: int = 5):
    """Image -> Text search (reverse image search). Returns list of (caption, source_image, score)."""
    _lazy_load()
    img = Image.open(query_image_path).convert("RGB")
    q = embed_image(img)
    scores, idxs = _text_index.search(q, k)
    results = [
        (_captions[i], _caption_image_map[i], float(s))
        for i, s in zip(idxs[0], scores[0]) if i != -1
    ]
    return results


def search_by_image_to_image(query_image_path: str, k: int = 5):
    """Image -> Image search (find visually/semantically similar images)."""
    _lazy_load()
    img = Image.open(query_image_path).convert("RGB")
    q = embed_image(img)
    scores, idxs = _image_index.search(q, k)
    results = [
        (_image_names[i], float(s))
        for i, s in zip(idxs[0], scores[0]) if i != -1
    ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default=None, help="Text query for text->image search")
    parser.add_argument("--image", type=str, default=None, help="Image path for image->text search")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if args.text:
        print(f"\nQuery: '{args.text}'\n")
        for name, score in search_by_text(args.text, args.k):
            print(f"  {score:.4f}  {name}  ({os.path.join(IMAGES_DIR, name)})")

    elif args.image:
        print(f"\nQuery image: {args.image}\n")
        for caption, source_img, score in search_by_image(args.image, args.k):
            print(f"  {score:.4f}  \"{caption}\"  (from {source_img})")

    else:
        print("Provide --text 'a query' or --image path/to/img.jpg")
