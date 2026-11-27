"""
Extracts CLIP embeddings for all images and all captions in the dataset,
and caches them to disk as .npy files so downstream steps don't need to
recompute them every time.

Run:
    python extract_embeddings.py
"""

import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from config import (
    CLIP_MODEL_NAME, DEVICE, BATCH_SIZE, IMAGES_DIR,
    EMBEDDINGS_DIR, IMAGE_EMB_PATH, TEXT_EMB_PATH,
    IMAGE_NAMES_PATH, CAPTIONS_PATH, CAPTION_IMG_MAP_PATH,
)
from dataset import load_captions_df, get_unique_images


def load_clip():
    print(f"Loading {CLIP_MODEL_NAME} on {DEVICE} ...")
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return model, processor


def image_features(model, pixel_values):
    """Version-proof replacement for model.get_image_features (returns a tensor)."""
    out = model.vision_model(pixel_values=pixel_values)
    return model.visual_projection(out.pooler_output)


def text_features(model, input_ids, attention_mask):
    """Version-proof replacement for model.get_text_features (returns a tensor)."""
    out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
    return model.text_projection(out.pooler_output)


def normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize rows so inner product == cosine similarity."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    return x / norms


@torch.no_grad()
def extract_image_embeddings(model, processor, image_names):
    embeddings = []
    valid_names = []

    for i in tqdm(range(0, len(image_names), BATCH_SIZE), desc="Embedding images"):
        batch_names = image_names[i:i + BATCH_SIZE]
        batch_images = []
        batch_valid = []
        for name in batch_names:
            path = os.path.join(IMAGES_DIR, name)
            try:
                img = Image.open(path).convert("RGB")
                batch_images.append(img)
                batch_valid.append(name)
            except Exception as e:
                print(f"Skipping unreadable image {name}: {e}")

        if not batch_images:
            continue

        inputs = processor(images=batch_images, return_tensors="pt").to(DEVICE)
        feats = image_features(model, inputs["pixel_values"]).cpu().numpy()

        embeddings.append(feats)
        valid_names.extend(batch_valid)

    embeddings = np.vstack(embeddings).astype("float32")
    embeddings = normalize(embeddings)
    return embeddings, valid_names


@torch.no_grad()
def extract_text_embeddings(model, processor, captions):
    embeddings = []

    for i in tqdm(range(0, len(captions), BATCH_SIZE), desc="Embedding captions"):
        batch = captions[i:i + BATCH_SIZE]
        inputs = processor(
            text=batch, return_tensors="pt", padding=True, truncation=True
        ).to(DEVICE)
        feats = text_features(model, inputs["input_ids"], inputs["attention_mask"]).cpu().numpy()
        embeddings.append(feats)

    embeddings = np.vstack(embeddings).astype("float32")
    embeddings = normalize(embeddings)
    return embeddings


def main():
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

    df = load_captions_df()
    image_names = get_unique_images(df)
    print(f"Total images to embed: {len(image_names)}")

    model, processor = load_clip()

    # ---- Image embeddings ----
    image_embs, valid_image_names = extract_image_embeddings(model, processor, image_names)
    np.save(IMAGE_EMB_PATH, image_embs)
    np.save(IMAGE_NAMES_PATH, np.array(valid_image_names))
    print(f"Saved {image_embs.shape} image embeddings -> {IMAGE_EMB_PATH}")

    # ---- Text (caption) embeddings ----
    # Keep only captions belonging to images we actually embedded
    df = df[df["image_name"].isin(valid_image_names)].reset_index(drop=True)
    captions = df["comment"].tolist()
    caption_image_map = df["image_name"].tolist()  # parallel array: which image each caption belongs to

    text_embs = extract_text_embeddings(model, processor, captions)
    np.save(TEXT_EMB_PATH, text_embs)
    np.save(CAPTIONS_PATH, np.array(captions, dtype=object))
    np.save(CAPTION_IMG_MAP_PATH, np.array(caption_image_map, dtype=object))
    print(f"Saved {text_embs.shape} text embeddings -> {TEXT_EMB_PATH}")

    print("\nDone. Next step: run build_index.py")


if __name__ == "__main__":
    main()
