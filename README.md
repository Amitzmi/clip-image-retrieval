# CLIP-Based Image-Text Retrieval Engine

A search system that retrieves the most relevant images for a natural-language
text query (and vice versa), built with CLIP embeddings and a FAISS vector
index. Dataset: [Flickr30k (Kaggle)](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset).

## How it works

CLIP (Contrastive Language-Image Pretraining) is trained so that images and
their matching text descriptions land close together in the same embedding
space. Once every image and caption is a vector in that shared space, "search"
just becomes **nearest-neighbor lookup** — which is exactly what FAISS is
built to do fast.

```
                     ┌─────────────┐
   Text query  ───▶  │ CLIP text   │──▶ vector ──▶ FAISS search over IMAGE index ──▶ ranked images
                     │ encoder     │
                     └─────────────┘

                     ┌─────────────┐
   Image query ───▶  │ CLIP image  │──▶ vector ──▶ FAISS search over TEXT index  ──▶ ranked captions
                     │ encoder     │
                     └─────────────┘
```

## Project structure

```
clip_retrieval/
├── download_dataset.py     # auto-downloads Flickr30k from Kaggle (kagglehub)
├── config.py              # all paths & settings — edit this first
├── dataset.py              # loads/parses Flickr30k captions CSV
├── extract_embeddings.py   # runs CLIP over all images + captions, caches to .npy
├── build_index.py          # builds FAISS indexes from cached embeddings
├── search.py                # text->image and image->text search functions
├── evaluate.py              # Recall@K evaluation (quantitative results for report)
├── app.py                   # Gradio web demo (use this for your viva)
├── requirements.txt
└── data/flickr30k_images/  # put the Kaggle dataset here
```

## Setup

1. **Get the dataset (automatic)**
   The dataset downloads from Kaggle by itself via `kagglehub` the first time
   you run any script (several GB, first run only; later runs reuse the cache).
   You can also trigger it directly: `python download_dataset.py`.
   - If Kaggle asks for authentication: Kaggle > Settings > API > Create New
     Token, then put `kaggle.json` in `C:\\Users\\<you>\\.kaggle\\`.
   - To store the download on another drive, uncomment the `KAGGLEHUB_CACHE`
     line in `download_dataset.py`.

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   (If you have a GPU, install the CUDA build of PyTorch first for a big speedup —
   see pytorch.org. CPU works fine for a subsampled dataset.)

3. **(Recommended while developing) Subsample the dataset**
   In `config.py`, set:
   ```python
   MAX_IMAGES = 3000
   ```
   Embedding all ~31k images on CPU can take a long time. Start small, confirm
   everything works end to end, then scale up (or switch to GPU / Colab) for
   your final run.

## Run order

```bash
python extract_embeddings.py   # step 1: CLIP-encode all images + captions (slowest step)
python build_index.py          # step 2: build FAISS indexes
python search.py --text "a dog running on the beach"   # quick CLI test
python evaluate.py             # step 3: get Recall@1/5/10 numbers for your report
python app.py                  # step 4: launch the web demo for viva
```

## What to put in your report

1. **Introduction** — problem statement (cross-modal retrieval), why CLIP is
   suited to it (joint embedding space trained via contrastive loss on
   400M image-text pairs).
2. **Dataset** — Flickr30k: ~31,783 images, 5 captions each (~158,915 captions).
3. **Methodology**
   - CLIP architecture (dual encoder: ViT image encoder + Transformer text
     encoder, trained with contrastive loss so matching pairs have high
     cosine similarity)
   - Why cosine similarity → L2-normalize embeddings, use inner product
   - FAISS `IndexFlatIP` — exact search, why it's appropriate at this scale
     (mention IVF/HNSW as future work for million-scale indexes)
4. **System architecture** — the diagram above, plus your file structure
5. **Results** — Recall@1, @5, @10 from `evaluate.py`, screenshots of the
   Gradio demo with a few example queries and their top-5 retrieved images
6. **Error analysis** — show 1-2 failure cases (e.g. ambiguous queries,
   near-duplicate images) — examiners like seeing this
7. **Future work** — approximate indexes for scale, fine-tuning CLIP on
   domain-specific data, multilingual queries, larger CLIP variant

## Extending it further (optional, good for extra credit)

- Swap `openai/clip-vit-base-patch32` for `openai/clip-vit-large-patch14` in
  `config.py` for better accuracy (slower, needs more memory).
- Add image-to-image search (already implemented as `search_by_image_to_image`
  in `search.py`) — "find images similar to this one."
- Try `open_clip` with LAION-trained checkpoints for a different training
  distribution comparison.
- Add a simple precision/recall curve plot using `matplotlib` for the report.

## Common issues

- **`results.csv` parse errors** — the Kaggle CSV is pipe-delimited (`|`) and
  a few caption rows contain stray `|` characters. `dataset.py` splits on the
  first two `|` only (`split("|", 2)`) specifically to handle this.
- **Slow on CPU** — set `MAX_IMAGES` in `config.py` to a smaller number, or
  run on Google Colab with a free GPU runtime for the final full-dataset run.
- **CUDA out of memory** — lower `BATCH_SIZE` in `config.py`.
