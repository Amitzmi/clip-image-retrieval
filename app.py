"""
Gradio demo app for the CLIP retrieval engine. Three tabs:
  1. Text -> Image search
  2. Image -> Text (reverse image search)
  3. Image -> Image search (find similar images)

Run:
    python app.py
Then open the local URL it prints (usually http://127.0.0.1:7860)
"""

import os
import tempfile
import gradio as gr
from PIL import Image

from config import IMAGES_DIR
from search import search_by_text, search_by_image, search_by_image_to_image


def text_to_image_search(query, k):
    if not query or not query.strip():
        return []
    results = search_by_text(query, k=int(k))
    gallery_items = []
    for name, score in results:
        path = os.path.join(IMAGES_DIR, name)
        if os.path.exists(path):
            gallery_items.append((path, f"{name}  |  score={score:.3f}"))
    return gallery_items


def image_to_text_search(image, k):
    if image is None:
        return "Please upload an image."
    # Gradio gives a PIL image directly; save to a temp path for our search fn
    tmp_path = os.path.join(tempfile.gettempdir(), "_query_image.jpg")
    image.convert("RGB").save(tmp_path)

    results = search_by_image(tmp_path, k=int(k))
    lines = []
    for i, (caption, source_img, score) in enumerate(results, 1):
        lines.append(f"{i}. \"{caption}\"  (score={score:.3f}, from {source_img})")
    return "\n".join(lines) if lines else "No results found."


def image_to_image_search(image, k):
    if image is None:
        return []
    tmp_path = os.path.join(tempfile.gettempdir(), "_query_image_i2i.jpg")
    image.convert("RGB").save(tmp_path)

    results = search_by_image_to_image(tmp_path, k=int(k))
    gallery_items = []
    for name, score in results:
        path = os.path.join(IMAGES_DIR, name)
        if os.path.exists(path):
            gallery_items.append((path, f"{name}  |  score={score:.3f}"))
    return gallery_items


with gr.Blocks(title="CLIP Image-Text Retrieval Engine") as demo:
    gr.Markdown("# CLIP-Based Image-Text Retrieval Engine")
    gr.Markdown(
        "Search Flickr30k images using natural language, or upload an image "
        "to find the captions/images that best describe it."
    )

    with gr.Tab("Text -> Image Search"):
        text_input = gr.Textbox(
            label="Describe the image you're looking for",
            placeholder="e.g. a dog running on the beach",
        )
        k_slider_1 = gr.Slider(1, 20, value=8, step=1, label="Number of results (K)")
        search_btn = gr.Button("Search")
        gallery = gr.Gallery(label="Top matching images", columns=4, height="auto")

        search_btn.click(text_to_image_search, inputs=[text_input, k_slider_1], outputs=gallery)
        text_input.submit(text_to_image_search, inputs=[text_input, k_slider_1], outputs=gallery)

    with gr.Tab("Image -> Text Search (Reverse)"):
        image_input = gr.Image(label="Upload a query image", type="pil")
        k_slider_2 = gr.Slider(1, 20, value=5, step=1, label="Number of results (K)")
        search_btn_2 = gr.Button("Search")
        text_output = gr.Textbox(label="Best matching captions", lines=10)

        search_btn_2.click(image_to_text_search, inputs=[image_input, k_slider_2], outputs=text_output)

    with gr.Tab("Image -> Image Search"):
        gr.Markdown(
            "Upload a photo to find the most similar images in the collection. "
            "If the photo is itself part of the dataset it will come back first, with a score close to 1."
        )
        image_input_3 = gr.Image(label="Upload a query image", type="pil")
        k_slider_3 = gr.Slider(1, 20, value=8, step=1, label="Number of results (K)")
        search_btn_3 = gr.Button("Search")
        gallery_3 = gr.Gallery(label="Most similar images", columns=4, height="auto")

        search_btn_3.click(image_to_image_search, inputs=[image_input_3, k_slider_3], outputs=gallery_3)


if __name__ == "__main__":
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860, allowed_paths=[IMAGES_DIR])
