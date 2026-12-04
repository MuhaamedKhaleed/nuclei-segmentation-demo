from pathlib import Path

import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image
import base64, io
from examples_data import EXAMPLES

REPO = "muhamedkhaleed/nuclei-unet"
SIZE = 64
HERE = Path(__file__).parent

st.set_page_config(page_title="Nuclei U-Net", layout="centered")
st.title("Microscopy nuclei segmentation (U-Net)")
st.write(
    "Upload a grayscale fluorescence microscopy image of cell nuclei. A small U-Net marks which pixels "
    "belong to nuclei. Code: [medical-image-segmentation](https://github.com/MuhaamedKhaleed/medical-image-segmentation). "
    f"Weights: [{REPO}](https://huggingface.co/{REPO})."
)
st.warning(
    "Honest limits: this is a tiny U-Net (8 base filters, 64x64 input) trained in about a minute on 64 fields of the "
    "public BBBC039 nuclei dataset (CC0). Test Dice is reported in the README on 16 fields that were looked at "
    "during development, so it is a demo, not a benchmark. It is not the original brain-MRI project and not a "
    "diagnostic tool. Output is low resolution and works on this kind of image only."
)


@st.cache_resource(show_spinner="Loading model...")
def model():
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    return tf.keras.models.load_model(hf_hub_download(REPO, "best.keras"), compile=False)


def prepare(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("L")).astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip((a - lo) / max(1.0, hi - lo) * 255, 0, 255).astype(np.uint8)
    small = Image.fromarray(a).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32)[None, :, :, None] / 255


def run(img: Image.Image, truth: Image.Image | None = None):
    pred = model()(prepare(img), training=False).numpy()[0, :, :, 0]
    mask = Image.fromarray((pred > 0.5).astype(np.uint8) * 255).resize(img.size, Image.Resampling.NEAREST)
    base = img.convert("L")
    rgb = np.stack([np.asarray(base)] * 3, axis=-1).astype(np.float32)
    m = np.asarray(mask) > 0
    rgb[m] = rgb[m] * 0.5 + np.array([255, 0, 0]) * 0.5
    cols = st.columns(3 if truth is not None else 2)
    cols[0].image(base, caption="Input", use_container_width=True)
    cols[1].image(rgb.astype(np.uint8), caption="Predicted nuclei (red)", use_container_width=True)
    if truth is not None:
        cols[2].image(truth, caption="Ground truth mask", use_container_width=True)
    st.caption(f"Predicted nuclei cover {m.mean() * 100:.1f}% of the image.")


up = st.file_uploader("Microscopy image", type=["png", "jpg", "jpeg", "tif", "tiff"])
st.write("Or try an example (a 256x256 crop of a BBBC039 test field, with its ground truth):")
c1, c2 = st.columns(2)
choice = "example-1" if c1.button("example-1") else "example-2" if c2.button("example-2") else None
if up is not None:
    run(Image.open(up))
elif choice:
    a, t = EXAMPLES[choice]
    run(Image.open(io.BytesIO(base64.b64decode(a))), Image.open(io.BytesIO(base64.b64decode(t))).convert("L"))
st.caption("Dataset: BBBC039v1, Broad Bioimage Benchmark Collection (CC0).")
