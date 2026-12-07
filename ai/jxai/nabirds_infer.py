"""Use the model fine-tuned by nabirds_train.py to classify a bird image.

Run it, with uv, from the directory that holds metadata.parquet and the checkpoints/ directory:

    uv run nabirds_train.py <path_to_bird_image>

The model was trained on images cropped tightly around the bird: crop your image around the bird
before passing it.
"""

import os
import sys

import imageio.v3 as iio
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import polars as pl
from flax import nnx
from skimage.transform import resize

from nabirds_train import VisionTransformer

metadata_path = "metadata.parquet"
top_k = 5


def load_species_mapping(metadata_path=metadata_path):
    """Loads the species id to name mapping from the metadata."""
    df = pl.read_parquet(metadata_path)
    return dict(df.select("species_id", "species_name").unique().iter_rows())


def load_model(checkpoint_dir):
    """Restores the model from the last checkpoint of the directory."""
    # Orbax needs an absolute path
    checkpoint_dir = os.path.abspath(checkpoint_dir)

    # An abstract model (no memory allocated) provides the structure of the state
    graphdef, abstract_state = nnx.split(
        nnx.eval_shape(lambda: VisionTransformer(num_classes=405))
    )

    mngr = ocp.CheckpointManager(checkpoint_dir)
    state = mngr.restore(
        mngr.latest_step(), args=ocp.args.StandardRestore(abstract_state)
    )
    model = nnx.merge(graphdef, state)
    model.eval()
    return model


def preprocess_image(image_path, target_size=224):
    """Reads an image and preprocesses it as the validation images were:
    scaled down without distortion, padded with black pixels, and normalized."""
    img = iio.imread(image_path)

    # Ensure 3 channels (RGB)
    if img.ndim == 2:  # Grayscale
        img = np.repeat(img[..., None], 3, axis=-1)
    elif img.shape[-1] == 4:  # RGBA
        img = img[..., :3]

    # Scale the image so that it fits in a target_size x target_size box
    h, w = img.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    img = resize(img, (new_h, new_w), anti_aliasing=True)

    # Pad the image with black pixels to get a square image
    padded = np.zeros((target_size, target_size, 3), dtype=np.float32)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = img

    # Normalize as during training
    mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    img = (padded - mean) / std

    # Add the batch dimension
    return img[None, ...]


def predict(image_path, checkpoint_dir="checkpoints"):
    """Restores the model and runs it on a single image."""
    model = load_model(checkpoint_dir)
    mapping = load_species_mapping()

    print(f"Processing image: {image_path}")
    img = preprocess_image(image_path)

    logits = model(img)
    probas = nnx.softmax(logits, axis=1)[0]

    # The top_k species with the highest probabilities
    top_indices = jnp.argsort(probas, descending=True)[:top_k]
    print(f"Top {top_k} predictions:")
    for idx in top_indices:
        print(f"  {mapping[int(idx)]}: {float(probas[idx]):.2%}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict(sys.argv[1])
    else:
        print("Usage: uv run nabirds_infer.py <path_to_bird_image>")
