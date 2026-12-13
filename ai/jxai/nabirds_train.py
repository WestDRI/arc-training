"""Fine-tune a ViT model on the NABirds dataset: the code of the course gathered in one script.

Run it, with uv, from the directory that holds metadata.parquet and the nabirds/ directory:

    uv run nabirds_train.py

It saves the checkpoints in checkpoints/, the history of the metrics in train_metrics.pkl and
eval_metrics.pkl, and two plots (training_loss.png and validation.png).
"""

import os
import pickle
import sys
from time import time

import dm_pix as pix
import grain.python as grain
import imageio.v3 as iio
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import orbax.checkpoint as ocp
import polars as pl
from flax import nnx
from flax.serialization import msgpack_restore
from huggingface_hub import hf_hub_download
from jax import random
from orbax.checkpoint.checkpoint_managers import preservation_policy


class NABirdsDataset:
    """NABirds dataset class."""

    def __init__(self, metadata, data_dir):
        self.metadata = metadata
        self.data_dir = data_dir

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        path = os.path.join(self.data_dir, self.metadata.get_column("path")[idx])
        img = iio.imread(path)
        species_name = self.metadata.get_column("species_name")[idx]
        species_id = self.metadata.get_column("species_id")[idx]
        photographer = self.metadata.get_column("photographer")[idx]

        return {
            "img": img,
            "species_name": species_name,
            "species_id": species_id,
            "photographer": photographer,
        }


class Normalize(grain.MapTransform):
    def map(self, element):
        img = element["img"]
        # Image preprocessing matches the one of pretrained ViT
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        img = img.astype(np.float32) / 255.0
        img_norm = (img - mean) / std
        element["img"] = img_norm
        return element


class ToFloat(grain.MapTransform):
    def map(self, element):
        element["img"] = element["img"].astype(np.float32) / 255.0
        return element


class RandomCrop(grain.MapTransform):
    def __init__(self, key):
        self.key = key
        # A PIX function is slow when it is called as is: we compile it once, here
        # (crop_sizes has to be a static argument: PIX uses its values in Python)
        self.crop = jax.jit(pix.random_crop, static_argnames="crop_sizes")

    def map(self, element):
        # A fresh subkey for each image: a key must never be reused
        self.key, subkey = random.split(self.key)
        element["img"] = self.crop(
            key=subkey,
            image=element["img"],
            crop_sizes=(224, 224, 3),
        )
        return element


class RandomFlip(grain.MapTransform):
    def __init__(self, key):
        self.key = key
        # A PIX function is slow when it is called as is: we compile it once, here
        self.flip = jax.jit(pix.random_flip_left_right)

    def map(self, element):
        # A fresh subkey for each image: a key must never be reused
        self.key, subkey = random.split(self.key)
        element["img"] = self.flip(key=subkey, image=element["img"])
        return element


class RandomContrast(grain.MapTransform):
    def __init__(self, key):
        self.key = key
        # A PIX function is slow when it is called as is: we compile it once, here
        self.contrast = jax.jit(pix.random_contrast)

    def map(self, element):
        # A fresh subkey for each image: a key must never be reused
        self.key, subkey = random.split(self.key)
        element["img"] = self.contrast(
            key=subkey,
            image=element["img"],
            lower=0.8,
            upper=1.2,
        )
        return element


class RandomGamma(grain.MapTransform):
    def __init__(self, key):
        self.key = key
        # A PIX function is slow when it is called as is: we compile it once, here
        self.gamma = jax.jit(pix.random_gamma)

    def map(self, element):
        # A fresh subkey for each image: a key must never be reused
        self.key, subkey = random.split(self.key)
        element["img"] = self.gamma(
            key=subkey,
            image=element["img"],
            min_gamma=0.6,
            max_gamma=1.2,
        )
        return element


class ZScore(grain.MapTransform):
    def map(self, element):
        img = element["img"]
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        img = (img - mean) / std
        element["img"] = img
        return element


class VisionTransformer(nnx.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        in_channels: int = 3,
        img_size: int = 224,
        patch_size: int = 16,
        num_layers: int = 12,
        num_heads: int = 12,
        mlp_dim: int = 3072,
        hidden_size: int = 768,
        dropout_rate: float = 0.1,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        if rngs is None:
            rngs = nnx.Rngs(0)

        # Patch and position embedding
        n_patches = (img_size // patch_size) ** 2
        self.patch_embeddings = nnx.Conv(
            in_channels,
            hidden_size,
            kernel_size=(patch_size, patch_size),
            strides=(patch_size, patch_size),
            padding="VALID",
            use_bias=True,
            rngs=rngs,
        )

        initializer = jax.nn.initializers.truncated_normal(stddev=0.02)
        self.position_embeddings = nnx.Param(
            initializer(
                rngs.params(),
                (1, n_patches + 1, hidden_size),
                jnp.float32,
            )
        )
        self.dropout = nnx.Dropout(dropout_rate, rngs=rngs)

        self.cls_token = nnx.Param(jnp.zeros((1, 1, hidden_size)))

        # Transformer Encoder blocks
        self.encoder = nnx.Sequential(
            *[
                TransformerEncoder(
                    hidden_size,
                    mlp_dim,
                    num_heads,
                    dropout_rate,
                    rngs=rngs,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nnx.LayerNorm(hidden_size, rngs=rngs)

        # Classification head
        self.classifier = nnx.Linear(hidden_size, num_classes, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        # Patch and position embedding
        patches = self.patch_embeddings(x)
        batch_size = patches.shape[0]
        patches = patches.reshape(batch_size, -1, patches.shape[-1])

        cls_token = jnp.tile(self.cls_token, [batch_size, 1, 1])
        x = jnp.concat([cls_token, patches], axis=1)
        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)

        # Encoder blocks
        x = self.encoder(embeddings)
        x = self.final_norm(x)

        # fetch the first token
        x = x[:, 0]

        # Classification
        return self.classifier(x)


class TransformerEncoder(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        if rngs is None:
            rngs = nnx.Rngs(0)

        self.norm1 = nnx.LayerNorm(hidden_size, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_size,
            dropout_rate=dropout_rate,
            broadcast_dropout=False,
            decode=False,
            deterministic=False,
            rngs=rngs,
        )
        self.norm2 = nnx.LayerNorm(hidden_size, rngs=rngs)

        self.mlp = nnx.Sequential(
            nnx.Linear(hidden_size, mlp_dim, rngs=rngs),
            nnx.gelu,
            nnx.Dropout(dropout_rate, rngs=rngs),
            nnx.Linear(mlp_dim, hidden_size, rngs=rngs),
            nnx.Dropout(dropout_rate, rngs=rngs),
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def vit_inplace_copy_weights(*, src_params, dst_model):
    assert isinstance(src_params, dict)
    assert isinstance(dst_model, VisionTransformer)

    src_params_flat = nnx.traversals.flatten_mapping(src_params)
    dst_params_flat = dict(nnx.to_flat_state(nnx.state(dst_model, nnx.Param)))

    params_name_mapping = {
        ("cls_token",): ("vit", "embeddings", "cls_token"),
        ("position_embeddings",): (
            "vit",
            "embeddings",
            "position_embeddings",
        ),
        **{
            ("patch_embeddings", x): (
                "vit",
                "embeddings",
                "patch_embeddings",
                "projection",
                x,
            )
            for x in ["kernel", "bias"]
        },
        **{
            ("encoder", "layers", i, "attn", y, x): (
                "vit",
                "encoder",
                "layer",
                str(i),
                "attention",
                "attention",
                y,
                x,
            )
            for x in ["kernel", "bias"]
            for y in ["key", "value", "query"]
            for i in range(12)
        },
        **{
            ("encoder", "layers", i, "attn", "out", x): (
                "vit",
                "encoder",
                "layer",
                str(i),
                "attention",
                "output",
                "dense",
                x,
            )
            for x in ["kernel", "bias"]
            for i in range(12)
        },
        **{
            ("encoder", "layers", i, "mlp", "layers", y1, x): (
                "vit",
                "encoder",
                "layer",
                str(i),
                y2,
                "dense",
                x,
            )
            for x in ["kernel", "bias"]
            for y1, y2 in [(0, "intermediate"), (3, "output")]
            for i in range(12)
        },
        **{
            ("encoder", "layers", i, y1, x): (
                "vit",
                "encoder",
                "layer",
                str(i),
                y2,
                x,
            )
            for x in ["scale", "bias"]
            for y1, y2 in [
                ("norm1", "layernorm_before"),
                ("norm2", "layernorm_after"),
            ]
            for i in range(12)
        },
        **{("final_norm", x): ("vit", "layernorm", x) for x in ["scale", "bias"]},
        **{("classifier", x): ("classifier", x) for x in ["kernel", "bias"]},
    }

    nonvisited = set(dst_params_flat.keys())

    for key1, key2 in params_name_mapping.items():
        assert key1 in dst_params_flat, key1
        assert key2 in src_params_flat, (key1, key2)

        nonvisited.remove(key1)

        src_value = src_params_flat[key2]
        if key2[-1] == "kernel" and key2[-2] in ("key", "value", "query"):
            shape = src_value.shape
            src_value = src_value.reshape((shape[0], 12, 64))

        if key2[-1] == "bias" and key2[-2] in ("key", "value", "query"):
            src_value = src_value.reshape((12, 64))

        if key2[-4:] == ("attention", "output", "dense", "kernel"):
            shape = src_value.shape
            src_value = src_value.reshape((12, 64, shape[-1]))

        dst_value = dst_params_flat[key1]
        assert src_value.shape == dst_value.shape, (
            key2,
            src_value.shape,
            key1,
            dst_value.shape,
        )
        dst_value[...] = src_value.copy()
        assert (dst_value[...] == src_value).all(), (key1, dst_value[...], src_value)

    assert len(nonvisited) == 0, nonvisited

    nnx.update(dst_model, nnx.from_flat_state(dst_params_flat))


def compute_losses_and_logits(model: nnx.Module, imgs: jax.Array, species: jax.Array):
    logits = model(imgs)

    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=logits, labels=species
    ).mean()
    return loss, logits


@nnx.jit  # To JIT compile and automatically use GPU/TPU if available
def train_step(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    imgs: np.ndarray,
    species_id: np.ndarray,
):
    # jax.jit moves the NumPy batch to the device when the function is called
    species = jnp.array(species_id, dtype=jnp.int32)

    grad_fn = nnx.value_and_grad(compute_losses_and_logits, has_aux=True)
    (loss, logits), grads = grad_fn(model, imgs, species)

    optimizer.update(model, grads)  # In-place updates.

    return loss


@nnx.jit
def eval_step(
    model: nnx.Module,
    eval_metrics: nnx.MultiMetric,
    imgs: np.ndarray,
    species_id: np.ndarray,
):
    # jax.jit moves the NumPy batch to the device when the function is called
    species = jnp.array(species_id, dtype=jnp.int32)
    loss, logits = compute_losses_and_logits(model, imgs, species)

    eval_metrics.update(
        loss=loss,
        logits=logits,
        labels=species,
    )


def main():
    base_dir = "nabirds"
    cleaned_img_dir = os.path.join(base_dir, "cleaned_images")

    metadata = pl.read_parquet("metadata.parquet")
    metadata_train = metadata.filter(pl.col("is_training_img") == 1)
    metadata_val = metadata.filter(pl.col("is_training_img") == 0)

    nabirds_train = NABirdsDataset(metadata_train, cleaned_img_dir)
    nabirds_val = NABirdsDataset(metadata_val, cleaned_img_dir)

    key = random.key(31)
    key, subkey1, subkey2, subkey3, subkey4 = random.split(key, num=5)

    seed = 123
    train_batch_size = 8
    val_batch_size = 2 * train_batch_size

    # The training sampler provides an infinite stream of data, reshuffled at
    # each epoch; the loop decides how many batches make an epoch
    train_sampler = grain.IndexSampler(
        num_records=len(nabirds_train),
        shuffle=True,
        seed=seed,
        shard_options=grain.NoSharding(),
    )

    train_loader = grain.DataLoader(
        data_source=nabirds_train,
        sampler=train_sampler,
        operations=[
            ToFloat(),
            RandomCrop(subkey1),
            RandomFlip(subkey2),
            RandomContrast(subkey3),
            RandomGamma(subkey4),
            ZScore(),
            grain.Batch(train_batch_size, drop_remainder=True),
        ],
    )

    val_sampler = grain.IndexSampler(
        num_records=len(nabirds_val),
        shuffle=False,
        seed=seed,
        shard_options=grain.NoSharding(),
        num_epochs=1,
    )

    val_loader = grain.DataLoader(
        data_source=nabirds_val,
        sampler=val_sampler,
        operations=[
            Normalize(),
            grain.Batch(val_batch_size),
        ],
    )

    model = VisionTransformer(num_classes=1000)

    weights_file = hf_hub_download("google/vit-base-patch16-224", "flax_model.msgpack")

    with open(weights_file, "rb") as f:
        pretrained_params = msgpack_restore(f.read())

    vit_inplace_copy_weights(src_params=pretrained_params, dst_model=model)

    model.classifier = nnx.Linear(model.classifier.in_features, 405, rngs=nnx.Rngs(0))

    num_epochs = 3
    learning_rate = 0.001
    momentum = 0.9
    total_steps = len(nabirds_train) // train_batch_size

    lr_schedule = optax.linear_schedule(learning_rate, 0.0, num_epochs * total_steps)

    optimizer = nnx.Optimizer(
        model, optax.sgd(lr_schedule, momentum, nesterov=True), wrt=nnx.Param
    )

    # One iterator for the whole training: a new one per epoch would always
    # restart from the first epoch and its shuffling
    train_batches = iter(train_loader)

    eval_metrics = nnx.MultiMetric(
        loss=nnx.metrics.Average("loss"),
        accuracy=nnx.metrics.Accuracy(),
    )

    train_metrics_history = {
        "train_loss": [],
    }

    eval_metrics_history = {
        "val_loss": [],
        "val_accuracy": [],
    }

    def train_one_epoch(epoch):
        model.train()  # Set model to the training mode: dropout is active
        for _ in range(total_steps):
            batch = next(train_batches)
            loss = train_step(model, optimizer, batch["img"], batch["species_id"])
            train_metrics_history["train_loss"].append(loss.item())

    def evaluate_model(epoch):
        # Computes the metrics on the validation set after each training epoch
        model.eval()  # Sets model to evaluation mode: dropout is disabled

        eval_metrics.reset()  # Reset the eval metrics
        for val_batch in val_loader:
            eval_step(model, eval_metrics, val_batch["img"], val_batch["species_id"])

        for metric, value in eval_metrics.compute().items():
            eval_metrics_history[f"val_{metric}"].append(value)

        print(f"[val] epoch: {epoch + 1}/{num_epochs}")
        print(f"- total loss: {eval_metrics_history['val_loss'][-1]:0.4f}")
        print(f"- Accuracy: {eval_metrics_history['val_accuracy'][-1]:0.4f}")

    # Orbax needs an absolute path and never overwrites checkpoints:
    # a new training has to start from an empty directory
    checkpoint_dir = os.path.abspath("checkpoints")
    if os.path.exists(checkpoint_dir) and os.listdir(checkpoint_dir):
        sys.exit(
            f"{checkpoint_dir} contains the checkpoints of a previous run. "
            "Move them away and run again."
        )

    options = ocp.CheckpointManagerOptions(
        preservation_policy=preservation_policy.LatestN(3)
    )
    mngr = ocp.CheckpointManager(checkpoint_dir, options=options)

    def save_model(epoch):
        # Get all params, statistics, RNGs, etc. from model
        state = nnx.state(model)
        mngr.save(epoch, args=ocp.args.StandardSave(state))
        # Wait for the save to be complete
        # (Orbax saves in a background thread)
        mngr.wait_until_finished()

    start = time()

    for epoch in range(num_epochs):
        train_one_epoch(epoch)
        evaluate_model(epoch)
        save_model(epoch)

    end = time()

    print(f"Training took {round((end - start) / 60, 1)} minutes")

    # Save the history of the metrics before doing anything else with them
    with open("train_metrics.pkl", "wb") as f:
        pickle.dump(train_metrics_history, f)

    with open("eval_metrics.pkl", "wb") as f:
        pickle.dump(eval_metrics_history, f)

    plt.plot(
        train_metrics_history["train_loss"], label="Loss value during the training"
    )
    plt.legend()
    plt.savefig("training_loss.png")

    _, axs = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
    axs[0].set_title("Loss value on validation set")
    axs[0].plot(eval_metrics_history["val_loss"])
    axs[1].set_title("Accuracy on validation set")
    axs[1].plot(eval_metrics_history["val_accuracy"])
    plt.savefig("validation.png")

    mngr.close()


if __name__ == "__main__":
    main()
