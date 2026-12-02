"""Torchvision (JPEG files) vs Hugging Face (Arrow cache) as the source of EuroSAT.

Each source hands out the same 21,600 training images (the split saved by the
course) through the training pipeline of the course, so that only the source differs:

  tv        torchvision.datasets.EuroSAT: one JPEG file per image
  hf_pil    datasets.Dataset, default access: the image is decoded to PIL
  hf_bytes  datasets.Dataset with decoding off: the raw PNG bytes are decoded with
            Pillow, the same call as torchvision's
  ram       images decoded once into a uint8 tensor kept in RAM: nothing is left to
            read or decode
  tv_pil    tv again, with the random geometry applied to the PIL image instead of
            the tensor (same augmentations): what the transform itself costs

Sections:
  steps     cost of each step per image, timed inside the pipeline, in one process
  loaders   DataLoader alone: seconds per epoch for each worker count
  train     training loop of the course: seconds per epoch and GPU utilization

Run it as a script, not in a notebook: the loader workers re-import it. On the
training cluster (--steps alone takes a couple of minutes and shows what opening a
JPEG file costs there):

  python hf_vs_tv.py --root /project/def-sponsor00/data --workers 0,2,3 \
      --hub-cache /project/def-sponsor00/hub --datasets-cache /project/def-sponsor00/datasets
"""

import argparse
import io
import os
import statistics  # to average the GPU utilization samples
import threading  # to sample the GPU utilization in a background thread
import time  # to time passes and epochs
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import EuroSAT
from torchvision.transforms import v2 as T

try:
    import pynvml  # to read the GPU utilization (optional)
except ImportError:
    pynvml = None

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
GEOMETRY = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(90)]
SCALE = [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
STEP_NAMES = {
    "read + decode": "read+dec",
    "RandomHorizontalFlip": "hflip",
    "RandomVerticalFlip": "vflip",
    "RandomRotation": "rotation",
    "ToImage": "ToImage",
    "ToDtype": "ToDtype",
    "Normalize": "Normaliz",
}


def train_tf(geometry_on_pil=False):
    """The training pipeline of the course; its random part can act on the PIL image."""
    first, middle = (
        (GEOMETRY, [T.ToImage()]) if geometry_on_pil else ([T.ToImage()], GEOMETRY)
    )
    return T.Compose([*first, *middle, *SCALE])


class FromHF(Dataset):
    """(image, label) items read from an HF dataset, like torchvision's."""

    def __init__(self, data, transform):
        self.data, self.transform = data, transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        item = self.data[i]
        img = item["image"]
        if not isinstance(img, Image.Image):  # decoding is off: raw bytes
            img = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        return self.transform(img), item["label"]


class FromRAM(Dataset):
    """Images already decoded to uint8 (channels, height, width) tensors."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


class Timed:
    """A transform that adds the time it takes to a counter."""

    def __init__(self, transform, seconds):
        self.transform, self.seconds = transform, seconds

    def __call__(self, x):
        t0 = time.perf_counter()
        x = self.transform(x)
        self.seconds[0] += time.perf_counter() - t0
        return x


class Net(nn.Module):
    """A small CNN for 64x64 images and 10 classes."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),  # 16 -> 16
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


def sample_gpu_util(gpu, samples, stop, interval=0.1):
    """Append the GPU utilization (in %) to samples every interval s until stop is set."""
    while not stop.wait(interval):
        samples.append(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)


def build(root):
    """The training set from each source, and what the step timings need."""
    import datasets as hf  # once HF_HUB_CACHE and HF_DATASETS_CACHE are set
    import pyarrow

    train = torch.load(root / "split.pt", weights_only=True)["train"]  # a list
    eurosat = EuroSAT(root=root)
    labels = [target for _, target in eurosat.samples]

    # the HF copy holds the same images, under other names and in another order
    all_hf = hf.load_dataset("blanchon/EuroSAT_RGB", split="train+validation+test")
    row_of = {
        name.rsplit(".", 1)[0]: row for row, name in enumerate(all_hf["filename"])
    }
    rows = [row_of[Path(path).stem] for path, _ in eurosat.samples]
    train_hf = all_hf.select([rows[i] for i in train])
    assert train_hf["label"] == [labels[i] for i in train], "the HF rows do not match"
    raw_hf = train_hf.cast_column("image", hf.Image(decode=False))

    train_labels = [labels[i] for i in train]
    images = torch.stack([T.ToImage()(eurosat[i][0]) for i in train])
    make = {
        "tv": lambda tf: Subset(EuroSAT(root=root, transform=tf), train),
        "hf_pil": lambda tf: FromHF(train_hf, tf),
        "hf_bytes": lambda tf: FromHF(raw_hf, tf),
        "ram": lambda tf: FromRAM(images, train_labels, tf),
        "tv_pil": lambda tf: Subset(EuroSAT(root=root, transform=tf), train),
    }
    pipeline = {
        "tv": train_tf(),
        "hf_pil": train_tf(),
        "hf_bytes": train_tf(),
        "ram": T.Compose(GEOMETRY + SCALE),
        "tv_pil": train_tf(geometry_on_pil=True),
    }

    # the steps are timed on every 4th training image
    position = range(0, len(train), 4)
    paths = [eurosat.samples[i][0] for i in train[::4]]
    jpeg = [Path(p).read_bytes() for p in paths]
    png = [raw_hf[j]["image"]["bytes"] for j in position]
    alone = {
        "open + close the JPEG file": lambda k: open(paths[k], "rb").close(),
        "decode a JPEG held in memory (torchvision's copy)": lambda k: Image.open(
            io.BytesIO(jpeg[k])
        ).convert("RGB"),
        "decode a PNG held in memory (HF copy)": lambda k: Image.open(
            io.BytesIO(png[k])
        ).convert("RGB"),
        "read the PNG bytes from the HF dataset, no decoding": lambda k: raw_hf[
            position[k]
        ],
    }
    print(
        f"torchvision {torchvision.__version__}, datasets {hf.__version__}, "
        f"pyarrow {pyarrow.__version__}, Pillow {Image.__version__}"
    )
    return {
        "sources": {name: make[name](pipeline[name]) for name in make},
        "make": make,
        "pipeline": pipeline,
        "alone": alone,
        "position": position,
        "per_epoch": len(train),
    }


def per_call(fn, n):
    """Seconds per call of fn(i), for i below n."""
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    return (time.perf_counter() - t0) / n


def split_item(make, pipeline, position):
    """Seconds per image spent by a source in reading + decoding, then in each transform."""
    counters = [[0.0] for _ in pipeline.transforms]
    timed = make(
        T.Compose([Timed(t, c) for t, c in zip(pipeline.transforms, counters)])
    )
    t0 = time.perf_counter()
    for i in position:
        timed[i]
    total = time.perf_counter() - t0
    seconds = [c[0] / len(position) for c in counters]
    names = [type(t).__name__ for t in pipeline.transforms]
    return {
        "read + decode": total / len(position) - sum(seconds),
        **dict(zip(names, seconds)),
    }


def run_steps(part, repeats):
    n = len(part["position"])
    print(
        f"\nOne process, one thread: {n:,} training images (every 4th), "
        f"median of {repeats} passes, us per image"
    )
    threads = torch.get_num_threads()  # a worker process uses a single thread
    torch.set_num_threads(1)
    splits = {name: [] for name in part["sources"]}
    alone = {label: [] for label in part["alone"]}
    for _ in range(repeats):
        for name, runs in splits.items():
            make, pipeline = part["make"][name], part["pipeline"][name]
            runs.append(split_item(make, pipeline, part["position"]))
        for label, fn in part["alone"].items():
            alone[label].append(1e6 * per_call(fn, n))
    torch.set_num_threads(threads)

    keys = [
        "read + decode",
        *(type(t).__name__ for t in part["pipeline"]["tv"].transforms),
    ]
    print(
        f"  {'source':<9}"
        + "".join(f"{STEP_NAMES[k]:>10}" for k in keys)
        + f"{'whole':>10}"
    )
    for name, runs in splits.items():
        cells = []
        for key in keys:
            values = [1e6 * run[key] for run in runs if key in run]
            cells.append(
                f"{statistics.median(values):10.0f}" if values else f"{'':>10}"
            )
        print(
            f"  {name:<9}"
            + "".join(cells)
            + f"{statistics.median(1e6 * sum(run.values()) for run in runs):10.0f}"
        )
    print(
        "  (inside the pipeline, the steps are slower than on their own: they compete for the CPU caches)"
    )
    print("\n  The same operations on their own:")
    for label, values in alone.items():
        print(f"  {label:<48} {statistics.median(values):8.1f}")


def loader_of(source, num_workers):
    """The training loader of the course."""
    return DataLoader(
        source,
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        num_workers=num_workers,
        prefetch_factor=3 if num_workers else None,
    )


def time_pass(loader, step=None):
    """Seconds to go once through the loader, handing each batch to step()."""
    t0 = time.perf_counter()
    for batch in loader:
        if step is not None:
            step(batch)
    return time.perf_counter() - t0


def race(sources, workers, repeats, timed):
    """Per source and worker count, the median over `repeats` passes of timed().

    The passes of a round are interleaved across the sources, so that the state of
    the machine (clock speed, caches) weighs on all of them alike.
    """
    cells = {name: [] for name in sources}
    for num_workers in workers:
        times = {name: [] for name in sources}
        for r in range(repeats + 1):  # the first round warms everything up
            for name, source in sources.items():
                result = timed(source, num_workers)
                if r:
                    times[name].append(result)
        for name, results in times.items():
            cells[name].append(
                [
                    statistics.median(v[i] for v in results)
                    for i in range(len(results[0]))
                ]
            )
    return cells


def show(title, cells, workers, fmt):
    print(f"\n{title}")
    print(f"  {'source':<9}" + "".join(f"{f'workers={w}':>16}" for w in workers))
    for name, values in cells.items():
        print(f"  {name:<9}" + "".join(f"{fmt(v):>16}" for v in values))


def run_loaders(sources, workers, repeats):
    def timed(source, num_workers):
        return (time_pass(loader_of(source, num_workers), None),)

    show(
        "DataLoader alone (s per epoch, batches of 64, shuffled)",
        race(sources, workers, repeats, timed),
        workers,
        lambda v: f"{v[0]:8.1f} s",
    )


def run_train(sources, workers, repeats, device, gpu):
    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def step(batch):
        x, y = batch
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def timed(source, num_workers):
        samples, stop = [], threading.Event()
        sampler = threading.Thread(
            target=sample_gpu_util, args=(gpu, samples, stop), daemon=True
        )
        if gpu is not None:
            sampler.start()
        elapsed = time_pass(loader_of(source, num_workers), step)
        stop.set()
        sampler.join()
        return elapsed, statistics.mean(samples) if samples else float("nan")

    show(
        f"Training loop on {device} (s per epoch, GPU utilization)",
        race(sources, workers, repeats, timed),
        workers,
        lambda v: f"{v[0]:8.1f} s" + (f" {v[1]:3.0f}%" if v[1] == v[1] else ""),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", default="data", help="directory holding eurosat/ and split.pt"
    )
    parser.add_argument(
        "--workers", default="0,3,8", help="comma-separated worker counts"
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed passes per configuration"
    )
    parser.add_argument("--steps", action="store_true", help="time the steps only")
    parser.add_argument(
        "--loaders", action="store_true", help="time the DataLoader only"
    )
    parser.add_argument(
        "--train", action="store_true", help="time the training loop only"
    )
    parser.add_argument("--hub-cache", help="sets HF_HUB_CACHE")
    parser.add_argument("--datasets-cache", help="sets HF_DATASETS_CACHE")
    args = parser.parse_args()
    if not (args.steps or args.loaders or args.train):
        args.steps = args.loaders = args.train = True
    for var, value in (
        ("HF_HUB_CACHE", args.hub_cache),
        ("HF_DATASETS_CACHE", args.datasets_cache),
    ):
        if value:  # before datasets is imported
            os.environ[var] = value
    workers = [int(w) for w in args.workers.split(",")]

    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )
    gpu = None
    if pynvml is not None and device.type == "cuda":
        pynvml.nvmlInit()
        # NVML ignores CUDA_VISIBLE_DEVICES, so the GPU is matched by UUID
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        gpu = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
    print(f"torch {torch.__version__}, device {device}, {os.cpu_count()} CPUs")

    torch.manual_seed(42)
    part = build(Path(args.root))
    if args.steps:
        run_steps(part, args.repeats)
    if args.loaders:
        run_loaders(part["sources"], workers, args.repeats)
    if args.train:
        run_train(part["sources"], workers, args.repeats, device, gpu)


if __name__ == "__main__":
    main()
