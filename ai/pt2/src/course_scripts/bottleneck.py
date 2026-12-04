import statistics  # to average the GPU utilization samples
import threading  # to sample the GPU utilization in a background thread
import time  # to time epochs
from pathlib import Path

import pynvml  # to read the GPU utilization
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import EuroSAT
from torchvision.transforms import v2 as T


class Net(nn.Module):
    """A small CNN for 64x64 images and 10 classes."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # 3 conv blocks: each doubles the channels; the first two halve the image
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),  # 16 -> 16
            nn.AdaptiveAvgPool2d(1),  # one value per channel: 128 features
            nn.Flatten(),
            nn.Linear(128, 10),  # one score per class
        )

    def forward(self, x):
        return self.layers(x)


def sample_gpu_util(gpu, samples, stop, interval=0.1):
    """Append the GPU utilization (in %) to samples every interval s until stop is set."""
    if gpu is None:  # no NVIDIA GPU: nothing to sample
        return
    while not stop.wait(interval):
        samples.append(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)


def main():
    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )

    # nvidia-ml-py only reads CUDA GPUs: without one, only epoch times are reported
    gpu = None
    if device.type == "cuda":
        pynvml.nvmlInit()
        # NVML ignores CUDA_VISIBLE_DEVICES, so our GPU is matched by UUID, not by index
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        gpu = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")

    root = Path("data")
    IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    torch.manual_seed(42)

    train_tf = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(90),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    idx = torch.load(root / "split.pt", weights_only=True)
    train = Subset(EuroSAT(root=root, transform=train_tf), idx["train"])
    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    for num_workers in (2, 4, 8):
        loader = DataLoader(
            train,
            batch_size=64,
            shuffle=True,
            generator=torch.Generator().manual_seed(42),
            num_workers=num_workers,
            persistent_workers=True,
            pin_memory=True,
        )
        for epoch in range(2):  # warmup, then the timed epoch
            samples = []  # GPU utilization (%) sampled during the epoch
            stop = threading.Event()  # set at the end of the epoch to stop the sampler
            sampler = threading.Thread(
                target=sample_gpu_util, args=(gpu, samples, stop), daemon=True
            )
            sampler.start()
            t0 = time.perf_counter()
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                loss = loss_fn(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            elapsed = time.perf_counter() - t0
            stop.set()
            sampler.join()
            if epoch:
                report = f"num_workers={num_workers}: {elapsed:5.1f} s/epoch"
                if samples:
                    report += f", GPU util {statistics.mean(samples):3.0f}%"
                print(report)

    if gpu is not None:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
