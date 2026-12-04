import statistics  # to take the median of the timed epochs
import time  # to time epochs
from pathlib import Path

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


def main():
    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )
    print(f"Torch version: {torch.__version__}\nDevice: {device}")
    torch.manual_seed(42)

    root = Path("data")
    IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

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

    loader_kwargs = {
        "batch_size": 64,
        "num_workers": 8,
        "persistent_workers": True,
        "pin_memory": True,
    }
    train_loader = DataLoader(
        train,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        **loader_kwargs,
    )
    print(f"Train batches: {len(train_loader)}")

    model = Net().to(device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def timed_epochs(m, n=3):
        """Run n epochs of bare training steps on model m, return their durations in s."""
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad()
                loss = loss_fn(m(x), y)
                loss.backward()
                optimizer.step()
            torch.accelerator.synchronize()  # the steps are only queued: wait for them
            times.append(time.perf_counter() - t0)
        return times

    def report(name, times):
        middle = statistics.median(times)
        print(
            f"{name + ':':<9} {' '.join(f'{t:4.1f}' for t in times)} s"
            f"  (median {middle:.1f} s/epoch)"
        )

    timed_epochs(model, 1)  # warmup epoch
    report("Eager", timed_epochs(model))

    compiled = torch.compile(model)

    t0 = time.perf_counter()
    timed_epochs(compiled, 1)  # first call: compiles
    torch.accelerator.synchronize()
    print(f"First epoch (with compilation): {time.perf_counter() - t0:4.1f} s")

    report("Compiled", timed_epochs(compiled))


if __name__ == "__main__":
    main()
