import statistics  # to take the median of the timed repeats
import time  # to time steps

import torch
from torch import nn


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

    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def benchmark(m, batch, steps=50, repeats=5):
        """Median time (in s) of one bare training step of model m on fake batches."""
        # fake data held on the device: the steps are timed alone, without data loading
        x = torch.randn(batch, 3, 64, 64, device=device)
        y = torch.randint(0, 10, (batch,), device=device)
        times = []
        for i in range(repeats + 2):  # the first 2 repeats warm up and are discarded
            torch.accelerator.synchronize()  # queued work must be done before the clock starts
            t0 = time.perf_counter()
            for _ in range(steps):
                optimizer.zero_grad()
                loss = loss_fn(m(x), y)
                loss.backward()
                optimizer.step()
            torch.accelerator.synchronize()  # steps are only queued: wait for the last one
            if i >= 2:
                times.append(time.perf_counter() - t0)
        return statistics.median(times) / steps, times

    for batch in (16, 32, 64, 128, 256, 512):
        per_step, times = benchmark(model, batch)
        print(" ".join(f"{t:.2f}" for t in times), "s for 50 steps")
        print(
            f"batch {batch:4d}: {per_step * 1e3:5.1f} ms/step, {batch / per_step:6.0f} images/s"
        )


if __name__ == "__main__":
    main()
