import os  # to silence the profiler's own logging

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile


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

    os.environ["KINETO_LOG_LEVEL"] = "100"  # silence the profiler's own logging

    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    # fake data held on the device: the profile shows the training step alone
    x = torch.randn(64, 3, 64, 64, device=device)
    y = torch.randint(0, 10, (64,), device=device)

    for _ in range(3):  # warmup: the first steps always run extra one-time work
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities) as prof:
        for _ in range(5):
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    sort_by = "self_cpu_time_total" if device.type == "cpu" else "self_cuda_time_total"
    print(prof.key_averages().table(sort_by=sort_by, row_limit=8))
    prof.export_chrome_trace("trace.json")  # then open https://ui.perfetto.dev


if __name__ == "__main__":
    main()
