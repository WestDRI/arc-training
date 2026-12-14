import math  # for the cosine schedule
import os  # to read the variables set by torchrun
import time  # to time epochs
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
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
    max_epochs, patience = 15, 4

    # --- 1. a process group ---------------------------------------------------
    local_rank = int(os.environ["LOCAL_RANK"])  # which GPU this process drives
    rank = int(os.environ["RANK"])  # this process's id (0 is the main one)
    world_size = int(os.environ["WORLD_SIZE"])  # number of processes
    use_accelerator = torch.accelerator.is_available()
    device = (
        torch.device("cuda", local_rank) if use_accelerator else torch.device("cpu")
    )
    backend = "gloo"  # NCCL is the backend for GPUs on the Alliance clusters
    dist.init_process_group(backend=backend)  # find the other ranks
    is_main = rank == 0
    if is_main:
        print(f"Torch version: {torch.__version__}")
        print(f"World size: {world_size}\nBackend: {backend}")
    torch.manual_seed(42)  # same seed on every rank: identical model initialization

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
    val_tf = T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    idx = torch.load(root / "split.pt", weights_only=True)
    train = Subset(EuroSAT(root=root, transform=train_tf), idx["train"])
    val = Subset(EuroSAT(root=root, transform=val_tf), idx["val"])

    # --- 2. sharded data -------------------------------------------------------
    sampler = DistributedSampler(train, shuffle=True, seed=42)
    loader_kwargs = {
        "batch_size": 64,
        "num_workers": 8,
        "persistent_workers": True,
        "pin_memory": True,
    }
    train_loader = DataLoader(train, sampler=sampler, **loader_kwargs)
    # each rank evaluates its share of the validation set: no overlap, no image left out
    val = Subset(val, range(rank, len(val), world_size))
    val_loader = DataLoader(val, **loader_kwargs)
    if is_main:
        print(f"Train batches per rank: {len(train_loader)}")
        print(f"Validation images per rank: {len(val)}")

    # --- 3. the model wrapped in DDP -------------------------------------------
    model = Net().to(device)
    ddp_model = DDP(model, device_ids=[local_rank] if use_accelerator else None)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    warmup = len(train_loader)  # warmup: 1 epoch
    total_steps = max_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup  # linear ramp from ~0 to 1
        progress = (step - warmup) / (total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine down to ~0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # bf16 only accelerates on Ampere (2020) and newer GPUs; on older ones it
    # runs in emulation and can be slower than plain fp32, hence the gate
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    if is_main:
        print(f"Use of mixed precision: {use_bf16}")

    # --- 5. reduced metrics ----------------------------------------------------
    def all_reduce_sums(loss_sum, correct, n):
        """Add up the sums of every rank (each rank only saw its share of the data)."""
        sums = torch.tensor([loss_sum, correct, n], device=device)
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        return sums.tolist()

    def train_epoch():
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                loss = loss_fn(ddp_model(x), y)
            loss.backward()  # DDP hooks in here: gradients are averaged across ranks
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()  # the schedule advances every batch
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
        loss_sum, _, n = all_reduce_sums(loss_sum, 0, n)
        return loss_sum / n

    def evaluate():
        model.eval()
        correct, n = 0, 0
        loss_sum = 0.0
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.inference_mode():
                logits = ddp_model(x)
            loss_sum += loss_fn(logits, y).item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += x.size(0)
        loss_sum, correct, n = all_reduce_sums(loss_sum, correct, n)
        return loss_sum / n, correct / n

    # --- 4. one rank with side effects -----------------------------------------
    best_acc, wait = 0.0, 0
    for epoch in range(1, max_epochs + 1):
        sampler.set_epoch(epoch)  # fresh shard assignment every epoch
        t0 = time.perf_counter()
        train_loss = train_epoch()
        val_loss, val_acc = evaluate()
        marker = ""
        if val_acc > best_acc:  # same reduced metrics: every rank takes the same path
            best_acc, wait = val_acc, 0
            if is_main:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_acc": val_acc,
                    },
                    root / "best_ddp.pt",
                )
            marker = " *"
        else:
            wait += 1
        if is_main:
            print(
                f"epoch {epoch:2d}  train {train_loss:.3f}  val {val_loss:.3f}  "
                f"acc {val_acc:5.1%}  lr {scheduler.get_last_lr()[0]:.2e}  "
                f"{time.perf_counter() - t0:4.1f} s{marker}",
                flush=True,
            )
        if wait >= patience:
            if is_main:
                print(f"early stop: no improvement for {patience} epochs", flush=True)
            break

    dist.barrier()  # no rank exits while others still expect it in a collective
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
