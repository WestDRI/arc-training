import math  # for the cosine schedule
import time  # to time epochs
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy
from torchvision.datasets import EuroSAT
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2 as T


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
    val_loader = DataLoader(val, **loader_kwargs)
    print(f"Train batches: {len(train_loader)}\nVal batches: {len(val_loader)}")

    weights = ResNet18_Weights.IMAGENET1K_V1  # the original ImageNet recipe
    model = resnet18(weights=weights).to(device)
    model.fc = nn.Linear(512, 10).to(device)  # new head scoring our 10 classes
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    loss_fn = nn.CrossEntropyLoss()

    # bf16 only accelerates on Ampere (2020) and newer GPUs; on older ones it
    # runs in emulation and can be slower than plain fp32, hence the gate
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    print(f"Use of mixed precision: {use_bf16}")

    def make_scheduler(optimizer, max_epochs):
        """Warmup (1 epoch) + cosine decay over the epochs of one phase."""
        warmup = len(train_loader)
        total_steps = max_epochs * len(train_loader)

        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / warmup  # linear ramp from ~0 to 1
            progress = (step - warmup) / (total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine down to ~0

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def train_epoch(optimizer, scheduler, trainable):
        model.train()
        if freeze_bn:  # phase 1: the pretrained normalization stays put too
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        loss_metric = MeanMetric().to(device)
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()  # the schedule advances every batch
            loss_metric.update(loss.detach(), weight=x.size(0))
        return loss_metric.compute().item()

    def evaluate():
        model.eval()
        loss_metric = MeanMetric().to(device)
        acc_metric = MulticlassAccuracy(num_classes=10).to(device)
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.inference_mode():
                logits = model(x)
                preds = logits.argmax(dim=1)
            loss_metric.update(loss_fn(logits, y), weight=x.size(0))
            acc_metric.update(preds, y)
        return loss_metric.compute().item(), acc_metric.compute().item()

    def fit(optimizer, trainable, max_epochs, ckpt_path, patience=4):
        scheduler = make_scheduler(optimizer, max_epochs)
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        best_acc, wait = 0.0, 0
        for epoch in range(1, max_epochs + 1):
            t0 = time.perf_counter()
            train_loss = train_epoch(optimizer, scheduler, trainable)
            val_loss, val_acc = evaluate()
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            marker = ""
            if val_acc > best_acc:
                best_acc, wait = val_acc, 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_acc": val_acc,
                    },
                    ckpt_path,
                )
                marker = " *"
            else:
                wait += 1
            print(
                f"epoch {epoch:2d}  train {train_loss:.3f}  val {val_loss:.3f}  "
                f"acc {val_acc:5.1%}  {time.perf_counter() - t0:4.1f} s{marker}"
            )
            if wait >= patience:
                print(f"early stop: no improvement for {patience} epochs")
                break
        return history

    def peak_memory():
        return f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"

    # --- phase 1: train the head only ----------------------------------------
    for p in model.parameters():
        p.requires_grad_(False)  # freeze everything
    model.fc.weight.requires_grad_(True)  # ... then unfreeze the new head
    model.fc.bias.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    freeze_bn = True
    print(f"\nPhase 1: {sum(p.numel() for p in trainable):,} trainable parameters")
    history_fe = fit(optimizer, trainable, 6, root / "best_fe.pt")
    if device.type == "cuda":
        print(f"Peak GPU memory: {peak_memory()}")
        torch.cuda.reset_peak_memory_stats()

    # --- phase 2: fine-tune everything ----------------------------------------
    model.load_state_dict(
        torch.load(root / "best_fe.pt", weights_only=True, map_location="cpu")["model"]
    )
    for p in model.parameters():
        p.requires_grad_(True)
    freeze_bn = False  # the whole network, normalization included, adapts now
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": 1e-4},  # the pretrained features move gently
            {"params": model.fc.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.01,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]  # now all of them
    print(f"\nPhase 2: {sum(p.numel() for p in trainable):,} trainable parameters")
    history_ft = fit(optimizer, trainable, 5, root / "best_ft.pt")
    if device.type == "cuda":
        print(f"Peak GPU memory: {peak_memory()}")

    torch.save(
        {"phase 1": history_fe, "phase 2": history_ft}, root / "history_transfer.pt"
    )


if __name__ == "__main__":
    main()
