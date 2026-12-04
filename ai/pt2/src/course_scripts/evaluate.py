from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchmetrics.classification import MulticlassAccuracy, MulticlassConfusionMatrix
from torchvision.datasets import EuroSAT
from torchvision.models import resnet18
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

    root = Path("data")
    IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    val_tf = T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    classes = EuroSAT(root=root).classes
    idx = torch.load(root / "split.pt", weights_only=True)
    val = Subset(EuroSAT(root=root, transform=val_tf), idx["val"])

    loader_kwargs = {
        "batch_size": 64,
        "num_workers": 8,
        "persistent_workers": True,
        "pin_memory": True,
    }
    val_loader = DataLoader(val, **loader_kwargs)
    print(f"Validation images: {len(val)}")

    # the same architectures as in training, with their best weights restored
    cnn = Net().to(device)
    cnn.load_state_dict(
        torch.load(root / "best.pt", weights_only=True, map_location="cpu")["model"]
    )
    ft = resnet18(num_classes=10).to(device)
    ft.load_state_dict(
        torch.load(root / "best_ft.pt", weights_only=True, map_location="cpu")["model"]
    )

    # one loss per image: the batch mean is useless for finding bad cases
    per_sample_loss = nn.CrossEntropyLoss(reduction="none")

    def collect_predictions(model):
        """Predictions, targets, and per-image losses over the validation set."""
        model.eval()
        preds, targets, losses = [], [], []
        with torch.inference_mode():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits = model(x)
                preds.append(logits.argmax(dim=1).cpu())
                targets.append(y.cpu())
                losses.append(per_sample_loss(logits, y).cpu())
        return torch.cat(preds), torch.cat(targets), torch.cat(losses)

    results = {
        "from-scratch CNN": collect_predictions(cnn),
        "fine-tuned ResNet-18": collect_predictions(ft),
    }
    targets = results["from-scratch CNN"][1]

    micro = MulticlassAccuracy(num_classes=10)
    macro = MulticlassAccuracy(num_classes=10, average="macro")
    confusion = MulticlassConfusionMatrix(num_classes=10)

    names = list(results)
    recalls = {}
    print(f"\n{'':22} {'micro':>7} {'macro':>7}")
    for name, (preds, _, _) in results.items():
        cm = confusion(preds, targets)  # rows: true class, columns: predicted class
        recalls[name] = (cm.diagonal() / cm.sum(dim=1)).tolist()  # found / true count
        print(f"{name:22} {micro(preds, targets):7.1%} {macro(preds, targets):7.1%}")

    print(f"\n{'per-class recall':22} {names[0]:>22} {names[1]:>22}")
    for i, cls in enumerate(classes):
        print(f"{cls:22} {recalls[names[0]][i]:22.1%} {recalls[names[1]][i]:22.1%}")

    torch.save(
        {"classes": classes, "targets": targets} | results, root / "predictions.pt"
    )


if __name__ == "__main__":
    main()
