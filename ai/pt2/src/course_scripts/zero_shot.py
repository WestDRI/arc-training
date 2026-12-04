import re  # to split CamelCase class names into words
from pathlib import Path

import open_clip
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import EuroSAT


def to_words(name):
    # insert a space before each capital (except the first), then lowercase
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def main():
    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )
    print(f"Torch version: {torch.__version__}\nDevice: {device}")

    root = Path("data")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    model = model.to(device).eval()
    print(f"CLIP: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
    print(f"Preprocessing: {preprocess}")

    classes = EuroSAT(root=root).classes
    idx = torch.load(root / "split.pt", weights_only=True)

    # CLIP's preprocessing, not ours: its encoder expects 224 x 224 images
    val = Subset(EuroSAT(root=root, transform=preprocess), idx["val"])

    loader_kwargs = {
        "batch_size": 128,
        "num_workers": 8,
        "persistent_workers": True,
        "pin_memory": True,
    }
    val_loader = DataLoader(val, **loader_kwargs)
    print(f"Validation images: {len(val)}")

    # the image side: one pass over the validation set, no training anywhere
    feats, targets = [], []
    with torch.inference_mode():
        for x, y in val_loader:
            f = model.encode_image(x.to(device, non_blocking=True))
            # normalized, and back on the CPU: the similarity math is tiny
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu())
            targets.append(y)
    img_features, targets = torch.cat(feats), torch.cat(targets)
    print(f"Image features: {tuple(img_features.shape)}")

    # the text side: each template turns the 10 class names into 10 sentences
    acc = {}
    for template in ("{}", "a photo of {}", "a satellite image of {}"):
        prompts = [template.format(to_words(c)) for c in classes]
        tokens = tokenizer(prompts).to(device)
        with torch.inference_mode():
            text = model.encode_text(tokens)
            text_features = torch.nn.functional.normalize(text, dim=-1).cpu()
        # cosine similarities between every image and every sentence: highest wins
        preds = (img_features @ text_features.T).argmax(dim=1)
        acc[template] = (preds == targets).float().mean()
        print(f"{template:>28}: {acc[template]:5.1%}")

    print(f"\nFirst prompts: {prompts[:3]}")

    # per-class recall of the last template
    recall = torch.stack([(preds[targets == c] == c).float().mean() for c in range(10)])
    for cls, r in zip(classes, recall):
        print(f"{cls:>22} {r:6.1%}")

    torch.save({"classes": classes, "recall": recall}, root / "zero_shot.pt")


if __name__ == "__main__":
    main()
