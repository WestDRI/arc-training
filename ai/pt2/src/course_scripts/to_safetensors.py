from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file


def main():
    root = Path("data")

    # map_location="cpu": the file was saved on a GPU; load its tensors on the CPU
    state = torch.load(root / "best_ft.pt", weights_only=True, map_location="cpu")
    tensors = {k: v.contiguous().cpu() for k, v in state["model"].items()}
    save_file(
        tensors,
        root / "best_ft.safetensors",
        metadata={"val_acc": f"{state['val_acc']:.3f}", "epoch": str(state["epoch"])},
    )
    print(f"Saved {len(tensors)} tensors")

    loaded = load_file(root / "best_ft.safetensors")
    print("Round trip intact:", torch.equal(loaded["fc.weight"], tensors["fc.weight"]))

    with safe_open(root / "best_ft.safetensors", framework="pt") as f:
        print("Metadata:", f.metadata())  # our metadata travelled along
        print(
            "Shape of one tensor, without loading it:",
            f.get_slice("fc.weight").get_shape(),
        )


if __name__ == "__main__":
    main()
