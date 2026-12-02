import copy  # to duplicate the model before training it

import torch
from torch import nn


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.net(x)


def main():
    device = (
        torch.accelerator.current_accelerator()
        if torch.accelerator.is_available()
        else torch.device("cpu")
    )
    print(f"Torch version: {torch.__version__}\nDevice: {device}")
    torch.manual_seed(42)

    # one batch of 64 fake samples, 32 features, 10 classes
    batch = torch.randn(64, 32, device=device)
    labels = torch.randint(0, 10, (64,), device=device)
    loss_fn = nn.CrossEntropyLoss()

    # same starting weights for both paths
    reference = Tiny().to(device)
    accumulated = copy.deepcopy(reference)

    # path 1: one batch of 64
    loss = loss_fn(reference(batch), labels)
    loss.backward()
    ref_grads = [p.grad.clone() for p in reference.parameters()]

    # path 2: 4 microbatches of 16
    n_micro = 4
    for micro_x, micro_y in zip(batch.split(16), labels.split(16)):
        # each microbatch contributes its share of the batch mean: loss / n_micro
        loss = loss_fn(accumulated(micro_x), micro_y) / n_micro
        loss.backward()  # adds to the gradients of the previous microbatches
    acc_grads = [p.grad for p in accumulated.parameters()]

    print([torch.allclose(a, b, atol=1e-5) for a, b in zip(ref_grads, acc_grads)])


if __name__ == "__main__":
    main()
