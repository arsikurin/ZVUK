import torch
from torch import nn


class CrossEntropyLoss(nn.Module):
    def __init__(self, weight: list[float] | None = None):
        super().__init__()

        weight_tensor = None
        if weight is not None:
            weight_tensor = torch.tensor(weight, dtype=torch.float32)

        self.loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, **batch):
        return {"loss": self.loss_fn(logits, labels)}
