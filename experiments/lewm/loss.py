import torch
from torch import nn


class PerTimeStep(nn.Module):
    """Apply a batch regularizer independently to each time step."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, embeddings):
        losses = [self.function(frame.float()) for frame in embeddings.unbind(0)]
        if any(not torch.is_tensor(loss) or loss.ndim != 0 for loss in losses):
            raise ValueError("The custom regularizer must return one scalar per batch")
        if torch.is_grad_enabled() and embeddings.requires_grad and any(not loss.requires_grad for loss in losses):
            raise ValueError("The custom regularizer returned a detached loss")
        return torch.stack(losses).mean()
