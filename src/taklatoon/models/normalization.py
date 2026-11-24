"""Training-fitted transforms stored as checkpoint buffers."""
import torch
from torch import nn


class Standardizer(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))

    @torch.no_grad()
    def fit(self, values):
        if values.ndim != 2 or len(values) == 0 or not torch.isfinite(values).all():
            raise ValueError("Normalization requires a finite, nonempty feature matrix")
        self.mean.copy_(values.mean(0))
        # Constant features must remain usable on new states without division by zero.
        self.scale.copy_(values.std(0, unbiased=False).clamp_min(1e-3))

    def forward(self, values):
        return (values - self.mean) / self.scale

    def inverse(self, values):
        return values * self.scale + self.mean
