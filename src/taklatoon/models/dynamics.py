"""Small delta MLP with a contact head and observable geometry bookkeeping.

No simulator calls, hidden parameters, or geometric collision corrections occur
here. Contact and hold progress are predictions; static geometry is translated
relative to the predicted player position.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from taklatoon.env import OBSERVATION_NAMES
from .normalization import Standardizer


class DynamicsModel(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        self.hidden_size = hidden_size
        self.observation_normalizer = Standardizer(len(OBSERVATION_NAMES))
        self.delta_normalizer = Standardizer(4)
        self.network = nn.Sequential(nn.Linear(len(OBSERVATION_NAMES) + 6, hidden_size), nn.ReLU(),
                                     nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 6))

    def fit_normalizers(self, observations, next_observations):
        self.observation_normalizer.fit(observations)
        self.delta_normalizer.fit(next_observations[:, :4] - observations[:, :4])

    def forward(self, observations, actions):
        encoded = F.one_hot(actions, num_classes=6).to(observations.dtype)
        return self.network(torch.cat((self.observation_normalizer(observations), encoded), dim=-1))

    def loss(self, observations, actions, next_observations):
        output = self(observations, actions)
        delta = self.delta_normalizer(next_observations[:, :4] - observations[:, :4])
        return (F.mse_loss(output[:, :4], delta)
                + F.binary_cross_entropy_with_logits(output[:, 4], next_observations[:, 4])
                + F.mse_loss(output[:, 5], next_observations[:, 8]))

    def predict(self, observations, actions):
        output = self(observations, actions)
        delta = self.delta_normalizer.inverse(output[..., :4])
        predicted = observations.clone()
        predicted[..., :4] += delta
        predicted[..., 4] = (output[..., 4] >= 0).to(observations.dtype)
        predicted[..., 5:7] -= delta[..., :2]
        predicted[..., 7] = (actions >= 3).to(observations.dtype)
        predicted[..., 8] = output[..., 5].clamp(0, 1)
        for start in (9, 13, 17):
            present = observations[..., start + 3] > .5
            predicted[..., start] = torch.where(present, observations[..., start] - delta[..., 0], 0)
            predicted[..., start + 1] = torch.where(present, observations[..., start + 1] - delta[..., 0], 0)
            predicted[..., start + 2] = torch.where(present, observations[..., start + 2] - delta[..., 1], 0)
        return predicted

    def save(self, path, metadata=None):
        with Path(path).open("xb") as stream:
            torch.save({"schema_version": "taklatoon.dynamics.v1", "hidden_size": self.hidden_size,
                        "observation_names": list(OBSERVATION_NAMES), "state_dict": self.state_dict(),
                        "metadata": metadata or {}}, stream)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint.get("schema_version") != "taklatoon.dynamics.v1"
                or checkpoint.get("observation_names") != list(OBSERVATION_NAMES)):
            raise ValueError("Unsupported dynamics checkpoint schema")
        model = cls(checkpoint["hidden_size"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model
