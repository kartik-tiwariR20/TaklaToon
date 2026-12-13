"""Independent bootstrapped delta models; no access to evaluator metadata."""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from .dynamics import DynamicsModel
from taklatoon.training.data import load_runs, split_episodes
from taklatoon.training.offline import TrainingConfig, tensors, write_json


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        if len(members) < 2:
            raise ValueError('An ensemble needs at least two members')
        self.members = nn.ModuleList(members)

    def predict(self, observations, actions):
        """One separate trajectory per model (E, B, 21)."""
        return torch.stack([m.predict(observations[i], actions) for i, m in enumerate(self.members)])

    @property
    def size(self):
        return len(self.members)

    def save(self, path, metadata):
        with Path(path).open('xb') as f:
            torch.save({'schema': 'taklatoon.ensemble.v1', 'hidden_size': self.members[0].hidden_size,
                        'size': self.size, 'state': self.state_dict(), 'metadata': metadata}, f)

    @classmethod
    def load(cls, path):
        obj = torch.load(path, weights_only=True, map_location='cpu')
        if obj['schema'] != 'taklatoon.ensemble.v1':
            raise ValueError('Unsupported ensemble checkpoint')
        model = cls([DynamicsModel(obj['hidden_size']) for _ in range(obj['size'])])
        model.load_state_dict(obj['state'])
        model.eval()
        return model


def train_ensemble(directories, output, config=None, size=5):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _train_ensemble(directories, output, config, size)
    finally:
        torch.set_num_threads(threads)


def _train_ensemble(directories, output, config=None, size=5):
    config = config or TrainingConfig()
    if size < 2:
        raise ValueError('size must be at least two')
    data = load_runs(directories)
    train, val, split = split_episodes(data, config.validation_fraction, config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(config.seed)
    models, diagnostics, boots = [], [], []
    started = time.perf_counter()
    validation = tensors(data, val)
    full = tensors(data, train)
    from copy import deepcopy
    for i in range(size):
        # Whole-episode bootstrap; validation split and normalizers remain shared.
        selected = rng.choice(split['training_episodes'], len(split['training_episodes']), replace=True)
        indices = np.concatenate([np.flatnonzero(data.episode_ids == ep) for ep in selected])
        obs, actions, targets = tensors(data, indices)
        boots.append(selected.tolist())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + i)
            model = DynamicsModel(config.hidden_size)
            model.fit_normalizers(full[0], full[2])
            optim = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            best = float('inf')
            for epoch in range(config.epochs):
                for batch in torch.randperm(len(obs)).split(config.batch_size):
                    optim.zero_grad(set_to_none=True)
                    loss = model.loss(obs[batch], actions[batch], targets[batch])
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite ensemble training loss")
                    loss.backward()
                    optim.step()
                with torch.no_grad():
                    score = float(model.loss(*validation))
                if score < best:
                    best, state = score, deepcopy(model.state_dict())
            model.load_state_dict(state)
            model.eval()
            models.append(model)
            diagnostics.append(best)
        print(f'Member {i+1}/{size}: validation loss {best:.5f}', flush=True)
    ensemble = Ensemble(models)
    meta = {'offline_transitions': len(data.actions), 'training_transitions': len(train),
            'validation_transitions': len(val), 'training_seconds': time.perf_counter()-started,
            'member_validation_losses': diagnostics, 'bootstrap_episodes': boots,
            'config': vars(config), 'sources': data.sources}
    ensemble.save(output/'ensemble.pt', meta)
    write_json(output/'split.json', split)
    with torch.no_grad():
        obs, actions, targets = validation
        preds = ensemble.predict(obs.expand(size, -1, -1), actions)
        meta['validation_motion_mse'] = float((preds.mean(0)[:, :4]-targets[:, :4]).square().mean())
        meta['validation_disagreement'] = float(preds[:, :, :4].var(0, unbiased=False).mean())
    from taklatoon.evaluation.diagnostics import rollout_metrics
    meta["rollout"] = rollout_metrics(ensemble, data, val, config.rollout_horizon)
    write_json(output/'metrics.json', meta)
    return meta
