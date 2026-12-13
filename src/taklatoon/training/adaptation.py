"""Task-local online fitting from observed transitions only."""
from collections import deque
import numpy as np
import torch


class Adapter:
    def __init__(self, ensemble, seed, interval=5, gradient_steps=2, capacity=256, lr=0.0003):
        if min(interval, gradient_steps, capacity) < 1:
            raise ValueError('Adaptation settings must be positive')
        self.ensemble = ensemble
        self.interval, self.gradient_steps = interval, gradient_steps
        self.buffer = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)
        self.optimizers = [torch.optim.Adam(m.parameters(), lr=lr) for m in ensemble.members]
        self.count = 0

    def observe(self, obs, action, target):
        self.buffer.append((obs.copy(), int(action), target.copy()))
        self.count += 1
        if self.count % self.interval:
            return False
        rows = list(self.buffer)
        for model, optimizer in zip(self.ensemble.members, self.optimizers):
            for _ in range(self.gradient_steps):
                batch = [rows[i] for i in self.rng.integers(len(rows), size=min(64, len(rows)))]
                x, a, y = zip(*batch)
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(torch.tensor(np.array(x)), torch.tensor(a), torch.tensor(np.array(y)))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
        return True
