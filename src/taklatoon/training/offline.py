"""CPU training, validation selection, and honest prediction diagnostics."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import platform
import time
import numpy as np
import torch
from taklatoon.models.dynamics import DynamicsModel
from .data import load_runs, split_episodes


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 50
    batch_size: int = 256
    hidden_size: int = 128
    learning_rate: float = .001
    validation_fraction: float = .2
    rollout_horizon: int = 15

    def __post_init__(self):
        for name in ("epochs", "batch_size", "hidden_size", "rollout_horizon"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")


def tensors(data, indices):
    return (torch.from_numpy(data.observations[indices]), torch.from_numpy(data.actions[indices]),
            torch.from_numpy(data.next_observations[indices]))


@torch.no_grad()
def evaluate(model, data, indices, horizon=15):
    """One-step and free-running, recorded-action rollout errors.

    Persistence leaves the initial kinematic state unchanged. Errors are in the
    observation contract's scaled units, plus MSE standardized by training delta
    scales. No imagined transition calls the simulator. Windows never cross an
    episode boundary; no predictions are scored after a recorded terminal step.
    """
    if len(indices) == 0 or horizon < 1:
        raise ValueError("Evaluation needs transitions and a positive horizon")
    model.eval()
    observations, actions, targets = tensors(data, indices)
    predictions = torch.cat([model.predict(observations[i:i+1024], actions[i:i+1024])
                             for i in range(0, len(indices), 1024)])
    error = predictions[:, :4] - targets[:, :4]
    persistence = observations[:, :4] - targets[:, :4]
    scale = model.delta_normalizer.scale

    def motion_metrics(errors):
        return {"kinematic_mse": float(errors.square().mean()),
                "normalized_kinematic_mse": float((errors / scale).square().mean()),
                "per_feature_mse": dict(zip(("x", "y", "vx", "vy"), errors.square().mean(0).tolist()))}

    result = {"transitions": len(indices), "model": motion_metrics(error),
              "persistence": motion_metrics(persistence),
              "grounded_accuracy": float((predictions[:, 4] == targets[:, 4]).float().mean()),
              "target_hold_mse": float((predictions[:, 8] - targets[:, 8]).square().mean()),
              "slices": {}}
    masks = {"contact_change": observations[:, 4] != targets[:, 4],
             "airborne": (observations[:, 4] == 0) & (targets[:, 4] == 0),
             "grounded": (observations[:, 4] == 1) & (targets[:, 4] == 1)}
    for name, mask in masks.items():
        result["slices"][name] = {"transitions": int(mask.sum()),
                                   "model": motion_metrics(error[mask]) if mask.any() else None,
                                   "persistence": motion_metrics(persistence[mask]) if mask.any() else None}
    selected = np.zeros(len(data.actions), dtype=bool)
    selected[indices] = True
    # Data is contiguous within each episode after validation by load_runs.
    starts = np.arange(max(0, len(data.actions) - horizon + 1))
    valid = np.ones(len(starts), dtype=bool)
    for offset in range(horizon):
        valid &= selected[starts + offset]
        valid &= data.episode_ids[starts] == data.episode_ids[starts + offset]
    starts = starts[valid]
    available = len(starts)
    # Bound diagnostic cost; choose deterministic, evenly spaced windows.
    if available > 256:
        starts = starts[np.linspace(0, available - 1, 256, dtype=int)]
    rollout = {"horizon": horizon, "windows": len(starts), "available_windows": available,
               "sampling": "At most 256 evenly spaced eligible windows", "by_step": []}
    if len(starts):
        initial = torch.from_numpy(data.observations[starts])
        predicted = initial.clone()
        for step in range(horizon):
            predicted = model.predict(predicted, torch.from_numpy(data.actions[starts + step]))
            actual = torch.from_numpy(data.next_observations[starts + step])
            if not torch.isfinite(predicted).all():
                rollout["nonfinite_at_step"] = step + 1
                break
            rollout["by_step"].append({"step": step + 1,
                "model": motion_metrics(predicted[:, :4] - actual[:, :4]),
                "persistence": motion_metrics(initial[:, :4] - actual[:, :4])})
    result["rollout"] = rollout
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(directories, output, config=None):
    config = config or TrainingConfig()
    data = load_runs(directories)
    training, validation, split = split_episodes(data, config.validation_fraction, config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "split.json", split)
    write_json(output / "config.json", asdict(config))
    # A single CPU thread makes this small workload faster and repeatable locally.
    previous_threads = torch.get_num_threads()
    started = time.perf_counter()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            model = DynamicsModel(config.hidden_size)
            obs, actions, targets = tensors(data, training)
            model.fit_normalizers(obs, targets)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            generator = torch.Generator().manual_seed(config.seed)
            best_loss, best_state, best_epoch = math.inf, None, None
            val_obs, val_actions, val_targets = tensors(data, validation)
            with (output / "history.jsonl").open("w", encoding="utf-8") as history:
                for epoch in range(1, config.epochs + 1):
                    model.train()
                    order = torch.randperm(len(training), generator=generator)
                    total_loss = 0.
                    for batch in order.split(config.batch_size):
                        optimizer.zero_grad(set_to_none=True)
                        loss = model.loss(obs[batch], actions[batch], targets[batch])
                        if not torch.isfinite(loss):
                            raise ValueError("Training diverged to a nonfinite loss")
                        loss.backward()
                        optimizer.step()
                        total_loss += float(loss.detach()) * len(batch)
                    model.eval()
                    with torch.no_grad():
                        validation_loss = sum(float(model.loss(val_obs[i:i+1024], val_actions[i:i+1024],
                            val_targets[i:i+1024])) * len(val_obs[i:i+1024])
                            for i in range(0, len(validation), 1024)) / len(validation)
                    row = {"epoch": epoch, "training_loss": total_loss / len(training),
                           "validation_loss": validation_loss}
                    history.write(json.dumps(row, allow_nan=False) + "\n")
                    history.flush()
                    if validation_loss < best_loss:
                        best_loss, best_state, best_epoch = validation_loss, deepcopy(model.state_dict()), epoch
                    if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
                        print(f"Epoch {epoch}/{config.epochs}: train={row['training_loss']:.5f}, val={validation_loss:.5f}")
            model.load_state_dict(best_state)
            model.eval()
            metrics = evaluate(model, data, validation, config.rollout_horizon)
            report = {"schema_version": "taklatoon.training.v1", "config": asdict(config),
                      "selection": "Minimum validation motion MSE + grounded BCE + hold MSE",
                      "best_epoch": best_epoch, "best_validation_loss": best_loss,
                      "training_transitions": len(training), "validation_transitions": len(validation),
                      "offline_transitions": len(data.actions), "elapsed_seconds": time.perf_counter() - started,
                      "device": "cpu", "threads": 1, "machine": platform.machine(),
                      "python": platform.python_version(), "torch": str(torch.__version__),
                      "numpy": np.__version__, "validation": metrics,
                      "limitations": "Development prediction metrics only; no held-out physics test, planner or adaptation."}
            model.save(output / "model.pt", {"config": asdict(config), "best_epoch": best_epoch})
            write_json(output / "metrics.json", report)
            return report
    finally:
        torch.set_num_threads(previous_threads)
