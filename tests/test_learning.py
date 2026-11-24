import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from taklatoon import TaklaToonEnv
from taklatoon.models.dynamics import DynamicsModel
from taklatoon.models.normalization import Standardizer
from taklatoon.recording import TransitionRecorder
from taklatoon.training.data import load_runs
from taklatoon.training.offline import TrainingConfig, evaluate, train


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_normalizer_round_trip_and_constant_features():
    values = torch.tensor([[1., 2.], [1., 6.], [1., 10.]])
    normalizer = Standardizer(2)
    normalizer.fit(values)
    assert torch.isfinite(normalizer(values)).all()
    torch.testing.assert_close(normalizer.inverse(normalizer(values)), values)
    assert normalizer.mean.tolist() == [1., 6.]


def test_prediction_geometry_latch_and_checkpoint_round_trip(tmp_path):
    env = TaklaToonEnv(level="gap")
    try:
        obs, _ = env.reset(seed=42)
    finally:
        env.close()
    model = DynamicsModel(16)
    observations = torch.from_numpy(np.stack([obs, obs]))
    actions = torch.tensor([2, 5])
    with torch.no_grad():
        predictions = model.predict(observations, actions)
    assert predictions[:, 7].tolist() == [0., 1.]
    for start in (9, 13):
        torch.testing.assert_close(predictions[:, start] + predictions[:, 0],
                                   observations[:, start] + observations[:, 0])
        torch.testing.assert_close(predictions[:, start+2] + predictions[:, 1],
                                   observations[:, start+2] + observations[:, 1])
    assert torch.count_nonzero(predictions[:, 17:]) == 0
    torch.testing.assert_close(predictions[:, 5:7] + predictions[:, :2],
                               observations[:, 5:7] + observations[:, :2])
    model.save(tmp_path / "model.pt")
    with torch.no_grad():
        torch.testing.assert_close(DynamicsModel.load(tmp_path / "model.pt").predict(observations, actions), predictions)
    with pytest.raises(FileExistsError):
        model.save(tmp_path / "model.pt")


def make_run(path):
    env = TransitionRecorder(TaklaToonEnv(level="motion", max_steps=60), path, "test")
    try:
        for episode in range(6):
            env.reset(seed=episode)
            for step in range(60):
                env.step(2 if step < 30 else 0)
    finally:
        env.close()
    return path


def test_training_beats_persistence_and_saves_reproducible_artifacts(tmp_path):
    path = make_run(tmp_path / "data")
    config = TrainingConfig(epochs=35, hidden_size=32, batch_size=64, rollout_horizon=8)
    report = train([path], tmp_path / "trained", config)
    metrics = report["validation"]
    assert metrics["model"]["kinematic_mse"] < metrics["persistence"]["kinematic_mse"] * .3
    split = json.loads((tmp_path / "trained" / "split.json").read_text())
    data = load_runs([path])
    model = DynamicsModel.load(tmp_path / "trained" / "model.pt")
    train_indices = data.indices_for(split["training_episodes"])
    torch.testing.assert_close(model.observation_normalizer.mean,
                               torch.from_numpy(data.observations[train_indices]).mean(0))
    repeated = train([path], tmp_path / "repeated", config)
    assert repeated["validation"] == report["validation"]
    assert (tmp_path / "trained" / "history.jsonl").read_text() == (tmp_path / "repeated" / "history.jsonl").read_text()
    with pytest.raises(FileExistsError):
        train([path], tmp_path / "trained", config)
    measured = evaluate(model, data, data.indices_for(split["validation_episodes"]), horizon=8)
    assert measured == report["validation"]
    assert measured["rollout"]["windows"] == len(split["validation_episodes"]) * (60 - 8 + 1)
    assert evaluate(model, data, np.arange(len(data.actions)), horizon=61)["rollout"]["windows"] == 0


def test_normalizers_use_training_rows_only(tmp_path):
    path = make_run(tmp_path / "data")
    # Offset one whole trajectory consistently, so a validation episode is distinguishable.
    file = path / "transitions.jsonl"
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    from taklatoon.training.data import split_episodes
    _, _, split = split_episodes(load_runs([path]))
    held_out = set(split["validation_episodes"])
    for row in rows:
        if row["episode_id"] in held_out:
            row["observation"][0] += .5
            row["next_observation"][0] += .5
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    train([path], tmp_path / "trained", TrainingConfig(epochs=1))
    data = load_runs([path])
    model = DynamicsModel.load(tmp_path / "trained" / "model.pt")
    train_indices = data.indices_for(split["training_episodes"])
    torch.testing.assert_close(model.observation_normalizer.mean,
                               torch.from_numpy(data.observations[train_indices]).mean(0))
    assert abs(float(model.observation_normalizer.mean[0]) - data.observations[:, 0].mean()) > .05


@pytest.mark.parametrize("kwargs", [{"epochs": 0}, {"learning_rate": float("nan")},
                                    {"validation_fraction": 1}, {"seed": -1}])
def test_invalid_training_configuration(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_training_and_evaluation_cli(tmp_path, monkeypatch, capsys):
    import sys
    from taklatoon.cli import main
    path = make_run(tmp_path / "data")
    output = tmp_path / "trained"
    monkeypatch.setattr(sys, "argv", ["taklatoon", "train-model", str(path),
                                      "--output", str(output), "--epochs", "1"])
    main()
    assert "Saved checkpoint" in capsys.readouterr().out
    report_path = tmp_path / "evaluation.json"
    monkeypatch.setattr(sys, "argv", ["taklatoon", "evaluate-model", str(output / "model.pt"),
                                      str(path), "--output", str(report_path), "--rollout-horizon", "3"])
    main()
    report = json.loads(report_path.read_text())
    assert report["metrics"]["transitions"] == 360
    assert len(report["metrics"]["rollout"]["by_step"]) == 3
