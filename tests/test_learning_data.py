import json
import numpy as np
import pytest
from taklatoon import TaklaToonEnv
from taklatoon.recording import TransitionRecorder
from taklatoon.training.data import load_runs, split_episodes


def record(path, seeds=(10, 11, 12, 13), action=2):
    env = TransitionRecorder(TaklaToonEnv(level="motion", max_steps=12), path, "test")
    try:
        for seed in seeds:
            env.reset(seed=seed)
            for _ in range(12):
                env.step(action)
    finally:
        env.close()
    return path


def test_split_preserves_episodes_and_seed_groups_without_hidden_data(tmp_path):
    first = record(tmp_path / "first")
    second = record(tmp_path / "second", action=5)
    # Loading must work without any access to the evaluator file.
    (first / "evaluator.jsonl").unlink()
    (second / "evaluator.jsonl").unlink()
    data = load_runs([first, second])
    training, validation, manifest = split_episodes(data, .5, 4)
    assert len(training) + len(validation) == 96
    assert not set(training) & set(validation)
    train_seeds = {data.episodes[e]["seed"] for e in manifest["training_episodes"]}
    val_seeds = {data.episodes[e]["seed"] for e in manifest["validation_episodes"]}
    assert not train_seeds & val_seeds
    np.testing.assert_array_equal(split_episodes(data, .5, 4)[0], training)
    assert len(set(data.episode_ids[training]) & set(data.episode_ids[validation])) == 0


def test_duplicate_source_and_insufficient_groups_rejected(tmp_path):
    path = record(tmp_path / "run", seeds=(42,))
    with pytest.raises(ValueError, match="Duplicate transition source"):
        load_runs([path, path])
    with pytest.raises(ValueError, match="at least two"):
        split_episodes(load_runs([path]))


@pytest.mark.parametrize("corruption,match", [
    ("action", "Invalid action"), ("continuity", "Discontinuous"),
    ("step", "Nonconsecutive"), ("end", "after episode end"),
    ("summary", "summary does not match"), ("schema", "Unsupported"),
])
def test_corrupt_recordings_fail_early(tmp_path, corruption, match):
    path = record(tmp_path / "run")
    file = path / "transitions.jsonl"
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    if corruption == "action": rows[0]["action"] = 6
    elif corruption == "continuity": rows[1]["observation"][0] += 1
    elif corruption == "step": rows[1]["step"] = 20
    elif corruption == "end": rows[0]["terminated"] = True
    elif corruption == "summary": rows.pop()
    elif corruption == "schema":
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["observation_names"].reverse()
        (path / "manifest.json").write_text(json.dumps(manifest))
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=match):
        load_runs([path])


def test_environment_cli_does_not_import_optional_torch():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-c",
                    "import sys; import taklatoon.cli; assert 'torch' not in sys.modules"], check=True)
