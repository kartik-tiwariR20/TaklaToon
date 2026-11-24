"""Validated episode data. This module never opens evaluator.jsonl."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from taklatoon.env import OBSERVATION_NAMES


@dataclass
class TransitionData:
    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    episode_ids: np.ndarray
    episodes: list[dict]
    sources: list[dict]

    def indices_for(self, episodes):
        return np.flatnonzero(np.isin(self.episode_ids, episodes))


def load_runs(directories):
    """Load closed recorder runs, namespacing episode IDs across directories.

    Read only the public manifest, episode summary and transitions. Seeds are
    split metadata, never model inputs. Duplicate source files are rejected.
    """
    rows, episode_ids, episodes, sources = [], [], [], []
    seen_hashes = set()
    for directory in directories:
        root = Path(directory).resolve()
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != "taklatoon.transitions.v1"
                or manifest.get("observation_names") != list(OBSERVATION_NAMES)):
            raise ValueError(f"Unsupported observation/transition schema: {root}")
        raw = (root / "transitions.jsonl").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate transition source: {root}")
        seen_hashes.add(digest)
        with (root / "episodes.csv").open(encoding="utf-8", newline="") as stream:
            summaries = list(csv.DictReader(stream))
        summary_by_id = {int(row["episode_id"]): row for row in summaries}
        if len(summary_by_id) != len(summaries):
            raise ValueError(f"Duplicate episode summaries: {root}")
        grouped = {}
        for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            row = json.loads(line)
            context = f"{root}/transitions.jsonl:{line_number}"
            if type(row.get("episode_id")) is not int or row["episode_id"] not in summary_by_id:
                raise ValueError(f"Unknown episode at {context}; close the recorder first")
            group = grouped.setdefault(row["episode_id"], [])
            if type(row.get("step")) is not int or row["step"] != len(group) + 1:
                raise ValueError(f"Nonconsecutive steps at {context}")
            for key in ("observation", "next_observation"):
                value = np.asarray(row[key], dtype=np.float32)
                if value.shape != (len(OBSERVATION_NAMES),) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {key} at {context}")
            if type(row.get("action")) is not int or not 0 <= row["action"] < 6:
                raise ValueError(f"Invalid action at {context}")
            if any(type(row.get(key)) is not bool for key in ("terminated", "truncated")):
                raise ValueError(f"Invalid terminal flags at {context}")
            if row["terminated"] and row["truncated"]:
                raise ValueError(f"Conflicting terminal flags at {context}")
            if not np.isfinite(row["reward"]):
                raise ValueError(f"Nonfinite reward at {context}")
            if group:
                previous = group[-1]
                if previous["terminated"] or previous["truncated"]:
                    raise ValueError(f"Transition after episode end at {context}")
                if not np.allclose(previous["next_observation"], row["observation"], atol=1e-6, rtol=0):
                    raise ValueError(f"Discontinuous trajectory at {context}")
            group.append(row)
        for local_id, summary in summary_by_id.items():
            group = grouped.get(local_id, [])
            if len(group) != int(summary["steps"]):
                raise ValueError(f"Episode summary does not match transitions: {root}, {local_id}")
            if not group:
                continue
            if any(str(group[-1][key]) != summary[key] for key in ("terminated", "truncated")):
                raise ValueError(f"Episode end flags do not match summary: {root}, {local_id}")
            index = len(episodes)
            seed = int(summary["seed"]) if summary["seed"] else None
            episodes.append({"id": index, "source": len(sources), "episode_id": local_id,
                             "seed": seed, "transitions": len(group)})
            rows.extend(group)
            episode_ids.extend([index] * len(group))
        sources.append({"directory": str(root), "sha256": digest,
                        "episodes_sha256": hashlib.sha256((root / "episodes.csv").read_bytes()).hexdigest()})
    if not rows:
        raise ValueError("No transitions to train or evaluate")
    return TransitionData(
        np.asarray([r["observation"] for r in rows], dtype=np.float32),
        np.asarray([r["action"] for r in rows], dtype=np.int64),
        np.asarray([r["next_observation"] for r in rows], dtype=np.float32),
        np.asarray([r["terminated"] for r in rows], dtype=bool),
        np.asarray([r["truncated"] for r in rows], dtype=bool),
        np.asarray(episode_ids, dtype=np.int64), episodes, sources)


def split_episodes(data, validation_fraction=.2, seed=42):
    """Keep whole episodes and repeated seeds together, even across runs."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups = {}
    for episode in data.episodes:
        key = ("seed", episode["seed"]) if episode["seed"] is not None else ("episode", episode["id"])
        groups.setdefault(key, []).append(episode["id"])
    if len(groups) < 2:
        raise ValueError("Training needs at least two distinct episode/seed groups")
    keys = list(groups)
    order = np.random.default_rng(seed).permutation(len(keys))
    n_validation = min(len(keys) - 1, max(1, round(len(keys) * validation_fraction)))
    validation = sorted(e for i in order[:n_validation] for e in groups[keys[i]])
    training = sorted(e for i in order[n_validation:] for e in groups[keys[i]])
    manifest = {"schema_version": "taklatoon.split.v1", "seed": seed,
                "validation_fraction": validation_fraction, "sources": data.sources,
                "episodes": data.episodes, "training_episodes": training,
                "validation_episodes": validation,
                "scope": "Development split by episode and seed; not a held-out physics/layout test."}
    return data.indices_for(training), data.indices_for(validation), manifest
