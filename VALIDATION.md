# Validation of TaklaToon

## Adaptive controller milestone — 13 December 2026

- 58 automated tests pass (51 original plus 7 new cases); Gymnasium API and scripted feasibility checks pass.
- Five bootstrapped MLPs trained on 17,211 transitions across all three games. On validation episodes, projected ensemble 15-step MSE was 0.008975 versus 0.111201 for persistence.
- Learned-model MPC completed all three familiar tasks without probes: MotionLab in 116 actions, JumpLab and GapRunner in 98 each.
- Evaluated 30 standard-layout matched runs and 10 alternate-layout matched runs with held-out physics; all four neural methods completed every run. Active probing was slower and less safe than random/scripted probing in this pilot.
- Verified an adaptive-controller episode replay (54 transitions), a CEM-controlled completion and replay (98 transitions), the visual demo loop using SDL dummy mode, and the full configuration-driven pipeline with tiny budgets.
- See [report](reports/REPORT.md), [data](reports/pilot-results.csv), and [presentation](reports/PRESENTATION.md). The larger full benchmark has not been run; optional extra mechanics are outside the core MVP.


## Offline world-model milestone — 24 November 2026

Validated on macOS arm64 with Python 3.11.15 and PyTorch 2.15.0, using one CPU thread for training. The commands at the top of the README reproduce data collection and training; use new output directories for repeated runs. Generated datasets and checkpoints stay under ignored `runs/`.

- The full suite passes 51 tests, including the original 33 environment tests.
- Added checks cover whole-episode/seed splits, invalid recordings, train-only normalization, static geometry consistency, checkpoint reloads, repeatable training, improvement over persistence on a small MotionLab trajectory, and rollout boundaries.
- Collected 7,963 transitions over 48 GapRunner episodes: 24 held-action random episodes (seeds 100–123) and 24 scripted episodes (200–223), with randomized physics and a 300-action cap. These are data-collection policies, not learned-controller results.
- Split seed 42 assigns 6,574 transitions to training and 1,389 to validation. Actual episode assignments and input SHA-256 fingerprints are saved in `split.json`.
- Trained a 128/128 ReLU MLP for 60 epochs, batch size 256, Adam learning rate 0.001. Selected epoch 59 by validation loss (normalized motion MSE + grounded BCE + hold-progress MSE). Training plus validation diagnostics took about 2.55 seconds on this machine; this excludes collection, imports, and process startup.
- Fresh-seed check: 1,300 transitions from eight random-policy episodes, seeds 1000–1007. These use the same layout and parameter ranges and are not a final held-out physics benchmark.

Motion MSE averages errors for x, y, vx, and vy in the fixed observation units documented in `OBSERVATIONS.md`. Persistence predicts unchanged kinematics. Fifteen-step errors are measured at the last step of 256 evenly spaced, valid recorded-action windows:

| Data | One-step model | One-step persistence | 15-step model | 15-step persistence |
|---|---:|---:|---:|---:|
| Validation | 0.000819 | 0.003528 | 0.124552 | 0.092526 |
| Fresh seeds | 0.001115 | 0.004851 | 0.282045 | 0.152537 |

One-step error improves by approximately 77% in both checks. Fifteen-step errors are worse than persistence: this model is not yet validated for planning. Contact classification is approximately 99.86% on validation and 99.69% on fresh seeds, but accurate one-step contact labels do not prevent compounding rollout error. Unknown physics, coverage, and contact transitions remain modelling limitations. The next milestone should improve and inspect short rollouts before relying on them in MPC.

The checkpoint carries fitted normalization, architecture, and weights. `metrics.json` records feature errors, contact/airborne breakdowns, rollout errors, counts, configuration, versions, and timing. No active adaptation, ensemble, learned-controller success, or final benchmark claim follows from these checks.

## Original environment validation

The implementation was exercised on Windows with Python 3.13.7. Exact installed versions are in `requirements-tested.txt`.

## Checks performed

- 33 automated pytest cases passed.
- Gymnasium's environment checker passed.
- The registered `TaklaToon-v0` interface was reset and stepped.
- All three tasks completed under all four fixed presets with the simple scripted reference controller.
- MotionLab's normal-preset reference completed in 147 actions. JumpLab and GapRunner each completed in 98 actions.
- Seeded randomized trajectories reproduced on repeated runs.
- Recorded randomized tasks replayed with matching observations, rewards, and terminal flags.
- An intentionally altered logged reward caused replay verification to fail as expected.
- Manual controls, scenario switches, pause, reference toggle, and cleanup ran through the actual application loop using SDL's dummy display and synthetic events.
- Click targets were tested after display resizing.
- RGB rendering returned uint8 images and did not advance the physics state.
- A real sample run contains 294 transitions from three scripted GapRunner completions.

These checks establish environment functionality and basic reproducibility on the tested setup. They do not demonstrate a trained AI, an active-exploration improvement, cross-platform bitwise determinism, or playability of every arbitrary custom physics setting.

## Reproduce the checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe run.py check
.\.venv\Scripts\python.exe run.py inspect examples\sample-run
.\.venv\Scripts\python.exe run.py replay examples\sample-run --episode 0 --headless
```

The tests use dummy display handling where appropriate. The delivered screenshot is an actual RGB render from the implemented environment. The live manual-play experience should also be tested by your team through the included VS Code launch profile.

