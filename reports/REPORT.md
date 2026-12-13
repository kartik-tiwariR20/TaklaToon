# TaklaToon: Active adaptation to unfamiliar platform-game physics

## Abstract
TaklaToon implements a state-based model learner and receding-horizon controller for three original 2D games with hidden dynamics. A five-member bootstrap ensemble learns from offline transitions and optionally specializes online. In a small held-out physics pilot, the neural methods completed every run, but the implemented disagreement-driven probing was less interaction-efficient than simpler probe strategies. This is a negative result for the specific active-probe heuristic, not evidence against active learning generally.

## Method
- Pymunk provides the real fixed-step environment; the learner reads only the 21-element observation vector and chooses one of six actions. Physics values are recorded separately for evaluation/replay.
- Five independent delta MLPs (two hidden layers of 128, ReLU) were initialized independently and trained on whole-episode bootstrap samples. Normalization is fitted to the shared training split only.
- MPC rolls forward each member separately; public geometry projects floor penetrations and corrects grounded drift. It scores progress, one-time predicted goal/fall events, and risk. It executes only the first action. Random shooting and categorical CEM are implemented.
- Active probes score `0.35 * goal_score + min(normalized_disagreement, 5)`; random probes resample held actions every five steps. Scripted probes alternate acceleration, release, jump, and braking. Active/random/scripted use recent-only online updates; frozen uses the random probe routine without learning. The analytical baseline fits gravity, jump speed and drag directly from observed motion and uses approximate known game equations and the same MPC.

## Offline experiment
- Hardware: macOS arm64, CPU, single PyTorch thread; Python 3.11 and PyTorch 2.15.0.
- 96 episodes, 17,211 recorded transitions (13,795 training and 3,416 validation). Standard layouts; randomized normal physics; held-action random and scripted controllers. Seed groups 100–123, 200–223, 300–311, 400–411, 500–511, 600–611.
- 40 epochs, batch 256, Adam 0.001, five bootstrap members, training split seed 42. Fit plus checkpoint time ~3.08 seconds on the tested machine, excluding data collection and process startup.
- Validation one-step ensemble motion MSE: 0.000946; member-disagreement variance: 0.0000677. MSE uses the fixed normalized observation units, not pixels.
- Fifteen-step recorded-action windows: raw ensemble MSE 0.010526; projected ensemble 0.008975; persistence 0.111201. These validation metrics are not the independent physics benchmark.

![Recorded-action rollout diagnostics](rollout-error.svg)

## Independent control pilot
All methods use the same task manifest, pretrained checkpoint (except the analytical method), interaction budget 300, probe boundary 60, 24-step horizon and 64 candidates. Neural online models update every five real actions, two gradient steps per member. Each fall counts against the budget and resets the same task without discarding task-local adaptation. A success stops the run. Training and test seeds are disjoint; the test physics combinations lie outside the normal-training randomization support. Standard test: 3 configurations × 2 seeds, 30 runs. Alternate-layout stress test: 2 configurations × 1 seed, 10 runs. These are small pilot samples, not the proposed larger confirmatory experiment.

| Method | Standard success | Standard actions | Standard falls | Alternate success | Alternate actions |
|---|---:|---:|---:|---:|---:|
| Active | 6/6 | 204.2 | 1.67 | 2/2 | 190.0 |
| Random | 6/6 | 172.0 | 0.33 | 2/2 | 149.5 |
| Frozen | 6/6 | 165.8 | 0.17 | 2/2 | 182.0 |
| Scripted probe | 6/6 | 153.7 | 0.00 | 2/2 | 140.0 |
| Analytical | 5/6 | 192.3 | 0.67 | 2/2 | 142.5 |

Actions are mean steps including probes and failed attempts; unsuccessful runs are capped at 300. Falls are mean per run. See [all per-run values](pilot-results.csv) and [summary](pilot-summary.json), which also include prediction error and computation times. Active standard runs averaged 2.67 seconds of planning and 0.106 seconds of update compute; random averaged 1.51 and 0.088 seconds respectively. Equal real interaction budgets do not imply equal computation: active probing runs MPC even during probes.

![Pilot actions by strategy](pilot-comparison.svg)

## Findings and limitations
- Learned MPC is operational: on familiar normal physics without probes, it completed MotionLab in 116 actions and both JumpLab and GapRunner in 98 actions each (single development seed).
- Geometry projection reduced 15-step validation error relative to the raw ensemble, but it is approximate and does not reproduce all rigid-body contacts. The model is not given the real physics coefficients.
- Active probing underperformed random and scripted probing on interaction usage despite equal success rates. Higher disagreement was not necessarily informative; it can reward unstable airborne states. Online learning did not systematically improve over a frozen model on the standard pilot.
- The analytical comparison exploits the known game-family equations; it is not an unknown-mechanics controller. The alternate layout is a single unseen geometry variant per game, not arbitrary maps.
- Pre-update probe and solve errors are logged, but their distributions differ; they are not a controlled causal estimate of adaptation benefit. Recent-only adaptation may overfit, and mixed replay is a future ablation.
- No statistical superiority, general-game transfer, or publication-level novelty is established. More configurations, independent training seeds, calibrated uncertainty, and safer probe selection are needed before making those claims.

## Reproduction and demo
See the root README. The experiment config, checkpoint provenance, split manifest, metrics, transition logs, and prediction logs are generated for each run. The tracked `training-split.json` records the measured offline split with relative source locations and SHA-256 hashes. The full configuration runs 20 held-out configurations × 5 seeds per method. It is provided but was not executed for this report.
