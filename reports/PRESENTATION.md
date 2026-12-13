# TaklaToon — project presentation

## Slide 1 — Question
Can an agent learn unfamiliar game physics faster by choosing informative experiments rather than random actions?

## Slide 2 — Environment
Three original games: MotionLab (braking), JumpLab (raised platform), GapRunner (crossing a gap). Hidden gravity, jump speed and ground drag. Fixed 30 Hz actions; visible state and geometry. No hidden values in model inputs.

## Slide 3 — Architecture
Observation → five bootstrapped dynamics MLPs → imagined candidate rollouts → MPC → one real action → transition buffer → online updates. Physics engine is used only for real interaction and evaluator checks.

## Slide 4 — Offline training
17,211 transitions, 96 episodes; whole-episode split. 40 epochs, 5 models, CPU. Fifteen-step projected ensemble MSE 0.00898 vs persistence 0.1112.

![Rollout diagnostics](rollout-error.svg)

## Slide 5 — Live demo
Run `python run.py demo runs/core-ensemble/ensemble.pt --output runs/presentation-demo --method active`. Colored trajectories are member predictions; the dotted trajectory is actual motion. The panel shows probe/solve phase, budget, falls, and prediction error.

## Slide 6 — Matched comparison
300 actions including 60 probing actions. 3 held-out physics configurations × 2 seeds; plus 2 alternate-layout tasks. Active, random, frozen, scripted-probe and analytical methods.

![Pilot comparisons](pilot-comparison.svg)

## Slide 7 — Results
Neural methods solved all 6 standard and 2 alternate tasks each. On standard layouts, active averaged 204 actions, random 172, frozen 166, and scripted 154. Active was less efficient and produced more falls; the hypothesis was not supported in this pilot.

## Slide 8 — Next research step
Calibrate disagreement against actual prediction improvement, constrain risky probes, and test history conditioning/mixed replay. Run more held-out configurations and independent training seeds. Avoid claiming general game intelligence.
