# Position-Aware Training

## Scope

Two separate experiments were requested and approved on 2026-12-08:

1. Longer Ultimate Champion winner-only replay training.
2. A separate full-board policy trained on approximate simulated games.

These are not a merged dataset or a single combined checkpoint. Neither trainer
changes `start-live.ps1`, `start-research.ps1`, the current profile, or the running
app's selected model. Existing champion checkpoints remain intact. No live
matches or live win-rate improvement are established by these experiments.

## Spatial Decisions

`royale/spatial.py` adds a residual spatial placement head. Learned token
features are bilinearly placed onto an 18-by-32 grid. Local convolutions
represent nearby patterns, and each card's state-dependent query scores tiles.
The residual gain starts at zero so attaching the head preserves the previous
policy's predictions. It subsequently learns through the existing losses.

- Replay inputs are strictly earlier public deployment positions, card identities,
  sides and event ages. Their spatial contribution decays with age. These are
  deployment footprints, **not inferred living or moving troops**.
- `competitive-board-v5-spatial` uses observed entities, positions, team, health,
  velocity, confidence and missing-value indicators alongside existing entity
  attention, timed public events, recurrent memory, hand, own elixir and towers.
  Opponent private hand and elixir are not exposed.
- Live replay events reject future, invalid-time and private-side records.
  Missing deployment positions do not create false spatial tokens at tile zero.
- Older all-deck and competitive v2/v3/v4 checkpoints still load their original
  architectures. The new options are explicit, not silent checkpoint migrations.

## Replay Experiment

Starting point: `all-bc-20261208-061342-5c4238/best.pt`.

Dataset: `ultimate-winners-20261208-052933-9282ac`, unchanged.

- Two 10,000-step pilots: ordinary continuation versus spatial placement.
- Same parent, seed, sampled batches, 512-wide base network and batch size 512.
- Learning rate 0.00002, cosine decay, 500-step warmup, 50% horizontal reflection,
  and card-choice loss weight 0.25. EMA and tile smoothing remain disabled.
- Validation: 100,000 fixed rows, seed 8128; pilots evaluated every 2,500 steps.
- The better validation pilot receives up to **800,000 additional steps**.
- Long-run validation every 10,000 steps. Stop after eight checks without a
  cumulative balanced-loss improvement of 0.001. The best checkpoint, including
  initialization at step zero, is retained even if later training is worse.
- Test: 100,000 fixed rows, seed 9137, evaluated only after selection freezes.
  Previous model, both pilots and the final candidate share exactly that sample.

Pilot budgets match steps and examples, not runtime or compute. Spatial placement
is experimental: ordinary continuation can win the comparison. This is intentional.
The reused test split is not a new independent benchmark or a live win-rate test.

Additional replay metrics:

- Mean/p90 tile error and within-one/within-two-tile accuracy, conditioned on the
  recorded card, including cases where the policy would choose a different card.
- Same-lane placement agreement and top-three card recall.
- PLAY Brier score on the action-enriched replay sampling distribution.
- Separate imitation results for decisions within five seconds of an opponent
  deployment, and those without recent opponent deployments.
- Existing balanced cross-entropy, card accuracy, play precision/recall and
  WAIT/ability confusion remain available.

These are diagnostics, not new win rewards or verified tactical-quality labels.

## Full-Board Experiment

The new v5 policy starts separately, not by pretending replay weights were trained
on troop locations. It uses the eight-card starter deck and approximate simulator.
No reviewed real board dataset is present.

- 128-wide recurrent model, CUDA, seed 57.
- 64 scripted tactical lessons spanning all eight existing curriculum scenarios.
- 2,000 tactical imitation updates, then up to **150 iterations x 16 games =
  2,400 reinforcement-learning games**, collected in batches of eight.
- PPO with genuine terminal simulated outcome rewards, a frozen-opponent league,
  curriculum scenes, and noisy observations/timing. No fabricated expert labels.
- 180-second regulation plus up to 120 seconds overtime.
- 40 clean and 40 noisy fixed validation games per check, every ten iterations.
- Validation prioritizes strong scripted opponents, then overall score.
  Worst clean/noisy tower-HP margin breaks outcome ties.
- Plateau stopping: six unsuccessful validation checks, no earlier than
  iteration 80. Best weights are saved during training, not just at the end.
- Separate seed ranges for final clean/noisy test matches, after selection freezes.

Reports include simulated win/draw/loss counts, win rate separately from
draw-adjusted score, per-opponent outcomes, descriptive confidence intervals,
tower damage dealt/taken, tower-HP margin, time at the elixir cap, elixir spent,
illegal proposals, and discounted-return prediction error.

Defense diagnostics count actionable observed threats, waits during those
opportunities, and target-compatible deployments within six tiles. Proximity
and targeting capability are **not** proof that a threat was successfully defended.
Diagnostic values are not arbitrarily added to the reward function.

The starting-policy comparison is untrained versus trained within this run.
It does not establish superiority over the existing live replay-plus-tactics model.

## Visible Training

Each trainer runs attached to a normal interactive PowerShell window, with
unbuffered output. It is not launched as a hidden IDE background job. Progress
appears every 100 replay steps, every simulated game, during warmup, and at
validation checks. Ctrl+C stops that trainer; saved best weights are retained.
An interrupted board run is not loadable for live use as though it had completed.

```powershell
.\start-position-training.ps1 -Track replay
.\start-position-training.ps1 -Track board
```

Run those in separate windows. Reports default to `POSITION_REPLAY_RESULTS.json`
and `POSITION_BOARD_RESULTS.json` in the project root. Existing reports are never
overwritten by a new campaign; use `-Report <new-path.json>` for another experiment.
Each report records configuration, source checksums, current progress and
completed results. A `status: running` report is not a completed strength result.

Checkpoints and complete validation histories are under:

- `workspace/multideck/runs/<run-id>/`
- `workspace/competitive-runs/<run-id>/`

## Verification

Regression coverage checks residual initialization, positional sensitivity,
learning different target tiles for different positions, padding and missing
position masks, future-event rejection, checkpoint round trips, old checkpoint
compatibility, finite gradients, CPU/CUDA agreement, metric denominators,
early stopping, interruption retention and selection before test evaluation.

On the actual saved Ultimate Champion checkpoint, adding the adapter gave maximum
output difference **0.0** on a 512-row CUDA batch. A short in-memory optimizer check
had finite gradients and approximately **7.38 ms/update**, with about **730 MiB**
peak tensor allocation. It did not modify the parent checkpoint. This excludes
data loading, validation, saving and contention; it is not an end-to-end ETA.

The initial full regression run passed 1,042 tests and hit the known terminal
preview resize timing failure; that test passed on an isolated rerun.
The final full run, including the additional CUDA board-training test, passed
**1,044 tests in 42.40 seconds**.

## Launch Status

Both campaigns were launched into visible Windows Terminal windows at approximately
2026-12-08 08:13 UTC. Startup verification confirmed both Python trainers running,
the replay pilot advancing through optimizer steps and the board policy running
its initial evaluation games. This is a launch record, not a completion claim.
Read each JSON report's current `status` and `last_progress` for updated progress.

The live app remained on `all/all-bc-20261208-061342-5c4238/best.pt`.
Its checkpoint hash was rechecked and remained
`88150d769b1788e61194966ef86cad24838d2f7d3043fa15723d49f737f0b0e3`.
