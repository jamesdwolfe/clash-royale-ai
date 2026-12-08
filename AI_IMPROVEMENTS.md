# AI Decision And Training Improvements

## Scope

This update fixes reproducible policy limitations and adds more realistic,
reproducible offline training. It does not certify live strength, manufacture
expert demonstrations, or automatically replace the current live checkpoint.
The live replay model and the competitive board model remain separate paths.

**Outcome:** 990 regression tests passed, six full-length CUDA training runs
completed, and 480 tactical-ablation matches were evaluated. The structural
card-choice fix is verified, but these experiments did **not** establish an
overall win-rate improvement. Experimental neural weights were not promoted,
and the broader allocated-defense heuristic is not the live default.

## Implemented

### State-Dependent Card Selection

The new default competitive model is `competitive-board-v4`. Its card-choice
head is a nonlinear network over recurrent state and card embeddings.

The previous single linear layer produced
`score(card) = state_term + card_term`. Since `state_term` was shared by all
cards, it cancelled during card softmax. The v3 model could adjust WAIT/PLAY
and placement but could not change conditional card preference for the same
legal hand in response to a different board.

Regression coverage now checks state sensitivity, gradients into the board
encoder, and learning different counters for two boards with identical hands.
The controlled two-example learning test is a representational check, not a
generalization or win-rate benchmark.

Existing v2 and v3 checkpoints retain their original architectures. They are
not silently migrated. Fine-tuning requires matching architecture, seed, and
demonstration lineage. Use `--architecture competitive-board-v3` only for an
explicit old-architecture run or compatible v3 fine-tuning.

### Target-Compatible Defensive Coverage

The live tactical helper no longer treats any three nearby friendly troops
as a sufficient defense. It checks air-targeting capability, ignores known
building-only attackers and passive buildings, and excludes visibly near-dead
defenders. Its default `defense_strategy: "capability"` preserves the established
count/spending threshold when defender HP is unknown.

Regression scenarios cover ground-only defenders near air attackers, wounded
anti-air defenders, unknown identities, and double-counting across threats.
Fractional health/confidence weighting and assigning each defender to only one
threat remain available under `defense_strategy: "allocated"`, but are not the
live default: that broader heuristic did worse in the development comparison.
Both are heuristics, not verified damage, tanking, or targeting forecasts.
Existing spell targeting and action legality checks are preserved.

### Multi-Episode Recurrent PPO

Rollouts are collected with unchanged policy weights within each configured
batch. Advantages are normalized across the batch, preserving differences
between winning and losing games. Gradients accumulate across trajectories
before an optimizer step. This is multi-episode gradient accumulation, not
parallel environment simulation.

Recurrent memory resets between games, is recomputed each PPO epoch, and is
detached at 32-step truncated-backpropagation boundaries. Batch-wide imitation
balancing no longer depends on the WAIT/PLAY mix of individual chunks. Illegal
actions and mixed recorded/unrecorded behavior batches are rejected before
optimizer updates. KL stopping and gradient clipping remain enabled.

### Training Observation And Timing Gaps

Seeded noisy rollouts now include:

- Missing hand and elixir readings that permit only WAIT.
- Missing tower HP, persistently unavailable tower maxima, and next-card gaps.
- Dropped or delayed public opponent deployment events with uncertain labels.
- Public-event belief reconstruction, including estimated visible-track events.
- Existing entity noise, observation drops, and decision-timing jitter.
- A configurable post-play lockout for both players.

`--confirmation-delay 2.25` is the default synthetic lockout, informed by a
small saved live timing sample. It does not shorten real confirmation or weaken
any input gate. Set it explicitly for the deployment being modeled; zero is a
useful ablation. Observation-noise distributions are research assumptions, not
a fitted or certified perception error model.

### Broader Tactical Curriculum

Eight seeded scenes cover opening, ground defense, air defense, counterpush,
air attackers near ground-only defenders, split-lane pressure, wounded defenders
at low-health towers, and spell finishing.

Scene lane, positions, unit health, and available resources vary reproducibly.
Spell finishing uses known synthetic simulator damage only; it does not write
unverified live damage calibration into any profile. Set `--warmup-games` to at
least eight to include every scene.

The matched neural experiment uses the `allocated` synthetic teacher/opponent
for both architectures. This behavior is now explicit in
`--tactical-defense allocated`; it is independent of the narrower live-profile default.

### Stronger Evaluation

Validation selection prioritizes performance against balanced, pressure, and
tactical opponents before overall scores that include random and frozen-initial
opponents. Clean and noisy conditions both participate in selection.

Reports now include strong-opponent scores, worst-opponent scores, per-opponent
outcomes and Wilson intervals, forced-WAIT fraction, and corrected elixir-cap
exposure measured at simulator tick resolution.

Paired bootstrap intervals preserve opponent strata. They are omitted unless
each opponent has at least two starting-seed pairs. Twenty evaluation games
meets this software minimum, but is still far too small for a strong claim.
`--evaluate-every` reduces validation overhead for larger training runs; the
final iteration is always evaluated.

The multi-seed comparison tool retains every run, writes incremental results,
refuses to overwrite an existing report, and never chooses a seed from its test
score. Strong scripted opponents are shared across architectures; their
frozen-initial opponents necessarily differ. Evaluation seed schedules overlap
across training seeds, so pooled game counts must not be interpreted as that
many independent starting states.

## Commands

New v4 research training:

```powershell
python -B -m royale --json train-competitive --device cuda:0 --iterations 100 --games-per-iteration 16 --rollout-batch-size 8 --evaluation-games 100 --evaluate-every 5 --warmup-games 32 --warmup-steps 200
```

This longer command is a suggested experiment, not a completed strength result.
Training and selecting a checkpoint do not authorize gameplay.

Matched-budget architecture comparison:

```powershell
python -B -m royale.competitive_experiments --device cuda:0 --seeds 42 43 44 --iterations 4 --games-per-iteration 8 --evaluation-games 20 --evaluate-every 2 --warmup-games 8 --warmup-steps 80
```

Additional controls:
`--hud-dropout`, `--event-dropout`, `--event-delay`, `--confirmation-delay`,
`--rollout-batch-size`, `--evaluate-every`, `--architecture`, and `--tactical-defense`.
Existing PPO, curriculum, mirroring, frame-drop, and timing controls remain.

Separate tactical coverage comparison:

```powershell
python -B -m royale.tactical_benchmark --games 160 --seed 8000000 --defense capability
```

## Verification

Final full-suite command: `python -B -m pytest -ra`.
Result: **990 passed in 56.38 seconds**. This includes all tests in the shared
workspace, not just this update's **35 new targeted tests**. CPU/CUDA output
parity, finite CUDA PPO updates, old-checkpoint loading, counterfactual card
learning, tactical coverage, recurrent resets, dropout, lockouts, and comparison
reporting are covered.

The unchanged live replay checkpoint was also tested offline on **73 saved
observations** from three historical starter-deck sessions. Every proposed
action was legal and every candidate score finite; zero gameplay inputs were
sent. This used documented historical deck/levels, recorded processing age,
an assumed 0.12-second input delay, and unknown tower maxima. It replays saved
predictions, not reviewed perception labels or new game outcomes.
Details and input checksums: `AI_REPLAY_CHECK.json`.

The comparison uses 180-second regulation plus up to 120 seconds overtime.
Each architecture receives 32 RL episodes and eight synthetic warmup episodes
with 80 imitation updates per seed. Test seeds never select checkpoints.
Machine-readable results: `AI_IMPROVEMENT_COMPARISON.json`.

### Neural Outcome Checks

All six CUDA runs completed, totaling approximately 30.6 minutes of measured
training/evaluation time. Both architectures used the new batching, observation
noise, curriculum, selection, and timing recipe; this comparison isolates the
architecture option, not all changes versus the historical implementation.

Each condition below contains 60 test games across training seeds 42, 43, and
44. Score counts a draw as half a win and must not be called win rate.

| Architecture | Clean Wins/Draws/Losses | Clean Score | Noisy Wins/Draws/Losses | Noisy Score |
| --- | --- | --- | --- | --- |
| v3 linear card head | 21 / 0 / 39 | 35.0% | 21 / 0 / 39 | 35.0% |
| v4 state-dependent card head | 19 / 4 / 37 | 35.0% | 17 / 4 / 39 | 31.7% |

Neither model won a clean test match against the stronger scripted opponents.
V3 won one such noisy match; v4 won none. All v4 seeds selected their post-warmup
checkpoint (step zero), so these 32-episode RL runs did not improve their
validation selection score. No seed or checkpoint was selected from test results.
The corrected head is more expressive, but this small training recipe did not
convert that ability into stronger play.

Every one of the six selected checkpoints passed checksum-verified reload,
finite-weight checks, normalized return-distribution checks, and legal inactive
research inference. Evidence: `AI_CHECKPOINT_CHECK.json`.
Checkpoints remain in `%TEMP%\cr-oracle-v4-comparison-20261208\competitive-runs`;
no experimental run was copied into or selected by the live workspace.

### Tactical Outcome Checks

Each comparison uses identical initial seeds, sides, scenarios, opponents, and
2.25-second post-action lockout for both policies. The neural prior is zero.
Four scenario types include ordinary openings and synthetic mid-battle starts;
these are not live-match win rates.

| Coverage | Development Wins/Draws/Losses | Held-Out Wins/Draws/Losses |
| --- | --- | --- |
| Original nearby-unit count | 22 / 0 / 18 | 92 / 0 / 68 |
| Experimental allocated coverage | 20 / 0 / 20 | Not evaluated for promotion |
| Default capability coverage | 22 / 0 / 18 | 89 / 1 / 70 |

The 160-game-per-policy holdout uses distinct starting seeds, fixed after the
development comparison. The default does not establish an overall win-rate
gain; no further parameter tuning was performed against this holdout.
Correcting a specific decision failure is not proof of better whole-game play.

Evidence is retained in `AI_DEFENSE_COMPARISON.json` (allocated development),
`AI_DEFENSE_VALIDATION.json` (capability development), and
`AI_DEFENSE_HELDOUT.json` (capability holdout).

## Remaining Limits

The simulator still has approximate combat statistics and a starter-deck
mirror-match action space. No patch-certified combat data or reviewed expert
board corpus was available to replace those assumptions. The broad replay
model still lacks battlefield training inputs.

Existing live confirmation/deck-detection/spell-targeting changes in the shared
workspace were preserved. This update does not claim those separate changes
as new work or establish a before/after live latency improvement.

The live launchers remain unchanged. No automated matches, emulator gestures,
or real-opponent evaluation were run for this update.
