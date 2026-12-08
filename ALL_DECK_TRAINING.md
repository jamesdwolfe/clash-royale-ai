# All-Deck Replay Research

This pipeline is separate from the existing Hog 2.6 model and live controller.
It does not automatically promote or deploy a trained checkpoint.

## Sources and Consent

- `Cochon123/clash-royale-replays`: pinned November 1 snapshot, including 64,275 raw files.
- `VanguardX101/IL_Replay`: pinned replay and action Parquet tables.
- `A1A2CV3/IL_Replay_1115`: pinned replay and action Parquet tables.

The operator explicitly approved local research with the two IL collections despite
unresolved underlying replay-content permissions. This is recorded in source manifests;
it is not a determination that commercial use or redistribution is authorized.
All downloads are pinned and checked against upstream SHA-256 values. Partial transfers
resume in bounded ranges. The snapshot is read without extracting arbitrary archive paths.
The IL action tables are retained for audit, not counted again as independent experience.

## Commands

Run from the project directory with the existing CUDA-enabled Python:

```powershell
python -B -m royale.multideck download --acknowledge-research
python -B -m royale.multideck prepare
python -B -m royale.multideck train --dataset <printed-dataset-id> --steps 10000 --rl-steps 5000
python -B -m royale.multideck evaluate <all-deck-run-id>/best.pt
```

Downloads: `workspace/replay-corpus/<source>/`

Prepared data: `workspace/multideck/datasets/<dataset-id>/`

Checkpoints and metrics: `workspace/multideck/runs/<run-id>/`

Comparison reports: `workspace/multideck/reports/`

The training command runs BC, initializes BC+CQL from its best validation checkpoint,
chooses a candidate using validation only, then evaluates both on the same fixed test
sample. `--algorithm bc` or `--algorithm bc_cql` runs only that stage. `--initialize`
loads a compatible all-deck model for a new fine-tuning run; it is not exact optimizer
resume. Existing specialist checkpoints cannot initialize this architecture.

## League-Aware Improvement

The November-15 source records collection league tiers, not exact player ratings.
It contains Ultimate/Royal/Grand Champion battles and Grand Challenge winners'
10th-12th wins. This is a battle-quality proxy, not a numeric rating for either player.
The older sources remain explicitly unknown quality.

Enrich an existing broad corpus without rebuilding or filtering its trajectories:

```powershell
python -B -m royale.multideck_quality --parent multideck-20261207-221002-bc0ac4
python -B -m royale.multideck train --dataset <quality-dataset-id> --algorithm bc --initialize all-bc-20261207-221926-615c40/best.pt --allow-parent-initialize --quality-weighting --mirror-probability 0.5 --lr-schedule cosine --learning-rate 0.0001 --card-loss-weight 0.25 --steps 20000 --batch-size 1024 --evaluation-rows 50000 --evaluate-every 2000 --validation-only
python -B -m royale.multideck evaluate <new-run-id>/best.pt --limit 100000
python -B -m royale.multideck evaluate all-bc-20261207-221926-615c40/best.pt --dataset <quality-dataset-id> --limit 100000
```

- All original rows, deck combinations, and battle-separated splits are retained.
  Shards are immutable hard links (copies on unsupported filesystems); checksummed
  sidecars supply the recovered battle-level quality label.
- The imitation loss uses weight 3 for a known winner from Royal/Ultimate Champion
  or Grand Challenge 10-12 wins, 1.5 for another known winner, and 1 for every other
  perspective. Unknown results are not silently called wins or losses.
- These weights are applied to loss, not to model observations or winner-only
  resampling. Opposing plays remain in the strictly causal visible history.
- The coverage report includes retained battle/perspective/row/deck counts, counts
  for a hypothetical winner-only subset, and effective row sample size under the
  default weights. The latter measures weight concentration, not independent data.
- Optional horizontal reflection changes both visible histories and action tiles.
  WAIT, abilities, deck slots and padded events retain their meaning.
- Optional cosine learning-rate decay includes a warmup and a 10% learning-rate
  floor. Additional card-choice loss can emphasize the correct deck slot.
- Quality-aware runs select by quality-weighted balanced validation cross-entropy.
  A fine-tuning run first evaluates and saves the unmodified parent at step zero;
  candidate checkpoints must also stay within 2% of its broad validation loss.
- Reports retain unweighted broad metrics and separate high-league-winner metrics.
  `--validation-only` avoids inspecting test data during candidate tuning. Compare
  the final selected model and baselines on the same fixed test sample.

This improves the training objective and coverage accounting; it does not establish
that winners made only good decisions or that the learned policy wins live games.
No checkpoint is automatically activated for live play.

## Ultimate Champion Winners Only

Create a separate strict subset from the league-enriched corpus:

```powershell
python -B -m royale.ultimate_winners --parent all-quality-20261208-042333-9b0197
python -B -m royale.multideck train --dataset <winner-dataset-id> --algorithm bc --steps 30000 --batch-size 1024 --mirror-probability 0.5 --lr-schedule cosine --card-loss-weight 0.25 --evaluation-rows 50000 --evaluate-every 2000 --validation-only
python -B -m royale.multideck evaluate <new-run-id>/best.pt --limit 100000
```

This trains from random initialization, without broad-corpus pretraining. Only
the known winning perspective of an exact Ultimate Champion (`quality_tier == 3`)
match from the November-15 collection is retained. Royal Champion, Grand
Challenge, other sources, draws, unknown outcomes and losing targets are excluded.
Both sides' earlier public events remain available as context. WAIT decisions
are retained, so training does not mean playing a card at every step.

The subset inherits whole-game train/validation/test assignments and original
vocabulary IDs. Preparation verifies parent shards, quality sidecars and split
hashes, rejects duplicate or overlapping battles, and remaps complete winner
trajectories without changing observations or targets. `manifest.json` records
the exact cohort, counts and exclusions; `lineage-audit.json` records the checks.
Runs and checkpoints also carry `dataset_selection` metadata.

Validation selects by balanced imitation cross-entropy; test data is evaluated
only after selection. Winner-only outcomes do not support a meaningful
win-probability estimator, so the recommended run uses BC, not offline RL.
These are collection-league labels, not verified individual ratings. Replay
imitation accuracy is not a live win rate or proof of Ultimate Champion playing
strength. Existing live settings are not changed.

An additional winner-only pass can use `--initialize <winner-run-id>/best.pt`
with the same dataset and a smaller learning rate. This starts a new fine-tuning
run, not an exact optimizer resume. Do not initialize from a broad-corpus model
when the requirement is exclusively winner-trained weights. Keep
`--validation-only` until all training and checkpoint selection are finished.

For longer runs, enable validation-based stopping:

```powershell
python -B -m royale.multideck train --dataset <winner-dataset-id> --algorithm bc --initialize <winner-run-id>/best.pt --steps 100000 --batch-size 1024 --learning-rate 0.00005 --lr-schedule cosine --mirror-probability 0.5 --card-loss-weight 0.25 --evaluation-rows 50000 --evaluate-every 2500 --early-stopping-patience 4 --early-stopping-min-delta 0.003 --validation-only
```

`--steps` is an upper bound. Patience counts validation checks, not optimizer
steps; zero disables early stopping for existing workflows. A cumulative
absolute loss decrease greater than `min_delta` resets patience. Smaller
improvements still update `best.pt`, so a useful checkpoint is not discarded
merely because the run stops. Initialization is evaluated and saved at step zero,
protecting the previous model if every later checkpoint is worse. The run records
actual steps, the plateau counter and `stop_reason` (`validation_plateau` or
`step_limit`). Nonfinite validation losses fail rather than masquerading as a
plateau. Early stopping does not inspect the test split.

## Capacity And Stabilization

Additional opt-in controls preserve existing checkpoint behavior by default:

- `--hidden 512 --allow-model-widening` expands a compatible smaller checkpoint
  by duplicating hidden units and dividing their outgoing weights. LayerNorm
  statistics and policy/Q predictions are preserved within floating-point
  tolerance. Bounded, zero-sum outgoing noise (`--widening-noise 0.001`) lets the
  duplicated units learn different features. Shrinking or implicit resizing is
  rejected; the parent's checkpoint is never modified.
- `--ema-decay 0.999` maintains an exponential moving average of training
  parameters. Raw and averaged weights are compared on the same validation
  sample; either can win. `best.pt` contains the selected weights, not merely a
  score computed on a different network. There is no inference-time ensemble
  cost. EMA selection is BC-only.
- `--tile-smoothing 0.05` assigns 5% of a placement target's training mass to
  valid adjacent arena tiles of the same card. It does not smooth across cards,
  WAIT or ability labels, wrap rows, change recorded data, or invent legal
  deployment masks. This is a quantization regularizer, not new demonstrations.
  Validation and test still use the original exact labels.

`latest.pt` retains raw model weights, raw optimizer state, and EMA state when
enabled. A best checkpoint marked `weights=ema` contains averaged inference
weights, while its optimizer belongs to the raw model (`optimizer_model=raw`).
Use `--initialize` for fine-tuning; exact optimizer resume is not implemented.
Capacity transfers and selected weight types are recorded in run/checkpoint
metadata. Both widths load through the existing research inference interface.

A repeatable experiment runner compares a 256-wide continuation, a 512-wide
continuation, and a 512-wide EMA/smoothing recipe for equal pilot steps with
identical data and augmentation seeds. These are matched-step comparisons,
not matched wall time or compute. EMA and smoothing are a combined recipe;
this comparison does not isolate their individual contributions.

```powershell
python -B -m royale.winner_experiments --dataset <winner-dataset-id> --initialize <256-wide-winner-run>/best.pt --pilot-steps 10000 --steps 200000 --output <new-report.json>
```

The protocol is written before pilots start. Validation chooses which recipe
receives the long continuation, with five-check patience and a 0.002 cumulative
loss-improvement threshold. Only after all selection is frozen are the parent,
pilots and long-run checkpoint scored on the same test sample. Prior benchmark
reuse is labeled explicitly. Existing report files are not overwritten, and
neither launchers nor the live controller are changed by this command.

## Representation and Quality Boundaries

An opt-in `--spatial-placement` adapter and a longer, validation-selected
continuation campaign are documented in [Position Training](POSITION_TRAINING.md).
The adapter uses deployment footprints, not reconstructed current troop positions.
Evaluation now also reports conditional placement errors, card top-three recall,
PLAY Brier score, and recent-opponent-deployment cohorts.

- All supported eight-card decks are accepted, including deck-level evolution/Hero variants.
- Input: own deck and recorded levels, match clock, and the last 16 strictly earlier visible
  action events. Opponent full decks, future actions, outcomes, and final tower HP are not inputs.
- Output: WAIT, generic ability activation, or own deck slot plus an 18-by-32 deployment tile.
  A slot means a canonical deck entry, not a currently visible hand position.
- Unidentified ability sources remain unidentified. The generic ability output is a research
  label, not a complete executable command for decks with multiple possible ability sources.
- Cochon replay statistics do not reliably expose deck variants or levels. These remain unknown.
- Initial hands, elixir, units, current HP, and evolution-at-play state are not reconstructed.
  No legal-action mask or simulator-state fidelity is fabricated.
- Native coordinates are checked against source conversion metadata. Visible-frame validation
  and live-control integration remain separate work.
- Equal crowns without an explicit result are not treated as a draw. Those battles contribute
  BC examples but not TD loss or value-based imitation weighting.
- Terminal reward uses the last observed transition as a truncated outcome proxy; it does not
  claim to observe the exact match-ending engine state.

## Splits, Sampling, and Interpretation

Battle-content fingerprints include both base decks and the entire 20-Hz action sequence,
canonicalized across player perspectives. Release-local IDs, card-form annotations, and
coordinate-parser differences cannot split the same fingerprint across train and test.
This conservative deduplication may discard distinct metadata variants of one action sequence.
Priority is November 15 IL, then Vanguard, then Cochon.

Splits are deterministic 80/10/10 hash buckets at battle level, not individual decisions.
Exact battle dates are unavailable, so these are not chronological or current-patch holdouts.
Data collection dates and snapshot dates are not used as invented battle timestamps.

Decisions use a two-second grid plus exact observed own-action times. Training samples
50% WAIT and 50% recorded actions within shards; shards are visited cyclically with
approximately row-proportional effort. Finite training runs sample the corpus and do not
necessarily see every row. Run manifests report sampled decisions and visited shards.

Validation and test use independently seeded, fixed row-proportional samples across their
shards. Reports identify evaluated rows versus split population and include sample hashes.
Evaluation preserves this prepared timing distribution, not natural gameplay frequency.
It measures action imitation, not win rate. A better replay metric is not proof of stronger
gameplay, and the offline-RL candidate is not presumed better than the BC baseline.

## Tests

```powershell
python -B -m pytest
```

Tests cover coordinate inversion, variant-to-deck mapping, cross-source deduplication,
battle-level split isolation, causal histories, terminal rewards, unknown outcomes,
research acknowledgement, download resume/hash verification, CPU BC/CQL checkpoints,
league metadata integrity, full-corpus retention, winner perspective, absence of
outcome/league input leakage, reflection consistency, and parent comparison.
