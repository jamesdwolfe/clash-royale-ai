# Ultimate Champion Winner-Only Model

Completed on 2026-12-08 (UTC). A separate behavior-cloning policy was trained
exclusively on winning perspectives from Ultimate Champion-labeled matches.
No broad-corpus model initialized these weights. Existing live settings and
checkpoints were preserved. Additional training improved held-out imitation;
the latest model has 140,000 total training steps.

## Saved Model

- Selected checkpoint: `workspace/multideck/runs/all-bc-20261208-054224-16d7ca/best.pt`
- Integrity sidecar: `best.sha256.json` in the same directory.
- Previous winner-only checkpoint, preserved: `all-bc-20261208-053513-0fe8f1/best.pt`
- Initial winner-only run: `all-bc-20261208-053022-862428/best.pt`
- Dataset: `workspace/multideck/datasets/ultimate-winners-20261208-052933-9282ac/`
- Latest comparison: [ULTIMATE_CHAMPION_CONTINUATION_RESULTS.json](ULTIMATE_CHAMPION_CONTINUATION_RESULTS.json)
- Original results, preserved: [ULTIMATE_CHAMPION_RESULTS.json](ULTIMATE_CHAMPION_RESULTS.json)
- SHA-256: `5d0fd0ede821295b070723dd9ce1d85181e3f1d4a454da9a471bea7750d4f5f5`

The selected checkpoint is a research artifact, not an automatically activated
live model. Training on these matches does not establish Ultimate Champion
playing strength.

## Data

Source: `A1A2CV3/IL_Replay_1115`, pinned revision
`90273c9116825a50c9f4bea0b643368cb77bff56`. All 68 source files passed checksum
verification. The recorded local-research acknowledgement remains in effect;
underlying replay rights are unresolved, and redistribution rights are not implied.

The league label must be exactly Ultimate Champion (tier 3), and the selected
actor must have a known win. Royal Champion, Grand Challenge, other sources,
draws, unknown outcomes and losing targets are excluded. The opponent's earlier
public actions remain observation context. League and outcome never enter
policy observations.

| Split | Winning Games | Decision Rows | Recorded Card Plays |
| --- | ---: | ---: | ---: |
| Training | 94,554 | 13,572,953 | 3,241,528 |
| Validation | 11,918 | 1,707,491 | 407,175 |
| Test | 11,949 | 1,720,023 | 411,806 |
| Total | 118,421 | 17,000,467 | 4,060,509 |

The subset contains 11,565 distinct winning decks. All 186 card identities have
recorded training plays, but support is uneven: the base Barbarian Hut has only
53 examples, while Skeletons has 136,783. Variants are separate identities;
coverage is not equivalent to reliable proficiency.

Of 458,881 parent battles, 304,115 came from other sources, 36,323 had other or
unknown leagues, and 22 Ultimate Champion-labeled battles were draws. There were
no unknown results among the remaining Ultimate Champion cohort.

All 77 subset files were audited: winning-side labels, exact tier, source,
transition boundaries, counts and game separation passed. Parent shard,
quality-sidecar and split hashes were checked. Complete games inherit their
original split; there are no duplicate or overlapping battles across splits.

## Training

- GPU: NVIDIA GeForce RTX 4080.
- Architecture: existing deck-conditioned event-history policy, hidden width 256.
- First stage: random initialization, seed 42, 30,000 steps, learning rate 0.0003.
- Second stage: initialized only from the first winner-only checkpoint, seed 43,
  20,000 steps, learning rate 0.0001. This resets the optimizer for fine-tuning.
- Third stage: initialized only from the second winner-only checkpoint, seed 44,
  90,000 additional steps, learning rate 0.00005. The optimizer is reset for this
  fine-tuning stage too. A 100,000-step cap was configured but not reached.
- All stages: batch size 1,024, 50% horizontal reflection, cosine learning-rate
  decay, 200-step warmup, additional card-choice loss weight 0.25.
- Training samples 50% WAIT and 50% recorded actions within shards.
- Total: 140,000 optimizer steps, 143,360,000 sampled decisions, approximately
  20 minutes 8 seconds of recorded training time. The third stage took about
  12 minutes 41 seconds. Samples repeat; they are not distinct decisions.
- All stages visited all 61 training shards. No simulator or offline-RL stage
  was used.

Checkpoints were selected by balanced cross-entropy on the same fixed 50,000
validation decisions. The first two stages evaluated every 2,000 steps;
the third evaluated every 2,500 steps. Validation loss improved from
**3.062595** before continuation to **2.991073**, a **2.34% decrease**.

The third stage used four-check patience and a cumulative absolute loss
improvement threshold of 0.003. Its final 10,000 steps improved the loss by only
0.001922, so it stopped automatically with `stop_reason=validation_plateau`.
Smaller improvements still saved the best checkpoint: step 90,000 was retained.
This is a predefined diminishing-gain threshold, not proof that further training
under another schedule could never help. No test metric controlled stopping.

## Held-Out Results

Only after continuation and checkpoint selection finished was the latest model
evaluated on the same 100,000 test decisions used in the original report,
sampled from 1,720,023 available test rows. Sampling seed: 9137. Sample hashes
were checked to be identical across the new model and both previous reports.
This remains held out from weight updates, but is a reused benchmark, not a
new untouched test set. No training or tuning followed this evaluation.

Baseline: `all-bc-20261208-042434-95b0b6/best.pt`. It has a different training
history; this is a checkpoint comparison, not a matched-budget experiment.

| Metric | Previous Winner-Only | Extended Winner-Only | Existing Broad |
| --- | ---: | ---: | ---: |
| Balanced cross-entropy, lower is better | 3.078145 | 3.009573 | 3.051383 |
| Correct card on recorded plays | 29.08% | 31.39% | 29.70% |
| Play recall | 72.45% | 73.95% | 73.14% |
| Play precision | 40.43% | 40.84% | 40.68% |
| Mean tile error when the card is correct | 5.219 | 4.952 | 5.070 |
| Generic ability recall | 1.98% | 3.27% | 1.64% |
| Exact recorded-action accuracy | 50.92% | 51.00% | 51.03% |

**Conclusion:** longer winner-only training helped. Held-out imitation loss is
**2.23% lower** than the previous winner-only model and **1.37% lower** than the
existing broad model. Correct-card predictions improved by **2.32 percentage
points** over the previous winner-only model. The new checkpoint is saved, but
was not substituted for the live model; replay metrics do not establish a live
gameplay advantage.

Exact accuracy is dominated by WAIT: an always-WAIT baseline scores 74.85%
while never playing a card. Neither that number nor the policy's action-matching
scores are win rates. Ability prediction remains weak.

## Boundaries And Verification

These are battle-collection league labels, not verified individual player
ratings. Exact match dates, current-patch generalization and player-disjoint
generalization are not established. A winning match can still contain poor
individual decisions.

Inputs contain the own deck and levels, clock, and 16 strictly earlier public
action events. Actual hands, elixir, board units and tower HP are missing; no
such ground truth was invented. This is an imitation policy, not a calibrated
win-probability model. No live matches or live win-rate evaluation were performed.

The continuation's complete test suite passed: **990 tests**, including
**45 targeted training tests**. Tests cover stopping at a plateau, cumulative
small gains, preserving the best checkpoint and the unchanged initialization,
disabled stopping, invalid settings, and nonfinite validation losses.
The final checkpoint passed integrity verification, CPU reload, finite
normalized output checks, CPU/CUDA inference parity, and winner-only
initialization-lineage checks. The previous checkpoint's hash is unchanged.

Preparation and reproduction commands are documented in
[ALL_DECK_TRAINING.md](ALL_DECK_TRAINING.md#ultimate-champion-winners-only).

To reevaluate the saved candidate:

```powershell
python -B -m royale.multideck evaluate all-bc-20261208-054224-16d7ca/best.pt --limit 100000
```
