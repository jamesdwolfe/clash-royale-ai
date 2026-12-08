# All-Deck Model: League-Aware Training

Completed December 8, 2026. New checkpoint:

`workspace/multideck/runs/all-bc-20261208-042434-95b0b6/best.pt`

The new model was selected on validation before test evaluation. Existing
checkpoints, live launchers, and active model selection were not changed.

## Can We Learn From Higher-Rated Winners?

Yes, using the available **league tiers** as a quality proxy. Exact numeric ratings
and individual leaderboard ranks were removed from these replays. A collection
labeled Ultimate Champion is not proof of either player's specific rating, and
winning a battle does not establish that every action was good.

The selected approach keeps the broad corpus and increases the imitation-loss
weight of stronger winning demonstrations. It does not restrict training to winners.

| Training Perspective | Loss Weight |
| --- | ---: |
| Known winner, Royal/Ultimate Champion or Grand Challenge 10-12 wins | 3.0 |
| Other known winner, including unknown league | 1.5 |
| Loser, draw, or unknown outcome | 1.0 |

Outcome and league metadata are never policy inputs. Both sides' preceding visible
actions remain in the history, regardless of who eventually won.

## Enough Data And Deck Coverage

The enriched dataset retains **458,881 battles and 115,521 deck combinations**
across all three existing splits. No original trajectory was dropped or relabeled.

| Training Subset | Player Trajectories | Distinct Deck Combinations |
| --- | ---: | ---: |
| Full retained training split | 733,874 | 99,732 |
| Known winners only, hypothetical filter | 366,531 | 51,969 |
| High-league winners only, hypothetical filter | 123,380 | 15,128 |

The high-league winners alone supply **4,188,672 recorded card plays** and
17,628,246 prepared decision rows in the training split. That is substantial
experience, but filtering to it would remove about **85% of training deck
combinations**. Weighting preserves those other decks instead.

The training split still has 366,937 distinct battle groups and 103,699,826
decision rows. Rows include constructed WAIT sampling points and are correlated
within a battle; they are not independent matches. Under the default loss weights,
the row-weight concentration diagnostic is equivalent to 84,737,218 uniformly
weighted rows, **81.7%** of the unweighted row count. This is not a generalization
guarantee or a measure of unique examples drawn during training.

| Split | Battles | High-League Winning Trajectories | High-League Winner Card Plays |
| --- | ---: | ---: | ---: |
| Train | 366,937 | 123,380 | 4,188,672 |
| Validation | 46,102 | 15,467 | 523,291 |
| Test | 45,842 | 15,534 | 528,575 |

All parent shard hashes, battle splits, and vocabulary entries are unchanged.
Every accepted November-15 battle was matched to its source using its battle-content
fingerprint. Older-source quality remains unknown, not assumed low.

Dataset: `workspace/multideck/datasets/all-quality-20261208-042333-9b0197/`

Its `manifest.json` records coverage and provenance; `lineage-audit.json` records
split and integrity verification.

## Training Improvements

- Warm-start from the existing broad behavior-cloning checkpoint.
- Bounded winner/league loss weights with no winner-only filtering.
- Random horizontal reflection of action targets and current/next visible histories.
- Cosine learning-rate decay, 200-update warmup, and a 10% learning-rate floor.
- An additional 0.25-weight card-choice loss to emphasize choosing the correct card.
- Validation-only checkpoint selection, including the unchanged parent at step zero.
  A candidate must improve quality-weighted balanced cross-entropy and keep broad
  validation loss within 2% of the parent.
- Broad, source-specific, and high-league-winner evaluation, with fixed sample hashes.

The architecture and input contract remain unchanged: 1,634,150 parameters,
189 vocabulary tokens (including three special tokens), and 16 preceding visible
events. This is an improved training recipe and new model weights, not a new
board-state reconstruction system.

## Completed Training

The RTX 4080 completed 20,000 additional BC updates at batch size 1,024, seed 42.
That is 20,480,000 sampled decisions with replacement, not 20 million unique rows.
All 180 training shards were visited. The best checkpoint was step 20,000;
fine-tuning took approximately 176 seconds.

The parent BC checkpoint had already received 20,000 updates. No additional
offline-RL stage was applied to this candidate. The old BC+CQL model was evaluated
as a separate baseline, not assumed to be better because it used RL.

Selection used 50,000 fixed validation decisions:

| Validation Loss, Lower Is Better | Old BC | Old BC+CQL | New Weighted BC |
| --- | ---: | ---: | ---: |
| Broad balanced cross-entropy | 3.1094 | 3.0804 | 3.0309 |
| Quality-weighted balanced cross-entropy | 3.1040 | 3.0767 | 3.0253 |
| High-league-winner balanced cross-entropy | 3.0894 | 3.0678 | 3.0117 |

## Held-Out Test Results

All three checkpoints used the **same 100,000-decision test sample**, drawn from
12,949,506 test rows, including 17,026 high-league-winner decisions and 4,097
recorded card plays in that cohort. The test sample was not used for model selection.
These numbers should not be compared directly to the earlier 50,000-row report.

| Test Metric | Old BC | Old BC+CQL | New Weighted BC |
| --- | ---: | ---: | ---: |
| Broad balanced cross-entropy, lower is better | 3.1349 | 3.1089 | 3.0580 |
| Quality-weighted balanced cross-entropy, lower is better | 3.1282 | 3.1022 | 3.0495 |
| Play precision | 38.39% | 41.83% | 40.25% |
| Play recall | 74.38% | 66.18% | 72.54% |
| Correct card on recorded plays | 28.99% | 26.46% | 29.94% |
| Tile error given correct card | 5.14 | 4.98 | 4.99 |
| Generic ability recall | 1.67% | 3.26% | 2.59% |
| Action-class macro F1 | 0.4250 | 0.4508 | 0.4413 |
| High-league-winner balanced cross-entropy | 3.1158 | 3.0912 | 3.0327 |
| High-league-winner correct card | 28.95% | 26.46% | 30.22% |
| High-league-winner tile error given correct card | 5.18 | 4.88 | 4.84 |

Broad replay loss improved **2.5% versus old BC** and **1.6% versus old BC+CQL**.
High-league-winner replay loss improved **2.7% versus old BC**. The result is not
better on every metric: old BC+CQL still has higher play precision, ability recall,
and macro F1; the new model has higher play recall and correct-card accuracy.
Ability prediction remains particularly weak.

This is a single-seed comparison without a matched ablation. Extra training,
augmentation, scheduling, card-choice loss, and winner weighting changed together;
the gains cannot be attributed to winner weighting alone.

Machine-readable comparison:
`workspace/multideck/reports/quality-comparison-20261208-042801-ffe9b5.json`

Test sample SHA-256:
`6f2137cc515abd89db15705418e3660033af255a80bded9d24241706b1d019f2`

## Verification And Use

- Full regression suite: **581 passed**.
- Checkpoint checksum, safe reload, finite weights, and changed weights versus
  the parent: passed.
- CPU/CUDA output parity and probability normalization: passed.
- Existing all-deck preview loader and starter-profile vocabulary: compatible.
- No live match was played or live checkpoint automatically activated.

Checkpoint SHA-256:
`1f46346602887ba6ac51cb84ebb79c974653d5a98de0ae536845edc32f3e7a46`

To explicitly select it in the existing terminal:

```text
model all/all-bc-20261208-042434-95b0b6/best.pt
```

Pause/disarm any existing automatic-play session before changing models. The
saved launchers remain pointed at the previous starter-focused checkpoint.

Reproduction commands:

```powershell
python -B -m royale.multideck_quality --parent multideck-20261207-221002-bc0ac4
python -B -m royale.multideck train --dataset all-quality-20261208-042333-9b0197 --algorithm bc --initialize all-bc-20261207-221926-615c40/best.pt --allow-parent-initialize --quality-weighting --mirror-probability 0.5 --lr-schedule cosine --learning-rate 0.0001 --card-loss-weight 0.25 --steps 20000 --batch-size 1024 --evaluation-rows 50000 --evaluate-every 2000 --validation-only
python -B -m royale.multideck evaluate all-bc-20261208-042434-95b0b6/best.pt --limit 100000
```

The first command creates a new dataset ID; use that printed ID when reproducing
preparation rather than using the already-prepared dataset above. Training likewise
creates a new run ID and never overwrites the saved candidate.

## Remaining Limitations

Replay action imitation is not a measured win rate. Hand, elixir, live units, and
current tower HP are still absent from the training observations. Generic ability
labels do not identify a fully executable ability source. Deck coverage does not
guarantee equally good performance on every deck or every card form.

The next useful improvements are verified visible-state demonstrations (especially
hand, elixir, and board state), longer causal sequence memory, multiple training
seeds, and patch/time-separated holdouts when dated source data becomes available.
The approximate starter-deck simulator cannot validate all-deck competitive strength.

The source permissions acknowledged for the existing local research corpus remain
unchanged. This work does not establish redistribution or commercial-use rights.
