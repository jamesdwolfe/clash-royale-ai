# Longer Winner-Only Training And Capacity Upgrades

Completed 2026-12-08 (UTC). A separate, wider candidate improved held-out replay
imitation over the previous 140,000-step winner-only model. The candidate's
training lineage now contains **350,000 optimizer steps**. No launcher, profile,
or live model selection was changed by this experiment.

## Saved Candidate

- Checkpoint: `workspace/multideck/runs/all-bc-20261208-061342-5c4238/best.pt`
- Integrity sidecar: `best.sha256.json` in the same directory.
- SHA-256: `88150d769b1788e61194966ef86cad24838d2f7d3043fa15723d49f737f0b0e3`
- Previous checkpoint, preserved: `all-bc-20261208-054224-16d7ca/best.pt`
- Dataset: `ultimate-winners-20261208-052933-9282ac`
- Protocol, configurations and results: [experiment JSON](ULTIMATE_CHAMPION_UPGRADE_RESULTS.json)
- Additional evaluation and verification: [audit JSON](ULTIMATE_CHAMPION_UPGRADE_AUDIT.json)

The source cohort is unchanged: 94,554 winning training games, 11,918 validation
games, and 11,949 test games from Ultimate Champion-labeled matches. Only winning
perspectives supply targets; prior opponent actions remain public context.
No broad-corpus weights, simulator data, synthetic victories or invented board
states were added.

## Changes Tested

1. **More model capacity.** Hidden width increased from 256 to 512, expanding
   total parameters from 1,634,150 to 3,305,830. Hidden units were replicated and
   outgoing weights divided to preserve the trained policy. Small zero-sum
   outgoing perturbations let replicas learn different features. The actual
   parent passed a CUDA prediction-preservation check before training; maximum
   log-probability difference was approximately 0.0000153.
2. **Averaged weights.** Optional exponential moving averaging with decay 0.999
   was evaluated against raw weights on validation. Saved best checkpoints
   contain the actual selected weights.
3. **Local placement smoothing.** An optional 5% training-only target mass was
   assigned to neighboring tiles of the same card. WAIT, ability targets, card
   identity and exact validation/test labels were unchanged.
4. **Controlled recipe selection and longer training.** Three equal-step pilots
   shared sampling and augmentation seeds. Only the validation-selected recipe
   received the long continuation, with checkpoint protection and early stopping.

The final candidate uses widening, **not EMA or tile smoothing**. The combined
regularized recipe performed worse in validation and was not selected.
Those options remain available and tested, but are not claimed as improvements
for this model.

## Pilot Results

Every pilot started from the same 140,000-step winner-only checkpoint and used
10,000 steps, batch size 1,024, seed 45, peak learning rate 0.00003, cosine decay,
200 warmup steps, 50% horizontal reflection and card-choice loss weight 0.25.
Validation used the same 50,000 decisions with seed 8128.

| Recipe | Best Validation Loss | Selected Weights | Later Test Loss |
| --- | ---: | --- | ---: |
| Ordinary 256-wide continuation | 2.988034 | Raw | 3.006704 |
| 512-wide continuation | **2.986962** | Raw | **3.005734** |
| 512-wide plus EMA and smoothing | 2.990808 | EMA | 3.008846 |

Lower balanced cross-entropy is better. The widening pilot's advantage over
ordinary continuation was small. Pilots were matched on steps and sampled data,
not wall time or compute. EMA and smoothing were tested together, so their
individual effects are not isolated. Test columns were populated only after all
training and checkpoint selection finished.

## Long Run

The selected widening pilot initialized
`all-bc-20261208-061342-5c4238`. This was another fine-tuning run with a fresh
optimizer, not exact optimizer-state resume.

- 200,000 additional steps, seed 46, batch size 1,024.
- Peak learning rate 0.00003, cosine decay, 200-step warmup.
- Existing mirror augmentation and extra card-choice supervision retained.
- Evaluation every 5,000 steps on the same validation sample.
- Five-check early-stopping patience; cumulative meaningful-gain threshold 0.002.
- All 61 training shards visited; final checkpoint selected at step 200,000.
- Validation loss reached **2.908480**, versus **2.991073** for the old model.
- The run reached its configured step cap. Its final five checks also gained
  only 0.001966, below the meaningful-gain threshold. It is recorded as
  `stop_reason=step_limit`, not falsely labeled an early stop.

The long stage took approximately 23 minutes 18 seconds on the RTX 4080.
The final model inherits 140,000 previous steps plus 10,000 winning-pilot steps
plus 200,000 long-run steps. The two unselected pilots add another 20,000
experiment steps but are not part of the selected model's lineage.

The selected lineage contains 358,400,000 sampled decisions with replacement.
These are repeated samples from the same corpus, not new independent games.

## Held-Out Comparison

The primary comparison uses the same fixed 100,000-decision test sample as
previous reports, seed 9137. Models were selected using validation only.
This is a reused benchmark, not a newly collected or untouched test dataset.

| Metric | Previous Model | New Candidate |
| --- | ---: | ---: |
| Balanced cross-entropy | 3.009573 | **2.930174** |
| Correct card on recorded plays | 31.39% | **33.57%** |
| Play precision | 40.84% | **41.53%** |
| Play recall | 73.95% | **74.41%** |
| Mean tile error given correct card | 4.952 | **4.793** |
| Generic ability recall | 3.27% | **4.13%** |
| Exact recorded-action accuracy | 51.00% | **51.67%** |

Imitation loss decreased **2.64%**, and correct-card predictions increased
**2.17 percentage points**. The longer narrow model was not trained for the same
200,000-step continuation, so this comparison cannot attribute the entire gain
to widening alone; it measures the final combination of capacity and training.

A supplemental fixed sample of **300,000 test decisions**, seed 271828, was
evaluated after the model was frozen, without further tuning:

| Metric | Previous Model | New Candidate |
| --- | ---: | ---: |
| Balanced cross-entropy | 2.999003 | **2.917251** |
| Correct card on recorded plays | 31.65% | **33.68%** |
| Play precision | 40.84% | **41.69%** |
| Play recall | 73.68% | **74.27%** |

This larger sample shows **2.73% lower loss**. It comes from the same held-out
games and can overlap prior sampled rows; it is not an independent new dataset.

## Verification And Limits

- Complete regression suite: **1,026 passed**.
- Targeted training and compatibility tests: **80 passed**.
- Checkpoint integrity, parent preservation, winner-only initialization lineage,
  dataset-manifest equality, normalized finite outputs and CPU/CUDA parity passed.
- The existing saved deck profile passed the candidate's compatibility check.
- CPU policy-forward latency, 100 measured calls after warmup with four threads:
  previous median/p95 **0.951/2.014 ms**, candidate **1.292/2.068 ms**.
  This excludes capture, vision, board assistance and gesture execution.

Raw exact accuracy is dominated by WAIT decisions, and ability prediction remains
weak. Replay observations still lack the actual hand, elixir, live units and
tower HP. League labels describe collection matches, not verified individual
player ratings. A winning replay can contain poor decisions, and a different
valid move can be scored as an imitation error.

No new live matches, live win rates or Ultimate Champion playing-strength claims
were established. The previous model remains selected in the launchers.

## Reproduction

```powershell
python -B -m royale.winner_experiments --dataset ultimate-winners-20261208-052933-9282ac --initialize all-bc-20261208-054224-16d7ca/best.pt --pilot-steps 10000 --steps 200000 --batch-size 1024 --seed 45 --device cuda:0 --output <new-report.json>
```

The output path must be new to preserve prior evidence. See
[ALL_DECK_TRAINING.md](ALL_DECK_TRAINING.md#capacity-and-stabilization) for
individual widening, EMA, smoothing and stopping controls.
