# All-Deck Training Results

Completed: pinned downloads, full-corpus preparation, CUDA BC training, conservative
offline-RL fine-tuning, and held-out replay evaluation. No checkpoint was promoted
to live play.

## Data Actually Used

Downloaded and checksum-verified approximately 3.00 GB from all three selected
collections. The Cochon snapshot covers every historical top-level raw filename
checked against the repository listing.

| Source | Scanned | Accepted Unique | Rejected | Duplicates |
| --- | ---: | ---: | ---: | ---: |
| A1A2CV3/IL_Replay_1115 | 156,160 | 154,766 | 1,394 | 0 |
| VanguardX101/IL_Replay | 252,238 | 249,696 | 2,542 | 0 |
| Cochon123/clash-royale-replays | 64,275 | 54,419 | 8,027 | 1,829 |
| Total | 472,673 | 458,881 | 11,963 | 1,829 |

There are 115,521 distinct deck combinations. Both player perspectives are retained.
Prepared trajectories contain 30,523,572 card plays, 1,489,364 generic ability
activations, and 97,647,753 WAIT rows. WAIT rows are constructed sampling points,
not additional recorded gameplay actions.

| Split | Battles | Decision Rows |
| --- | ---: | ---: |
| Train | 366,937 | 103,699,826 |
| Validation | 46,102 | 13,011,357 |
| Test | 45,842 | 12,949,506 |

All shards passed hash, action-range, causal-history, next-transition, and split
isolation checks. The split is battle-content-based, not chronological.

## Training

Hardware: NVIDIA GeForce RTX 4080. Model: 1,634,150 parameters, own-deck embeddings
and the last 16 visible action events. The vocabulary has 186 card/form tokens
plus three special tokens.

- BC: 20,000 updates, batch 1,024, seed 42; 20,480,000 sampled decisions.
- BC+CQL: 10,000 further updates initialized from the best BC checkpoint;
  10,240,000 sampled decisions.
- Both stages visited all 180 training shards. Sampling is with replacement;
  30,720,000 draws do not mean that every training row was seen.
- Best BC checkpoint: step 20,000. Best BC+CQL checkpoint: step 7,000 of fine-tuning.
- Selection used balanced validation cross-entropy before either test evaluation.

## Held-Out Results

Both models were evaluated on the same fixed 50,000-decision sample from the test
split, not its entire 12.95-million-row population. Source contributions were
17,129 November-15 IL, 27,253 Vanguard, and 5,618 Cochon decisions.

| Metric | BC | BC+CQL |
| --- | ---: | ---: |
| Balanced cross-entropy, lower is better | 3.1432 | 3.1248 |
| Play precision | 38.66% | 42.20% |
| Play recall | 73.56% | 65.19% |
| Correct card on recorded plays | 28.20% | 25.70% |
| Tile error given correct card | 5.28 tiles | 5.15 tiles |
| Ability recall | 1.37% | 5.15% |
| Action-class macro F1 | 0.4232 | 0.4601 |
| Exact full-action agreement | 48.86% | 55.12% |

BC+CQL was the validation-selected candidate, but results are mixed: precision
improved while play recall and card accuracy declined. A WAIT-only baseline scores
75.002% exact agreement while making no plays, illustrating why raw accuracy is
not a gameplay-strength measure. Ability prediction remains weak.

These are single-seed replay-imitation results, not measured win rates. Hand,
elixir, units, current tower HP, and exact ability identity are unavailable.
Reward termination is a truncated last-observed-event proxy. Neither checkpoint
is established as a strong live player, and action legality has not been validated.

## Files

- Downloaded sources: `workspace/replay-corpus/`
- Dataset: `workspace/multideck/datasets/multideck-20261207-221002-bc0ac4/`
- Full corpus audit: `workspace/multideck/datasets/multideck-20261207-221002-bc0ac4/audit.json`
- BC checkpoint: `workspace/multideck/runs/all-bc-20261207-221926-615c40/best.pt`
- Selected RL checkpoint: `workspace/multideck/runs/all-bc_cql-20261207-222148-a8f1d5/best.pt`
- Machine-readable comparison: `workspace/multideck/reports/comparison-20261207-222334-911fe4.json`
- Reproduction commands and contracts: `ALL_DECK_TRAINING.md`

Both saved checkpoints passed SHA-256 verification, safe reload, and finite-weight
checks. The legacy checkpoint validator correctly rejects their incompatible schema.
Original specialist checkpoints were preserved.

The final full regression run reported 99 passed and 3 failed. The failures are
terminal tests expecting the old default training behavior, after concurrent
changes to `console_service.py`; those edits were not changed by this training work.
All 13 tests in `tests/test_multideck.py` passed, including CUDA checkpoint parity.

The operator explicitly acknowledged unresolved IL replay-content permissions
for local research. This does not establish redistribution or commercial-use rights.
