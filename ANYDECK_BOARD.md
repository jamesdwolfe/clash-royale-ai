# Any-Deck Board Policy

**Historical experiment:** board/combined live selection has been disabled at
the operator's request. `start-combined.ps1` now redirects to the single
Ultimate Champion model. See [Champion Rollback](CHAMPION_ROLLBACK.md) for the
current setup. The training results below are preserved, not promoted.

## What Changed

The new architecture is `competitive-board-v6-anydeck`. It accepts any valid
eight-card deck in the local 186-identity catalog, including base, evolution and
Hero forms. The older starter-only checkpoints retain their original behavior.

The actual configured deck now determines:

- Card tokens, hand availability, card levels and next-card features.
- Legal card costs and deployment tiles.
- The identity of every action's deck slot, including inside the combined policy.
- Recurrent memory resets when the deck changes.

Card-role features share information about cost, troop/building/spell type,
air targeting, win-condition role, deployment rule and form. Unknown combat
statistics are not invented. New embeddings start from similar known roles;
the original starter embeddings and learned board layers are retained.

On the actual completed v5 checkpoint, expansion preserved starter-policy output
exactly in the CUDA check: maximum difference **0.0**.

## Training Boundary

The existing simulator models only nine card identities. It cannot supply honest
whole-game outcomes for the full catalog. This retraining therefore uses
**explicit synthetic tactical-scene distillation**, not full-catalog simulator RL,
new Ultimate Champion demonstrations, or real wins.

The teacher is the existing engineered board-tactics policy. Scenes vary
opponent positions, troop identities, friendly coverage, health, resources,
tower readings and lanes. They include ground/air defense, split pressure,
clusters, support, quiet boards and low resources.

Special card mechanics, active evolutions, Hero abilities, spawning, charging,
copying and other card-specific interactions are not comprehensively taught.
Generic ability activation remains disabled for this board policy. Static
positioning examples also do not establish temporal reasoning.

This is broad **input and positioning support**, not a claim of strong play
with every deck. Action-label coverage is reported separately from card-input
coverage. Cards that never receive a teacher action label are listed explicitly.

The inherited outcome and future-board heads are not trained on fabricated
rewards. The v6 live loader returns no win/value estimate from those heads.

## Retraining Run

Parent: `competitive-20261208-081355-b8f605/best.pt`, preserved unchanged.

Defaults:

- 512 training deck compositions, including the starter deck and your saved deck.
- 64 unseen-deck validation compositions and 64 unseen-deck test compositions.
- 32 synthetic boards per deck: 16,384 training scenes and 2,048 scenes in
  each unseen-deck holdout.
- Additional new-position validation/test scenes for both anchored decks.
- Base deck composition is split-isolated, including its alternate card forms.
  Anchored-deck cohorts are explicitly labeled as seen decks with unseen positions.
- 100,000-step cap, batch 256, CUDA, cosine learning-rate decay and warmup.
- Balanced WAIT/play sampling.
- Validation every 1,000 steps, best checkpoint retained from step zero.
- Stop after twelve checks without cumulative meaningful validation improvement.
- Selection uses mean balanced cross-entropy across unseen-deck validation and
  anchored-deck/new-position validation. Test is inspected after selection freezes.

The actual saved deck at launch was:

`arrows, battle-ram, cannon, fireball, knight, minions, musketeer, skeletons`

This deck is a training anchor. Your calibration and in-game deck were not changed.

Artifacts:

- `ANYDECK_BOARD_RESULTS.json`: live progress, dataset coverage and final metrics.
- `workspace/competitive-runs/anydeck-board-*/`: checkpoints, split arrays,
  dataset manifest and complete run metadata.
- `ANYDECK_MODEL_SELECTION.json`: created only after successful training and
  compatibility checks; pins new shadow/combined bundle references.

These metrics measure agreement with a tactical teacher, not live win rate:
card choice, WAIT/play precision and recall, illegal proposals, conditional tile
error, and within-two-tile placement accuracy.

## Completed Results

The run `anydeck-board-20261208-180254-c8bb56` completed in approximately
3 minutes 47 seconds. It stopped at **15,000 steps** after twelve validation
checks without a new best; the retained checkpoint is **step 3,000**.
Later training overfit the synthetic lessons and was not selected.

Checkpoint: `workspace/competitive-runs/anydeck-board-20261208-180254-c8bb56/best.pt`.

| Frozen-Model Test | Unseen Decks | Anchored Decks, New Positions |
| --- | ---: | ---: |
| Scenes | 2,048 | 256 |
| Card agreement on teacher plays | 68.44% | 53.67% |
| Placement within two tiles, given teacher card | 70.86% | 55.93% |
| Mean tile error, given teacher card | 2.414 | 3.020 |
| Illegal proposed actions | 0 | 0 |

The anchored cohort combines starter and current-deck scenes, not current-deck
scenes alone. These figures compare predictions with engineered labels; they
are not match outcomes. The dataset contains all 186 identities as deck inputs,
but only 184 as action labels. `mirror` and `mirror-ev1` have no teacher actions
because the generated scenes provide no confirmed previous own deployment.
Their presence in the vocabulary does not establish learned copy-card behavior.

Both completed combination bundles were loaded against the actual current
calibration profile. A synthetic incoming-threat probe verified legal actions
and correct card/tile decoding in both shadow and combined modes. No emulator
inputs were sent. Original checkpoints and existing autoplay launchers remain
unchanged.

## Combining The Finished Models

The combination keeps the completed Ultimate Champion model as its replay expert:

`all-bc-20261208-081758-800c88/best.pt`

The new board model supplies current-board preferences. WAIT/play, card choice
and placement are reranked separately, using a bounded board contribution and
a shortlist of legal proposals. Both model hashes are pinned in the bundle.
The combiner is a fixed experimental rule, not another trained win predictor.

Shadow mode retains the replay-plus-tactics baseline action and reports what
the board and combined policies would choose. The terminal event log shows
`R=`, `B=` and `C=` proposals; `:combination` prints the detailed comparison.

If a catalog card is absent from the replay expert's vocabulary, the condition
is explicit: combined mode can use the board-only proposal; shadow mode waits
because no valid replay baseline is available. Unknown identities are not silently
mapped onto a different deck slot.

The existing controller still performs the final freshness, hand, elixir,
placement, authorization and one-in-flight-action checks. Neither training nor
creating a bundle arms input.

After `ANYDECK_MODEL_SELECTION.json` exists:

```powershell
.\start-combined.ps1
.\start-combined.ps1 -Mode combined
```

Both commands default to input-off dry runs. `-Autoplay` is a separate explicit
request and still requires the existing permitted-environment authorization and
runtime checks. The existing `start-live.ps1` and `start-research.ps1` remain unchanged.

Retraining is visible in its own Windows Terminal window:

```powershell
.\start-anydeck-training.ps1
```

Existing reports are preserved; another experiment needs a new `-Report`.

## Verification

The full regression suite passed **1,086 tests**. New tests cover card-catalog
coverage, dynamic hand/deck slots, correct action decoding, deck-change memory
resets, old-checkpoint rejection of unsupported decks, deck-disjoint splits,
synthetic-label legality, parent preservation, safe checkpoint reload,
combination fallback and CUDA parity/gradients.

An actual-parent CUDA check also performed finite updates on the current saved
deck. These checks establish software behavior, not stronger gameplay.
