# Model And Training Upgrades

This document records the original v3 implementation and its historical
experiments. New training defaults to v4; see [AI Improvements](AI_IMPROVEMENTS.md)
for the card-choice fix, recurrent rollout batching, realistic observation gaps,
strong-opponent selection, and current verification. Existing v3 weights still
load their original architecture.

## Implemented

The new `competitive-board-v3` path includes:

1. Legality-conditioned hierarchical action probabilities. Card/tile filtering
   no longer suppresses the learned PLAY gate merely because most placements
   are illegal. If no deployment is legal, WAIT has probability one.
2. Entity self-attention before board attention, letting the network represent
   relationships between defenders, attackers and support units.
3. A timed public-event attention encoder with side, position, event age and
   uncertainty features. Future and private events are not accepted as inputs.
4. A three-atom discounted-return distribution and an action-conditioned
   auxiliary predictor for next-observation tower HP, own elixir and entity counts.
   These are training aids, not a validated dynamics model or live win probabilities.
5. Recurrent PPO with elapsed-time GAE, clipped policy ratios, multiple epochs,
   gradient clipping and an approximate-KL early stop. Recurrent states are
   recomputed from the episode start on each epoch, with truncated backpropagation.
6. Seeded tactical curriculum scenes: opening, ground defense, air defense and
   counterpush. Synthetic tactical imitation can warm up the policy before RL.
   These labels are explicitly scripted, never described as expert human data.
7. Horizontal mirroring of imitation examples, including tower identities,
   unit positions/velocities, event positions, legality and action labels.
8. Bounded hard-example sampling of synthetic and reviewed imitation episodes.
9. Prioritized fictitious self-play sampling with smoothed scores and a uniform
   exploration floor; historical neural opponents and tactical baselines remain
   distinct. The frozen initial opponent is retained.
10. Timing jitter and dropped-observation intervals, in addition to entity
    position/health/dropout noise. Evaluation reports clean and noisy observations.
11. Heuristic public-card archetype estimates: beatdown, cycle, control, siege,
    air and bait, with an explicit unknown component. These signatures are not
    current-meta statistics or calibrated deck probabilities.
12. Selective planning on contested or low-HP boards. Search includes neural
    candidates and commits only rounds that evaluated every candidate against
    the same sampled opponent state. Timed-out partial rounds cannot bias choice.
13. Better evaluation diagnostics: both sides, opponent-specific scores, paired
    bootstrap intervals, play frequency, elixir-cap exposure and tower-HP difference.
14. Starting-model protection: initial, post-warmup and later policies compete on
    fixed validation matches. Selection uses the worst clean/noisy score, then
    their mean. Test matches never select weights.
15. Compatible v3 fine-tuning with fresh optimizer state and matching seed/expert
    dataset lineage. Existing v2 checkpoints load their original architecture
    and 64-feature context; they are not silently converted into v3.
16. A human-review queue exporter that prioritizes uncertain or threatened frames
    from authorized sessions. Images retain checksums; all observations/actions
    remain unreviewed predictions until a human annotates them.
17. Optional player-disjoint and chronological expert-data holdout enforcement.

## Commands

Normal local research training:

```powershell
python -m royale --json train-competitive --device cuda:0 --iterations 20 --games-per-iteration 4 --evaluation-games 10 --warmup-games 8 --warmup-steps 120
```

Small pipeline test, not a strength measurement:

```powershell
python -m royale --json train-competitive --device cpu --hidden 64 --iterations 1 --games-per-iteration 1 --evaluation-games 2 --duration 10 --overtime 0 --warmup-games 1 --warmup-steps 2
```

Available ablation controls include `--algorithm a2c`, `--ppo-epochs`,
`--clip-ratio`, `--gae-lambda`, `--target-kl`, `--auxiliary-weight 0`,
`--warmup-steps 0`, `--no-curriculum`, `--no-mirror-augmentation`,
`--perception-dropout`, `--frame-drop`, `--timing-jitter`,
`--no-robust-evaluation` and `--decision-interval`.
Use an even evaluation count; ten games covers all five opponent types on both
sides once, which is still far too small for a strength conclusion.

Fine-tuning preserves held-out seed lineage and does not resume optimizer state:

```powershell
python -m royale --json train-competitive --initialize RUN_ID/best.pt --hidden 64 --seed 42 --device cuda:0
python -m royale --json export-review SESSION_ID --limit 100
```

Match the parent's architecture, seed and reviewed dataset ID when initializing.
The review exporter writes `workspace/review-queues/REVIEW_ID/review.json` and
copies source images beside it. The output is deliberately rejected by the expert
importer. Review/correct real observations and *actual* actions through the expert
data contract before training. A hypothetical better action does not inherit the
recorded next state or match outcome.

To require stronger expert holdouts, add this to the import manifest:

```json
{
  "holdout": {"player_disjoint": true, "chronological": true}
}
```

Chronological holdouts also require timezone-aware `recorded_at` on every episode.
All training recordings must precede validation, which must precede test.

## Verification Results

Final full-suite command: `python -m pytest -ra`.
Result: **656 passed in 25.67 seconds**. This includes all tests present in the
shared workspace, not only the newly added tests.

Targeted coverage includes legality/gate probability, finite gradients, masked
entity padding, causal event features, distribution/auxiliary heads, exact GAE
identities, PPO clipping/KL rejection, recurrent batch/step equivalence, mirroring,
opponent sampling, deterministic noisy rollouts, v2 loading, fine-tuning lineage,
planning timeout fairness, review checksums and stronger expert holdouts.

Two full-length CUDA experiments used the same v3 architecture (hidden size 64),
seed 42, simulator rules, four iterations of four RL episodes, 180-second
regulation and up to 120 seconds overtime. Validation used separate starting
seeds from test, with ten clean and ten noisy matches per evaluation. Both player
sides were included against balanced, pressure, random, frozen-initial and
tactical opponents.

| Recipe | Clean Test | Noisy Test | Selected Step | Runtime |
| --- | --- | --- | --- | --- |
| A2C, no warmup/curriculum/auxiliary prediction loss | 4 wins, 6 losses | 4 wins, 6 losses | 1 | 115.17 s |
| PPO, 8 scripted warmup games/120 updates, curriculum and auxiliary loss | 4 wins, 6 losses | 3 wins, 7 losses | 3 | 134.71 s |

Both started with validation scores of 0.10 clean and 0.20 noisy; both selected
models scored 0.40 in each validation condition. Their clean test wins were
against the random and frozen-initial opponents, not the stronger scripted
baselines. No draws occurred in these test sets.

**The full recipe did not outperform A2C in this small experiment.** The extra
warmup also makes training budgets unequal, so this is a recipe smoke comparison,
not an isolated causal ablation of PPO or an architecture benchmark. Ten games
per condition yield very wide intervals. No test result was used to select a
checkpoint, and neither experimental model replaced or armed the live controller.

Full machine-readable results: [MODEL_UPGRADE_COMPARISON.json](MODEL_UPGRADE_COMPARISON.json).
Checkpoints and intermediate data remain in the OS temporary research workspace.
Real expert data, a more faithful simulator, larger preregistered multi-seed
experiments and controlled live evaluation are still required to establish gains.

## Limits

This work does not collect real expert demonstrations, retrain the visual
detector, verify simulator mechanics, expand the neural action deck, add
subtile gestures, run a distributed league, or automate matches with people.
The learned policy remains starter-deck research software. Simulation and
archetype assumptions can be wrong in live games.

Optional search remains disabled unless a profile enables it. Unknown tower
maxima and unsupported units cause fallback; missing information is not
presented as observed truth. Existing freshness, legality, authorization,
confirmation and default-model-selection safeguards are unchanged.

The review queue and new data holdouts improve data collection tooling; they
are not a completed DAgger program or a human dataset. A larger network and
passing tests do not establish more wins. Controlled comparisons and real
held-out evidence are still required.
