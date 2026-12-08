# Competitive Development

For arbitrary configured decks, the opt-in `competitive-board-v6-anydeck` and
its separate synthetic tactical-distillation trainer are documented in
[Any-Deck Board Policy](ANYDECK_BOARD.md). The older simulator RL paths below
retain their starter-deck limits; broad input support is not full-catalog combat
simulation or a verified win-rate improvement.

The default neural path is `competitive-board-v4`, with state-dependent card
choice, batched recurrent PPO, timed event attention, expanded tactical warmup,
observation/confirmation gaps and strong-opponent validation selection.
The opt-in `competitive-board-v5-spatial` adds local spatial placement scores.
See [Position Training](POSITION_TRAINING.md) for its longer training campaign,
additional simulated outcome/defense diagnostics and checkpoint safeguards.
See [AI Improvements](AI_IMPROVEMENTS.md) for current commands and tests, and
[Model And Training Upgrades](MODEL_UPGRADES.md) for the historical v3 work.
Existing v2 and v3 checkpoints remain loadable with their original model/features.

## Scope

This implements a first research iteration of requested improvements 1-10 and 12.
It does **not** establish top-player strength. No real expert recordings, reviewed
perception labels, patch-verified combat statistics or consenting human opponents
were provided for this implementation. Those prerequisites are not replaced with
synthetic evidence.

| Requested Improvement | Implementation | Remaining Limitation |
| --- | --- | --- |
| 1. Board-aware policy | Spatial attention, recurrent memory, current hand/resources, absolute and normalized tower HP, opponent estimates, levels, next-card context and legal masks; explicit controller loader | Starter action deck; needs real-data training and live validation |
| 2. Expert demonstrations | Reviewed frame/action importer, authorization and skill metadata, image checksums, causal labels, battle/recording split isolation, integrity-checked datasets and BC training | No actual expert corpus collected; review/skill statements are operator attestations |
| 3. Opponent tracking | Public-event deduplication, uncertain new-track deployment hypotheses, resource intervals and standard-cycle estimates | Visual inference is incomplete; generated units can resemble deployments; spells without reviewed events are missed |
| 4. Perception | Global minimum-cost temporal association, smoothed velocities, occlusion retention, crowded-board threat prioritization and real-pipeline sequence metrics | Detector weights were not retrained; real accuracy is not certified |
| 5. Simulation | Projectile flight, target retention, unit separation, deploy delay, Cannon lifetime/targeting, optional sudden death and HP tiebreak | Statistics, collision/pathing, simultaneous timing and king activation are approximations; no evolutions/abilities |
| 6. Self-play | Recurrent PPO/GAE or A2C, frozen policy league, tactical curriculum, prioritized opponents and observation/timing noise | Not distributed training or evidence of competitive live strength |
| 7. Outcomes | Verified imported outcomes; genuine simulated terminal rewards; fixed validation matches select checkpoints; disjoint test seeds | All rollout selection evidence is simulator-only |
| 8. Tactics | Central pulls, movement-projected spells, reviewed-damage spell lethal and conservative late-overtime push spending | Coarse tile actions and engineered utilities remain; not comprehensive expert micro |
| 9. Planning | Public-state reconstruction, sampled opponent hands/resources, three opponent responses, short-horizon risk-sensitive ranking and bounded work | Optional starter mirror-match assumption; missing tower maxima/unsupported entities cause fallback; not deep game-tree search |
| 10. Latency | Cached arena transforms, continued capture during gesture completion, one-gesture guard, bounded p50/p95/p99 stage telemetry | No post-change live timing benchmark; no weakening of freshness or confirmation gates |
| 12. Evaluation | Frozen local protocols, opponent consent/skill metadata, patch/level rules, immutable schedule checksum, policy hashes, evidence checksums, failure-inclusive rates and descriptive intervals | Real controlled human matches still required; local files are not independently audited |

## Commands

Run from the project directory. These commands do not launch matchmaking or send
gameplay input:

```powershell
python -m royale --json import-expert C:\Data\expert-board\manifest.json
python -m royale --json train-competitive --demonstrations DATASET_ID --bc-steps 200 --iterations 20 --device cuda:0
python -m royale --json train-competitive --iterations 20 --device cuda:0
python -m royale --json sequence-benchmark PROFILE_ID C:\Data\perception\labels.json
python -m royale --json register-competition C:\Data\matches\protocol.json
python -m royale --json evaluate-competition PROTOCOL_ID C:\Data\matches\results.json
```

Without `--demonstrations`, training uses simulator-only reinforcement learning
and, by default, a small scripted tactical-imitation warmup.
`--bc-steps` requires an imported reviewed dataset; it never treats replay
event-only data or controller prediction logs as board ground truth.
Training CLI defaults to CPU unless `--device cuda:0` is supplied.
Pause other autoplay/training processes before launching the standalone trainer.

For a short implementation smoke test:

```powershell
python -m royale --json train-competitive --iterations 1 --games-per-iteration 1 --evaluation-games 2 --duration 10 --overtime 0 --hidden 64 --device cpu
```

Short games are useful for software testing, not strength evaluation. The normal
competitive configuration uses 180-second regulation and up to 120 seconds of
overtime. Evaluation includes both player sides with paired initial seeds.
Use at least ten evaluation games to include all five baseline opponent types.
No reward shaping is enabled: terminal outcome is discounted by elapsed seconds;
the learned value is not a calibrated real-game win probability.

Artifacts:

- `workspace/demonstrations/DATASET_ID/`: source lineage and checksummed splits.
- `workspace/competitive-runs/RUN_ID/`: configuration, validation/test results,
  `best.pt`, the frozen initial opponent and final bounded league snapshots.
- `workspace/exports/sequence-perception.json`: temporal diagnostics.
- `workspace/competitive-evaluations/PROTOCOL_ID/`: frozen protocol and match report.

## Live Research

The existing replay controller remains the default. Competitive runs appear in
the model picker but are excluded from automatic `latest` selection.

```powershell
python -m royale monitor --instance 0 --profile mumu-starter-900x1600 --model competitive/RUN_ID/best.pt --dry-run
```

This is an explicit dry run. Loading, training, evaluating and selecting a model
never arm inputs. Competitive models reject normal validated arming; research
execution still requires the existing explicit permitted-environment opt-in and
all runtime checks. No real emulator inputs were sent during implementation.

Recurrent memory is reset on session/model changes, missing board state, clock
rewind or long observation gaps. Repeated evaluation of the same frame does not
advance memory twice. Opponent hand and private resources are never input fields.

Opponent resource bounds remain conservative when visual events are incomplete.
A separate histogram supplies a heuristic mean and spread using regeneration,
possible observed spending, and diffusion for missing evidence. The 0.6 visual
deployment mixture weight is an uncalibrated modeling assumption, not measured
recognition confidence. Estimates never authorize otherwise unaffordable inputs.

Optional profile settings:

- `planning_budget_ms`: zero by default; 1-100 enables approximate lookahead for
  the competitive policy. The budget is checked between rollouts, not a hard
  real-time guarantee. Existing 500 ms dispatch freshness checks still apply.
- `spell_delays`: measured arrival delays in seconds, by configured spell ID.
- `spell_tower_damage`: reviewed damage at the actual card/tower levels. Empty
  by default; no lethal is inferred from unverified simulator damage.

The planner now samples unknown cooldowns and troop HP, includes neural candidates,
and compares candidates over identical completed response rounds. It runs only
on contested or low-HP boards when enabled. It needs observed tower HP and reviewed maxima. Current profiles with
unknown maxima fall back to legal tactical proposals. It never fills unknown
tower HP with invented live readings.

## Expert Data Contract

The importer accepts UTF-8 JSON with:

```json
{
  "schema": "reviewed-board-demonstrations-v1",
  "provenance": "authorized-real-recordings",
  "authorization": "Document collection and training permission",
  "annotation_review": "Identify reviewer and review procedure",
  "episodes": []
}
```

An empty list intentionally fails validation. Supply real episodes with all
three splits present. Each episode contains:

- `split`: `train`, `validation` or `test`.
- `battle_id`, `recording_id`, `perspective` (0 or 1).
- `player_id`, `skill_evidence`, `consent`, `patch`.
- `deck`: eight supported starter IDs; `costs`: matching cost map; optional
  `levels`: reviewed integer levels.
- `result`: `outcome` (-1, 0 or 1), `time` (elapsed terminal seconds),
  `reviewed` (true).
- `samples`: synchronized observations and actions.

Each sample contains `time`, `action_time`, `action`, `image`,
`image_sha256`, `label_source: "human-reviewed"` and `observation`.
Image paths are relative to the manifest directory and must remain inside it.
Files must be readable images with matching SHA-256 values.

An observation follows `visible-board-v1`: explicit valid/battle/board readiness,
confidence, four-card hand, own elixir, valid clock with elapsed/remaining seconds,
visible entities, tower readings, public events and increasing integer `frame_id`.
Entities include card, team, tile, confidence, visibility, and optional health and
velocity. Missing values stay missing. Learned-observation acceptance fields are
required when `hand_source` selects that backend.

Observation time must equal the visible clock, precede the action by no more than
0.5 seconds and never include future events. Labels must be currently legal.
Action 0 is WAIT; action 1 is unsupported ability; deployments are
`2 + sorted_deck_index * 576 + y * 18 + x`.
Outcomes are training targets, not observation inputs. Supplied opponent-belief
objects are discarded and rebuilt from causal public evidence.

Both perspectives of a battle and every sample from a recording must stay in one
split. Duplicate frame content cannot cross splits. Optional `holdout` flags
`player_disjoint` and `chronological` enforce stronger holdouts; chronological
splits require timezone-aware `recorded_at` metadata on each episode.
Policy-prediction logs require genuine annotation review before import.

## Perception Contract

`sequence-benchmark` requires `provenance`, `authorization`, `annotation_review`,
`training_recording_ids` (including calibration recordings), and `sequences`.
Each sequence has a unique held-out `recording_id` and ordered `frames`.

Each frame includes relative `path`, increasing `timestamp`, explicit boolean
`battle`, complete `entities`, and reviewed `hand`, `elixir`, and optional `towers`.
Entity labels use persistent `id`, canonical `card`, `team`, tile coordinates and
optional health fraction. Mark an empty board with `entities: []`, not missing
annotations.

The benchmark instantiates the actual `BoardPerception` backend for each recording
and measures all frames, including warmup and uncertainty. It reports detection
precision/recall, missed threats, identity switches, placement error, conditional
HP error, hand/resource coverage, score calibration bins and perception latency.
It does not write the old `validation.json`, authorize input, or infer strength.

## Match Evaluation Contract

A protocol has `schema: "competitive-protocol-v1"`, `rules`,
`permitted_environment`, `patch`, `level_rules` and a nonempty `matches` schedule.
Each slot supplies unique `id`, `opponent`, `consent`, `skill_evidence`, `matchup`,
`side` (0 or 1) and the frozen `policy_sha256`.
Include neural-only, tactical-only and existing-policy baselines in the schedule
using their actual frozen artifact hashes.

Register before collecting results. The results JSON has `matches`; each result
contains scheduled `id`, matching `policy_sha256`, `outcome`
(`win`, `loss`, `draw`, `unknown`), boolean `interrupted`, `reviewed`,
timezone-aware `started_at`, relative `evidence`, and `evidence_sha256`.

All scheduled matches stay in the denominator. Missing results, unknown outcomes
and interrupted wins cannot inflate autonomous win rate. Reports group by policy
and matchup and include Wilson intervals. These are descriptive binomial
intervals, not proof of independent sampling; repeated opponents and paired
games require appropriate experimental analysis. Local checksums protect against
accidental changes, not a malicious operator rewriting an entire registration.

## Original v2 Verification

Added regression coverage exercises demonstration leakage and checksum rejection,
causal opponent estimation, global association, crowded boards, projectile timing,
collision, building targeting, overtime, public-state planning, genuine policy
gradient updates, expert-BC-to-league training, checkpoint reload/integrity,
recurrent resets, dry-run input isolation, asynchronous gesture completion,
latency bounds, protocol reporting and CLI routing. A preview-startup sizing
ordering issue found during full-suite runs was fixed with dedicated coverage.

Final regression command: `python -m pytest -ra`.
Result: **582 passed in 25.57 seconds**. This count includes the existing tests
and other changes already present in the shared workspace.

The final `competitive-board-v2` CUDA smoke run completed two iterations with four
training episodes, eight fixed validation matches per iteration and eight
independent-seed test matches, in 21.36 seconds. The test result was
**0 wins, 2 draws, 6 losses** against scripted/frozen baselines. That deliberately
small run verifies execution and exposes weak play; it is not a strength result.
Its artifacts were kept in the OS temporary directory, not selected for live play.
The tests and workflows do not replace a real perception benchmark, a verified
mechanics calibration set, an expert dataset or controlled human evaluation.
