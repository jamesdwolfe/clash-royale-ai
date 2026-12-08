# Autoplay Controls and Tactical Experiments

## Deployed Controls

- `start-champion.ps1` enables continuous autoplay by default, using the existing
  permission for the selected MuMu instance.
- Space starts/stops autoplay. Esc and Stop immediately cancel it, including
  pending startup work. The A binding and autoplay permission popup are removed.
- Start no longer silently falls back to dry-run. Missing instance-specific
  permission produces a text error; authorization cannot transfer between guests.
- Menus, unreadable hands and temporary capture gaps retain autoplay intent.
  No gameplay input is sent until the existing runtime checks pass.
- Explicit Stop cannot be undone by recognition or startup completion.
  Configuration changes and fatal safety faults still disarm.
- `.\start-champion.ps1 -DryRun` and `: dry-run` remain input-off diagnostics.
  Compatibility commands `auto`, `autoplay`, and `autoplay-when-ready` mean Start.
- The app does not open matchmaking automatically.

The sole neural policy remains:

`all/all-bc-20261208-081758-800c88/best.pt`

SHA-256: `4391257da4f90c8f88a7dd25c319df343c05b1b62833c557fdfdc05a8721f186`

No weights were retrained or replaced. Combined and board models remain disabled.
The existing all-enemy ranged deployment guard and independent dispatch veto
are unchanged. Calibration, freshness, affordability, one-gesture-at-a-time,
target-instance and confirmation gates remain enforced.

## Tactical Ideas Implemented

Two independently selectable profile controls were added:

- `tactical_strategy: "matchups"`: penalizes fragile groups into compatible splash,
  considers nearby anti-air support, distinguishes single-target from swarm
  defense, and gives suitable defensive buildings a bounded push-counter bonus.
- `tower_priority: true`: adds bounded urgency for threats near an observed weak
  tower, accounts for motion away from it, and switches to the king tower after
  an observed lane-tower destruction. Unknown HP is not invented.

Both controls are **disabled in the deployed profile**. Defaults remain
`tactical_strategy: "basic"` and `tower_priority: false`.
Neither scoring adjustment can bypass legal masks or the ranged placement guard.
These are explainable heuristics, not patch-certified combat predictions.

## Paired Simulation

Each variant used identical seeds, sides, scenarios, opponents, timing and rules.
No changes were made to the candidates between the pilot and separate-seed check.

| Variant | Pilot W/D/L, 16 Games | Separate-Seed W/D/L, 64 Games | Separate-Seed Mean Tower HP Difference |
| --- | --- | --- | --- |
| Baseline | 10 / 0 / 6 | 29 / 2 / 33 | -396.68 |
| Matchups | 8 / 0 / 8 | 31 / 1 / 32 | -387.81 |
| Tower priority | 9 / 0 / 7 | 29 / 1 / 34 | -406.39 |
| Both | 7 / 0 / 9 | 31 / 0 / 33 | -418.01 |

Decision: do not promote either change. Pilot results regressed, and the larger
check was mixed, not convincing evidence of a gain. The baseline and matchup
variant each won 39 of 80 across the two samples.

Scope limits: 320 synthetic match runs across all variants; starter-card sandbox,
no neural replay prior, legacy placement geometry held constant, four synthetic
mid-battle scenarios and two scripted opponents. The current live Battle Ram
and Skeletons deck is not fully simulated. These are not real-game win rates,
and mirrored sides are not independent samples.

Evidence:
- [Pilot](TACTICAL_PRIORITY_PILOT.json)
- [Separate-seed comparison](TACTICAL_PRIORITY_HELDOUT.json)

Reproduce with a new output filename:

```powershell
python -B -m royale.tactical_benchmark --experiment priorities --games 16 --seed 7100000 --duration 120 --overtime 60 --output new-pilot.json
python -B -m royale.tactical_benchmark --experiment priorities --games 64 --seed 7200000 --duration 120 --overtime 60 --output new-heldout.json
```

## Recorded-Frame Checks

The frozen champion checkpoint was evaluated on 156 saved pre-action states
from five recent sessions and the two previously reported Musketeer failures.
Four variants produced 624 offline decisions:

- All actions were legal.
- All selected ranged actions passed the deployment guard.
- Matchup scoring changed 13 baseline actions; tower priority changed one;
  both together changed 14.
- The old Musketeer `[13, 19]` became `[14, 27]`; the old `[11, 18]` became
  `[12, 26]`, including with both experimental scoring controls enabled.
- Median inference was approximately 1.9-2.1 ms; p95 was 2.8-3.1 ms in this
  small, sequential offline run, not a live latency guarantee.

Input image hashes and observation hashes were verified/recorded. Each variant
used the same assumed 0.25-second observation age and recorded input delay, with
0.12 seconds as fallback. These are historical perception predictions, not
reviewed ground truth or counterfactual match outcomes. No live inputs were sent
by either benchmark.

Evidence: [Recorded-frame comparison](TACTICAL_REPLAY_CHECK.json).

## Session Scorecards

`royale.scorecards` reports deduplicated dispatched/confirmed plays, per-card
counts, ranged vetoes, WAIT reasons, latency and outcome evidence.

Recognized outcomes require matching session/result claims, a contained existing
image with matching SHA-256, two distinct frame IDs, a supported reader source,
and a finite recognition score of at least 0.9. Missing evidence stays unknown.
This is evidence-integrity checking, not human verification of the result image.

The latest 20 sessions at audit time contained:

- 439 dispatched actions, 430 confirmed.
- Nine unconfirmed dispatches, not assumed to have succeeded or failed.
- 20 unknown outcomes; no defensible observed win fraction.
- Zero malformed event lines.

Session boundaries can include interruptions, so session count is not necessarily
match count. Existing sessions lack the new settings/source fingerprints; every
new session now records them. No live win-rate improvement is claimed.

Evidence: [Recent session scorecards](RECENT_SESSION_SCORECARDS.json).

```powershell
python -B -m royale.scorecards --limit 20 --output new-scorecards.json
```

## Verification

Full regression suite: **1,196 passed in 49.85 seconds**.

Coverage includes Start/Stop lifecycle, instance-specific authorization, Stop
during bootstrap, explicit dry-run, removal of the A popup at multiple terminal
widths, actual PowerShell launcher arguments, tactical counter scenarios,
unknown tower evidence, legal/ranged invariants, outcome evidence integrity,
malformed event handling and dispatch deduplication.

## Visible Relaunch

Verified the new process chain: Windows Terminal PID 17196, visible PowerShell
PID 49064, monitor PID 27140. The monitor command uses `--autoplay`, the pinned
champion checkpoint, instance 0 and the existing profile.

Startup events confirm connection to `127.0.0.1:16384`, checkpoint/profile load,
and continuous autoplay enabled. The foreground terminal was visually inspected:
`AUTO WAIT`, `Lobby, not a battle`, live MuMu capture, Start/Stop footer and no A
option. No new battle/session was started or gameplay input sent during this
relaunch verification. It will arm only when a fresh valid battle is recognized.
