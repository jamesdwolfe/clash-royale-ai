# Royale Oracle

**A terminal-first Clash Royale AI research platform combining real-time computer
vision, replay-based learning, automated gameplay, and reinforcement-learning
experiments.**

![Royale Oracle terminal displaying live battle analysis and action confirmations beside Clash Royale running in MuMu](docs/images/royale-oracle-autoplay.jpg)

*Live terminal analysis and action confirmations alongside a Clash Royale match in MuMu.*

Royale Oracle is built with Python, PyTorch, OpenCV, ONNX Runtime and Textual. It
reads visible game state from a local MuMu Android emulator, selects actions with
a replay-trained policy and engineered tactical rules, and shows decisions,
telemetry and the actual emulator capture in a terminal dashboard. A separate
training pipeline supports offline imitation, conservative offline reinforcement
learning, and simulation-based recurrent PPO/A2C research.

No browser or web server is needed for the default application. Live control
targets Android **inside a manager-verified local MuMu instance**, not a physical
phone.

> **Research software, not a certified competitive player.** Recorded Training
> Camp outcomes, replay accuracy and simulator wins measure different things.
> None establishes a reliable live win rate or professional-level performance.
> Use automation only in environments where you have permission, and review the
> applicable game and platform terms.

## Contents

- [Features](#features)
- [Getting Started](#getting-started)
- [Architecture And Layout](#architecture-and-layout)
- [Current Policy](#current-policy)
- [Competitive Research Pipeline](#competitive-research-pipeline)
- [Research Workspace](#research-workspace)
- [Live Autoplay](#live-autoplay)
- [Cards And Decks](#cards-and-decks)
- [Board Inspector](#board-inspector)
- [Keys](#keys) and [Commands](#commands)
- [Environment](#environment) and [Calibration](#calibration)
- [Training Workflows](#training-workflows)
- [Evidence And Limitations](#evidence-and-limitations)
- [Development And Tests](#development-and-tests)
- [Repository Hygiene](#repository-hygiene)
- [Troubleshooting](#troubleshooting)
- [Further Reading](#further-reading)
- [License And Attribution](#license-and-attribution)

## Features

| Area | Capabilities |
| --- | --- |
| Terminal monitor | Live analysis, inline emulator preview, keyboard controls, model selection, deck editing and training jobs |
| Visual perception | Card embeddings, HUD OCR, team-aware unit estimates, tower readings and temporal board tracking |
| Replay learning | Deck-conditioned behavior cloning (BC), conservative offline RL, battle-separated datasets and checkpoint evaluation |
| Live decisions | Replay-policy prior, legal-action filtering, threat-aware positioning and independent pre-dispatch checks |
| Research training | Approximate battle simulator, board encoders, recurrent policy networks, PPO/GAE or A2C, and frozen-opponent leagues |
| Evaluation | Replay metrics, reviewed perception benchmarks, recorded-frame checks, session scorecards and controlled-match protocols |
| Input controls | Instance-scoped permission, explicit dry runs, immediate Stop, frame-freshness gates and gesture confirmation |

## Getting Started

### Requirements

- Windows and PowerShell for the supported live MuMu workflow.
- Python **3.11-3.13**; the current dependency pins should not be assumed to support
  newer Python releases.
- MuMu Player 12, a running Android instance, and Clash Royale installed in that
  instance for capture/calibration/live use. Offline tests and training do not
  require a running emulator.
- A compatible NVIDIA GPU and driver for CUDA training. CPU execution is available
  for supported training commands and tests, but is slower.
- Internet access for initial dependency, visual-model and optional dataset
  downloads. Installed visual models run locally.
- Sufficient disk space for the datasets and checkpoints you choose to create.
  The development workspace is multi-gigabyte; it is not part of this repository.

### Install

```powershell
git clone git@github.com:jamesdwolfe/clash-royale-ai.git
Set-Location clash-royale-ai
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Choose **one** PyTorch installation matching your hardware:

```powershell
# NVIDIA GPU with a driver compatible with the CUDA 12.4 wheel:
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Alternatively, for CPU-only development:
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Then install the application and test dependencies:

```powershell
python -m pip install -e ".[test]"
python -B -m royale --help
python -B -m royale diagnose
python -B -m pytest
```

If PowerShell blocks virtual-environment activation, use
`.\.venv\Scripts\python.exe` instead of `python` for the commands above. The
PowerShell launchers invoke `python` from `PATH`, so they require the intended
environment to be active or otherwise selected on `PATH`.

### What A Fresh Clone Includes

The repository contains source code, tests, launch scripts, design context,
research notes and selected JSON experiment reports. It deliberately does **not**
include `workspace/`: no trained checkpoints, downloaded replay corpora, visual
weights, personal calibration profiles, session recordings or operator permission.
Historical checkpoint and profile IDs in this README refer to the original local
research workspace, not assets downloaded by cloning.

Start the unconnected monitor with:

```powershell
python -B -m royale
```

Without local assets, the monitor can report missing models or profiles; cloning
alone does not make autoplay ready. For live experiments:

1. Install MuMu and start the intended instance. Check discovery with
   `python -m royale instances`.
2. Install visual assets with
   `python -m royale.learned_vision install --all-cards`.
3. Train a compatible policy using [Training Workflows](#training-workflows), or
   restore a trusted run and its required metadata/data into your local workspace.
   Do not load untrusted checkpoint files.
4. Create or restore a calibration profile for the actual instance, resolution,
   hand layout and deck. See [Calibration](#calibration); the local
   `mumu-starter-900x1600` profile is not bundled.
5. Inspect an explicit input-off dry run before requesting automation:

   ```powershell
   python -m royale monitor --instance 0 --model all/RUN_ID/best.pt --profile PROFILE_ID --preview --dry-run
   ```

6. Only in a permitted environment, use `: start YOUR_PERMISSION_DECLARATION` in
   the monitor, replacing the declaration with a truthful description of the
   environment and your authorization. The controller requires a meaningful
   declaration, not a copied placeholder. `Esc` immediately stops input.

`RUN_ID` and `PROFILE_ID` are placeholders for your own assets. Dry-run mode
prevents automatic input at startup; an explicit later Start requests autoplay.
The convenience launchers below assume the existing local champion run, profile
and instance-specific permission. In particular, `start-live.ps1` requests both
autoplay and one Training Camp navigation; it is not an observation-only launcher.

## Architecture And Layout

The live path is:

```text
MuMu manager -> local ADB capture -> vision/OCR -> visible board state
    -> replay policy + tactical placement -> legality/freshness/input gates
    -> Android gesture -> fresh-frame confirmation -> session evidence

Replay sources -> normalization + battle-separated splits -> BC/offline RL
Simulator + optional reviewed demonstrations -> recurrent PPO/A2C research
```

The terminal calls the backend directly. Training and capture workers are
separate from terminal rendering; checkpoint selection does not certify a model
or bypass input checks.

| Path | Purpose |
| --- | --- |
| `royale/cli.py`, `terminal.py`, `console_service.py` | Command-line entry point, Textual dashboard and backend commands |
| `royale/mumu.py`, `adb_stream.py`, `emulator.py` | MuMu discovery, capture transport and guarded execution lifecycle |
| `royale/vision.py`, `learned_vision.py`, `board_vision.py` | Calibration, learned perception and temporal tracking |
| `royale/live_policy.py`, `board_tactics.py`, `positioning.py` | Replay inference, tactical proposals and placement checks |
| `royale/replay_sources.py`, `replay_adapters.py`, `multideck_data.py` | Dataset provenance, format conversion, deduplication and splits |
| `royale/multideck_learning.py`, `learning.py` | All-deck replay training and the separate legacy baseline |
| `royale/simulator.py`, `competitive_learning.py`, `competitive_model.py` | Approximate simulation and board-policy research |
| `royale/scorecards.py`, `competitive_benchmark.py` | Evidence-aware reporting and controlled evaluation |
| `royale/api.py`, `royale/web/` | Optional legacy web prototype; not required by the terminal application |
| `tests/` | Isolated regression tests, synthetic fixtures and conditional CUDA checks |
| `launch.ps1`, `start-*.ps1` | Windows entry points and local research presets |
| `context/` | Original design brief; historical intent, not a current feature contract |
| Root `*.md` and selected `*.json` | Research reports, comparisons and recorded limitations |
| `workspace/` | Ignored local runtime state, models, datasets, profiles, captures and exports |

## Current Policy

The local setup selects the validation-best Ultimate/Royal Champion Transformer
checkpoint `all-transformer-20261209-000940-7eac4a/best.pt` (step 485,000).
An optional placement-only specialist now runs alongside it; the saved profile defaults
to shadow mode, which records proposals without changing actions. Combined and separate
board policies remain disabled for live selection. `.\start-champion.ps1` starts continuous autoplay
using the saved permission for MuMu instance 0. `Space` starts/stops it and `Esc`
stops it immediately. The separate A control and permission popup are removed.
Use `.\start-champion.ps1 -DryRun` for input-off diagnostics.

The replay checkpoint belongs under `workspace/multideck/runs/`. The launcher
uses the pinned reference unless `workspace/policy-settings.json` supplies a
different `default_model`; it accepts only an `all/` replay reference. Launchers
do not download absent weights or create missing calibration/permission files.
The name "Ultimate Champion" describes the training-data selection, not an
achieved competitive rank for this controller.

The profile retains hand-written threat-aware safety constraints. The new
placement specialist learns from real Ultimate Champion deployment tiles using the
frozen Transformer's event context; it is not a learned full-board policy.
Use `.\start-champion.ps1 -Positioning hybrid` to explicitly test guarded placement
changes, or `-Positioning baseline` to disable the specialist for the session.
[Tandem Positioning](POSITIONING_TANDEM.md) records downloads, results, limitations,
and rollback commands. The old `start-combined.ps1` shortcut redirects to this launcher.
The current [ranged deployment guard](RANGED_POSITIONING_FIX.md) checks every
observed enemy through deployment time and rejects unsafe drops again immediately
before input, including Musketeer placements.
See [Autoplay and Tactical Tests](AUTOPLAY_TACTICAL_RESULTS.md) for the current
controls, optional tactical experiments, and evidence-aware session scorecards.

## Competitive Research Pipeline

The versioned competitive pipeline adds reviewed board-demonstration imports,
uncertainty-aware opponent estimates, sequence perception benchmarks, recurrent
PPO/GAE league training, outcome-based checkpoint selection, and an explicit
board-aware live research route. It also adds bounded public-state planning,
stage latency distributions and preregistered, failure-inclusive match reports.

The v3 model preserves PLAY probability under legality filtering and adds
entity relationships, timed event attention, a return-distribution head,
tactical warmup, mirrored imitation, prioritized opponents, and clean/noisy
evaluation. [Model And Training Upgrades](MODEL_UPGRADES.md) covers the new
controls, review queues, stronger data holdouts and verification results.
Existing v2 and v3 checkpoints retain their original model and features when loaded.

New training defaults to **v4**, which fixes state-independent card selection,
batches recurrent PPO trajectories, models missing HUD and confirmation delays,
and prioritizes stronger opponents during validation. Live tactical defense now
checks whether nearby defenders can attack the threat. See
[AI Improvements](AI_IMPROVEMENTS.md) for controls, regression evidence, and
matched-budget multi-seed comparisons. The live launchers are unchanged.

See [Competitive Development](COMPETITIVE_DEVELOPMENT.md) for commands, data
contracts, test evidence and the remaining limitations. No expert recordings or
competitive human results are bundled or fabricated. New competitive checkpoints
are never selected automatically as the default model.

## Research Workspace

```powershell
.\start-research.ps1
```

Two terminal columns: **live analysis | actual MuMu capture**.
The middle simulator pane has been removed; its space is shared by analysis and
preview. This launcher explicitly starts continuous autoplay using the saved,
MuMu-scoped operator permission and does not require a simulator checkpoint.
After each game it stays in **AUTO WAIT**, then resumes on the next fresh,
recognized valid battle. An unreadable result or unknown transition screen does
not cancel autoplay; result OCR is not required for the next game.
Temporary hand, elixir, frame-read gaps, or detected deck mismatches also wait
without cancelling autoplay and resume automatically on a fresh valid hand.
When an English **Play Again** button and an end-of-match label are recognized on
two fresh frames, autoplay taps that button once to queue the next game.
It never substitutes an OK, lobby Battle, purchase, or reward button. Unrecognized
screens keep waiting without input; Stop/Esc and dry-run disable automatic requeue.
Close an existing monitor before opening another one. Use `--dry-run` on a direct
monitor command for observation-only decisions.
Windows viewport-aware sizing and the compact layout prevent preview wrapping.
The preview column fits the frame's aspect ratio instead of taking half the
window, returning unused width to analysis. Inline rendering uses four quadrant
samples per cell with a best-fit foreground/background pair, doubling horizontal
sampling versus the previous half blocks. It remains limited by terminal cells,
not a full-pixel image. A smaller terminal font increases visible detail.
`v` toggles the preview; `Esc` or explicit Stop still pauses autoplay immediately.
Invalid model outputs, configuration mismatches, unconfirmed/failed gestures, and
unrecoverable capture errors remain safety stops and require review before resuming.
The analysis column keeps input status, your elixir, hand, board readings, measured
latency, the selected action, and scrolling events. Decorative network diagrams,
candidate-score panels, and the permanently unknown opponent meter are removed.
Training progress appears only while work is active; `?` opens the full controls.
The footer shows `m model` for saved-checkpoint selection and `t train` for the
training options form, including in compact layouts. Pause autoplay before
submitting training; the default device is `cuda:0`.

The offline simulation training backend and saved checkpoints remain available.
Pause automatic play before starting training.

Inside the terminal (`:` opens commands):

```text
sim-train 5000 4000 42 cuda:0
sim-runs
```

The new network actually consumes `encode_board()` features: global/tower state,
card properties and unit embeddings, spatial attention, GRU sequence memory, legal
action masks, and a terminal-outcome value head. Checkpoints and split datasets are
under `workspace/board-runs/`, separate from the existing replay models.
Each generated game stays wholly in one seed-locked split, including both players'
perspectives. Validation selects the checkpoint; distinct rollout seeds evaluate it.
Opponent hand and elixir are never policy inputs.

**Research boundary:** sandbox v2 adds approximate projectile travel, target retention,
unit collision, Cannon and optional overtime. Card statistics, pathing and king
activation remain unverified approximations; evolutions and abilities are unsupported.
The existing `sim-train` path remains scripted imitation plus simulator-outcome
regression, and its `board-runs` checkpoints remain simulation-only. The separate
`train-competitive` path implements neural league reinforcement learning and optional
reviewed expert imitation. Simulator wins are not live wins or professional-level
evidence. Simulator/rules hashes intentionally reject old v1 sandbox checkpoints
under v2; their files are preserved, but they require the old runtime or retraining.
The broad replay corpus remains separate because it cannot supply missing board-state
ground truth.

## Live Autoplay

```powershell
.\start-live.ps1
```

Both launchers select the configured Transformer
(`all-transformer-20261209-000940-7eac4a/best.pt`) with the current saved deck profile.
See [Tandem Positioning](POSITIONING_TANDEM.md) for the optional placement specialist;
these results do not establish live playing strength. The live launcher connects
MuMu instance 0 and shows the preview **inside PowerShell**. It explicitly requests one
built-in Training Camp match and research autoplay in the permitted environment you
confirmed. The reviewed practice path never selects trophy matchmaking. Inputs turn on only if
the current battle, calibration, hand, elixir and frame-freshness checks pass.
The terminal starts automatic play when saved operator permission
matches the selected MuMu instance, unless explicit dry-run mode was requested.
`Space`, `: start`, and startup `--autoplay` enable
continuous automatic play: the capture worker starts a session and arms only when
the battle, hand, elixir, calibration, and frame-freshness checks pass. Menus and
result screens receive no gameplay gestures. Each later recognized battle starts
a new session, without another button press. While autoplay is active, a visible
Play Again button on a corroborated result screen is tapped once. The tap uses its
detected position, requires two distinct fresh frames, and cannot overlap another
gesture. Stop during recognition cancels it; failed taps pause without retry.
Initial OCR may be slow; subsequent frames must visually match both the button
and result-label patches before the normal 500 ms input deadline permits a tap.
The one-tap guard resets only after a fresh valid battle, not a loading screen or
Stop/Start. This repeats the mode offered by Play Again; it does not navigate the
lobby or select a different matchmaking mode.
Automatic session start preserves the fresh frame's existing perception state.
This retains overtime continuity through card-dealing animations; an incomplete
hand still blocks input. Actual nonbattle transitions and explicit new dry runs
reset perception. The fix was verified by replaying recorded faults 370 and 419
with the pinned vision models, plus a deployment/confirmation regression test;
recorded-frame replay is not a live reliability or perception-accuracy benchmark.
Tower HP uses the original calibrated crops plus reviewed alternate label
positions for opponent tower skins. Accepted crops must agree and values need
two-frame confirmation. The starter profile no longer assumes every tower has
1400 maximum HP: maxima remain unknown across levels. Missing or conflicting
readings remain `?`, never assumed zero.

`Space` pauses/resumes this mode, including while waiting for a battle. `Esc` stops
input and pauses automatic play; recognition alone cannot override it. Recovered
capture transport failures resume automatic play only if it was active before
the failure and no Stop, Pause, or configuration change intervened. Fresh-frame
and battle checks still apply. Continuous play stays activated through capture
timeouts and retries with a capped two-second backoff; it does not switch to
`PAUSED`. A frame that expires during automatic re-arming waits for the next
fresh capture instead of terminating the worker. A delayed confirmation enters `AUTO WAIT`,
retaining the pending action and start intent instead of requiring another Start.
Late visual evidence resumes play automatically. If three fresh post-timeout
frames spanning at least half a second show the original hand unchanged, with
no observed spending and no gesture still running, the unused play is recorded
as `not_applied` and the policy replans.

An unresolved confirmation cannot indefinitely hold a readable battle: after
eight seconds from dispatch, three fresh, aligned readings of the same complete
hand and verified elixir value, spanning at least half a second with no gaps over
one second, allow replanning. The gesture must have finished and the normal
runtime checks must pass. The old action remains `unconfirmed`, gains a
`fresh_current_state` recovery record, and is not entered into confirmed action
history or replayed. The next action is newly inferred and checked against the
current board. Invalid readings reset this recovery streak.

Unknown screens retain pending evidence; a recognized menu ends that match and
automatic play waits for the next recognized battle. Detected deck mismatches
also retain continuous-play intent and pending action evidence: unknown cards
block new gestures, but a matching hand resumes play without another Start.
Device/calibration mismatches, explicit configuration changes, unexpected
perception/inference errors, Stop and Pause still halt input.
`: auto`, `: autoplay`, and `: autoplay-when-ready` remain compatibility aliases
for `: start`. There is no separate autoplay toggle or popup. Start never silently
falls back to dry-run; missing instance-specific permission produces a text error.
Use `: dry-run` or launch with `--dry-run` to prevent automatic arming.
Use `python -m royale` for the unconnected monitor.
`v` toggles the inline preview. A separate native window is optional with
`--preview-mode native`; it is no longer the default. This read-only display does
not arm gameplay.
The terminal preview redraws at most twice per second; capture and input checks
run independently, with cached true-color styles to reduce rendering overhead.
Capture uses the local ADB server's raw screenshot stream without launching a
new `adb.exe` per frame. It still targets only the manager-verified MuMu instance;
unsupported servers retain the subprocess compatibility path. Transport failures
disarm immediately; recovery can resume only previously active continuous autoplay
after the checks described above. `CAP` and `VISION` show measured stage times in
milliseconds; the gesture freshness limit remains 500 ms from capture request start.
Reviewed result and menu screens are distinguished from active battles.
`AUTO WAIT` means automatic play is enabled but no valid battle is available;
`PAUSED` means recognition cannot start play. The `: practice` command can open
one Training Camp match via the reviewed menu path. It disarms gameplay and restores
automatic play only after successful navigation if it was not paused. A paused
mode stays paused. This command never selects trophy matchmaking.

## Cards And Decks

The live all-deck AI catalog contains **123 base cards (including all eight
champions), 45 evolutions and 18 heroes**, checked on 2026-12-08. All 186 identities
are present in the installed `all-bc-20261207-233656-3bf2c1` checkpoint. Card
configuration, costs, deployment rules and board assistance are no longer
restricted to the starter deck. The separate sandbox/competitive checkpoints
still have their own supported mechanics and vocabulary; a catalog entry does
not make those models trained or validated for it.

After changing the in-game deck, press **`d`** in the monitor and enter the eight
cards. Base IDs use `goblins`; evolution slots use `knight-ev1`; hero slots use
`goblins-hero`. A base card and its upgraded forms share one deck slot. The editor
preserves arena calibration, updates costs/spells, saves the profile, clears stale
observations, and leaves autoplay paused. Verify the deck, then `Space` resumes.
The full deck is never guessed from the four visible hand cards.

The learned reader also collects repeated, confident card identities during each
battle, including the `Next` preview when `next_card_region` is calibrated. Once
all eight distinct cards have been seen, **`d`** prefills that detected deck, or
**`:deck sync`** saves it directly and leaves inputs paused. Review evolution/hero
forms before resuming: base art alone cannot reveal an unseen equipped upgrade.
Partial, conflicting, stale, or model-incompatible decks cannot be synced. To
finish detection while inputs are blocked, cycle cards manually in a permitted
test battle, or enter the deck yourself. No unseen slot is filled from the old deck.
An asterisk in `HAND` (for example `skeletons*`) means recognized but not configured.

`Deck reading uncertain` is a recoverable warning during continuous autoplay,
not proof that the deck changed. Autoplay stays in `AUTO WAIT` until a matching
hand is verified; it does not rewrite the saved deck. If the deck really changed,
update it with `d` or `:deck sync`, then resume with `Space`.

Equivalent commands (`:` opens commands):

```text
cards goblins
cards -hero
cards -ev1
deck
deck sync
deck replace fireball goblins
deck goblins-hero,knight-ev1,archers,arrows,giant,mini-pekka,minions,musketeer
```

The recorded Goblins and Skeletons failures were out-of-deck rejections, not
failures to recognize their art. Such mismatches name the card and show detection
progress or direct you to the deck editor. Retained calibration prototypes for removed cards no longer prevent a
profile from loading. Hand recognition groups base/evolved/hero art by card family
while preserving the configured form token for the policy. It still requires the
original similarity, ambiguity-margin and two-frame checks.

Install the pinned visual models and the missing public artwork references:

```powershell
python -m royale.learned_vision install --all-cards
```

The supplemental catalog adds 22 missing identities, including the newer heroes,
Ronin and Minion Giant, with source URLs, image hashes, the embedder hash and an
integrity-checked embedding archive. These are public art references, **not**
reviewed live-frame calibration or a perception benchmark. Live inference is
offline. New forms do not add new classes to the pinned 110-class unit detector.
Ability taps still require a calibrated button, verified ready state and an
observed active unit. Evolution activation/cycle state is not invented. Mirror
waits without observed copyable own-play history and uses the copied cost plus
one and its deployment rules; Spirit Empress uses its resource-dependent cost.
General board assistance is engineered research logic, not verified mastery of
every card mechanic.

## Board Inspector

Press **`g`** to toggle the compact read-only board column between the log and
MuMu preview. No extra window opens. Start all three columns with inputs off:

```powershell
python -B -m royale monitor --instance 0 --profile mumu-starter-900x1600 --preview --board-preview --dry-run
```

Use your own calibrated profile ID if different. A compatible installed model is
still required for decision proposals. The inspector itself never starts gameplay,
changes a model/profile, or sends gestures.

The arena uses blue for own units and red for enemies, with short unit labels
and tower HP (`?` when unreadable). Unit health is not tracked or displayed. Dotted trails show a
one-second motion estimate. A yellow `X` marks the proposed placement, with a
blast outline for Arrows/Fireball. A number replaces units sharing the same display
cell. Hover over the board for the brief legend and tower-HP coverage count.

The `LIVE`, `WAIT`, or `STALE` heading shows whether the board is current.
Stale frames (over 500 ms), unrecognized battles, and decisions from another frame
hide action markers. The layout resizes with the terminal; `g` hides the board and
`v` hides the MuMu preview independently. Neither toggle changes input permissions.
`Esc` still stops/disarms gameplay. Full evidence remains in recorded observations,
without an extra on-screen report.

![Log, compact inline board, and MuMu preview in one terminal window](docs/images/board-inspector.png)

### What Reaches Decisions

- Unit detectors no longer truncate observations to 32 detections. The tracker,
  inspector, and engineered tactics retain all accepted detections.
- Live unit-health estimation is disabled. The learned detector skips unit-bar
  scanning; fallback detectors use colored markers only for team/position evidence.
  Tower-health OCR remains enabled.
- With `policy_strategy: board_assisted`, observed units, tower HP, positions and motion
  feed tactical selection and positioning alongside the replay model's prior.
- Replay neural checkpoints consume deck/history/time, not unit tensors. Existing
  board neural checkpoints retain their compatible 32-entity input shape. Their
  live unit-HP channel is explicitly unknown, not full health. Simulator HP remains
  available for offline training. Coverage reports show any omitted entity count.
- Observations include `board_coverage`; replay decisions include `board_input`
  and supported spell decisions include `spell_forecast`. Existing session
  recording preserves these fields for inspection and reviewed-data collection.

#### Tower Finishing And Model Advice

The MuMu profile enables `tower_finish_strategy: conservative` and
`model_advice_weight: 2.0` (range 0 to 3). Other profiles retain reviewed-only
damage and a zero advice bonus unless configured.

- Tower finishing takes priority over ordinary plays. Valid, positive enemy tower
  HP and a legal, affordable tower-center cast are required. Prefer the cheapest
  single-spell finish; prioritize a king-tower finish over a princess tower.
- `spell_tower_damage` remains the authoritative reviewed damage override. When
  empty, conservative mode estimates Fireball/Arrows damage from the configured
  level, using level-11 references of 159/75, 10% level scaling, a 5% margin and
  rounding down. Unknown/out-of-range levels use the card's minimum level, not
  tournament level. These are labeled estimates, not measured in-game damage.
  With the current unknown Fireball level, its conservative threshold is **70 HP**;
  Arrows at level 1 uses **27 HP**. Set reviewed damage for less conservative finishes.
- An affordable Fireball/Arrows combo requires both cards in hand, enough visible
  elixir for the whole plan, sufficient clock time, known spell timing and no
  urgent defensive threat. Only one cast is dispatched; its impact and updated
  tower HP are awaited before deciding again. Tower-finishing aims are not moved
  by the placement specialist. Reviewed values for other spells still work,
  but absent timing estimates cannot certify their arrival before time expires.
- Advice uses probability summed across each card's legal tiles, not its best
  tile alone. A bounded bonus gives preferred cards more influence. A recommendation
  with at least `model_advice_min_probability: 0.4` conditional card probability
  and 50% play-gate probability can add a new safe troop/building proposal.
  Confident Fireball advice can also target a single valuable, impact-validated
  support troop. Empty-ground spells and unverified tower chip are still excluded.
- Urgent defense, legal hand/elixir checks, recent-action waits and ranged safety
  remain active. Confident model WAIT recommendations are honored on quiet boards
  below nine elixir. An unusable recommendation does not suppress all fallback plays.

Decisions record `model_advice` and `tower_finish`, including damage assumptions
and combo costs. Session metadata records the settings for reproducibility.
Restart the monitor after source/profile edits; an already running process does
not hot-reload Python code. Existing placement mode/checkpoint choices are preserved.

Damage reference snapshots: [June 2026 spell changes](https://supercell.com/en/games/clashroyale/blog/release-notes/june-balance-changes-2026/)
and [September 2026 Fireball change](https://supercell.com/en/games/clashroyale/blog/release-notes/september-balance-changes-2026/).
Patch-specific, reviewed in-game damage should take precedence over these estimates.

This is a **visible-state reconstruction and motion forecast**, not a full-fidelity
combat simulator or a measured improvement in win rate. The pinned detector has
110 classes, not guaranteed coverage of every current card/form or occluded unit.
Only tower health is read from live frames. In-flight projectiles are not
detected; forecast positions do not model collision, retargeting, damage, deaths or
special mechanics. The existing isolated sandbox remains a separate approximate
combat simulator. Missing king-tower calibration, unread tower HP and encoder overflow
are reported instead of declaring the board complete. Broader learned board
reasoning still needs reviewed live-board/action labels, training and held-out
evaluation; no checkpoint is silently retrained or promoted by this feature.

## Keys

| Key | Action |
| --- | --- |
| `Space` | Start/stop continuous autoplay using saved instance-specific permission |
| `.` | One decision |
| `Esc` | Stop + disarm and pause automatic play, including inside dialogs |
| `c` | Connect local MuMu |
| `m` | Select a saved policy |
| `d` | Edit the current eight-card deck, including heroes/evolutions; leaves inputs paused |
| `t` | Train generally across the prepared all-deck corpus on CUDA |
| `k` | Calibrate a frozen frame |
| `x` | Cancel the active worker |
| `v` | Toggle preview inside PowerShell |
| `b` | Toggle terminal-cell preview |
| `g` | Toggle the inline CV board between the log and MuMu preview |
| `:` | Enter a command |
| `?` | Commands |
| `q` / `Ctrl+C` | Disarm and exit |

`.` evaluates one decision and may dispatch it if input is already armed; use
an explicit dry run when inspecting decisions without gameplay input.

## Commands

Inside the monitor:

```text
instances
connect 0
prepare
train bc 10000 42 cuda:0
models
model 1
profiles
profile 1
start
evaluate
export
```

MuMu's manager supplies the instance's port automatically. `connect` alone selects
the only running MuMu instance; with multiple instances, use `connect INDEX`.
`instances` (or `devices`) lists MuMu guests only. USB phones, other emulators and
unrecognized ports are rejected. MuMu may name its virtual guest "Android Device";
that is still the emulator. No matchmaking is automated. Model/profile changes,
reconnections and Stop always disarm inputs. `practice` navigates the reviewed
Training Camp path once, but does not itself arm gameplay. Unknown screens, changed
button templates and failed transitions stop navigation without retrying input.

Standalone:

```powershell
python -m royale monitor --instance 0 --preview
python -m royale monitor --instance 0 --profile mumu-starter-900x1600 --preview --dry-run
python -m royale monitor --instance 0 --profile mumu-starter-900x1600 --preview --autoplay
python -m royale monitor --instance 0 --profile mumu-starter-900x1600 --preview --autoplay --practice
python -m royale instances
python -m royale diagnose
python -m royale status
python -m royale train --device cuda:0 --steps 2000
python -m royale evaluate all/RUN_ID/best.pt
python -m royale --json status
python -m pytest
```

## Environment

| Variable | Purpose |
| --- | --- |
| `ROYALE_WORKSPACE` | Absolute path for datasets, models, profiles, sessions and exports; defaults to this checkout's `workspace/` |
| `ROYALE_MUMU_HOME` | MuMu installation folder when it is outside the supported standard locations |
| `ROYALE_MUMU_MANAGER` | Explicit path to `MuMuManager.exe` or `mumu-cli.exe` |
| `ROYALE_ADB` | Explicit path to the local ADB executable; target selection still requires MuMu verification |
| `PYTHONDONTWRITEBYTECODE` | Set to `1` to avoid Python bytecode caches during development |

Example for a separate data drive:

```powershell
$env:ROYALE_WORKSPACE = "D:\RoyaleOracle\workspace"
python -m royale diagnose
```

Set environment variables before starting the process. The tool uses MuMu's
bundled ADB over loopback; no USB setup is required. Advanced `--serial` values
must match an endpoint reported by MuMu's manager.

**Launcher detail:** `start-champion.ps1` reads the policy-settings override from
the checkout's own `workspace/policy-settings.json`, even when
`ROYALE_WORKSPACE` redirects Python's artifact directory. When using a relocated
workspace, prefer a direct `python -m royale monitor --model ... --profile ...`
command with explicit references.

The default terminal tool does not import or launch the legacy web server.
Optional web dependencies are available through `pip install -e ".[legacy-web]"`;
the `test` extra also includes them for API regression coverage.

## Calibration

The original local `mumu-starter-900x1600` profile was visually annotated from
real 900x1600 battle frames; it is not supplied by a fresh clone. Its initial
deck was Knight, Archers, Minions, Arrows, Fireball, Giant, Mini P.E.K.K.A and
Musketeer. The current saved profile can differ after deck edits, so always
check it against the in-game deck. This local profile uses pinned learned card
embeddings, a 110-class team-aware foot-position detector, and learned HUD OCR.
Card acceptance requires an absolute similarity threshold, a margin over other
identities, and two consistent frames. Raw similarity is displayed as such, not
misrepresented as a calibrated accuracy probability. Unknown hands produce WAIT.

Install the hash-verified visual models on a new machine:

```powershell
python -m royale.learned_vision install
```

The visual models are from `PBatch23888/clashroyale`, revision
`803deed741b2fa91f6a77a9a336555a0eda8e13c`, published under MIT by Peter Batchelor.
Model hashes, source URL and license text are retained in `workspace/vision-models/`.
They were trained upstream, including on synthetic scenes. Local calibration
checks are not a held-out perception benchmark. Entity boxes are display markers
around predicted feet, not detected object extents. Missing HP remains unknown.
Separate reviewed battle anchors cover the original arena and Training Camp.
A near-match during camera effects additionally requires a high-confidence timer
reading; it does not receive a fabricated perfect anchor score. Reviewed gray-card
appearance samples adapt the embedding catalog to this emulator's rendering.

Press `k`, enter the four visible configured card IDs, then click the requested
corners in the native frozen-frame window. `Enter` accepts the mapping;
`R` resets; `Esc` cancels. Use `profiles`, then `profile INDEX` to load the result.
No touch inputs are sent during calibration.

The interactive wizard creates geometry and appearance templates; it does not
reconstruct every reviewed setting from the original learned-vision profile.
Without an existing profile, it uses the legacy Hog deck from
`royale/contracts.py`, so its four supplied cards must belong to that deck.
Review the full eight-card deck, perception backend and required HUD regions
before attempting live decisions. Installing visual weights alone does not
configure those regions or establish perception accuracy.

The separate validated `arm` command still requires a held-out perception report:

```powershell
python -m royale vision-benchmark PROFILE_ID C:\Data\labels.json
```

The benchmark requires separate recordings, at least 100 battle and 20 non-battle
frames, and reviewed annotations. Synthetic tests do not satisfy this gate.
Existing instance-specific saved declarations are read from
`workspace/operator_authorization.json`; this private file is excluded from Git.
Do not copy another operator's declaration as permission for your environment.
Loading it alone is not an input-readiness check, but connected monitor startup
can use matching saved permission to request autoplay unless `--dry-run` is set.
The `start PERMISSION` command supplies a declaration for the current controller;
it does not persist a new authorization file.

`autoplay` / `--autoplay` is an explicit **unvalidated research mode**, not a promotion
or a claim of reliable gameplay. It resolves the selected card's current hand slot,
sends one gesture to the selected MuMu guest, and requires verified elixir loss
plus two fresh post-action card-slot readings. Hand and resource evidence are
tracked independently, so an animating elixir counter or one unrelated dimmed
card does not hide a verified cycle. Visible conflicts in other slots veto it.
For one-elixir cards, regeneration can hide the entire integer cost: a witnessed
slot animation followed by two complete, agreeing replacement hands and a verified
resource reading can confirm the play without asserting an observed elixir drop.
Ability taps still require observed spending (unless free) and a visible active
unit entering cooldown.
The normal confirmation deadline is five seconds. Continuous play then suspends
input while continuing to collect fresh evidence. After eight seconds it can
retire an unresolved confirmation using the stable-current-state checks above;
this does not certify the original action. One-shot arming still faults without retry. Uncertain state,
menus and stale frames block inputs. A fresh, recognized battle can tolerate up to one second of learned
hand/resource animation by waiting without input; prolonged uncertainty disarms.
Short capture jitter also pauses all input, for at most five seconds since the last
trusted capture. No gesture may use a frame older than 500 ms.
An end-of-regulation banner may pause inputs for up to two seconds when the recent
clock, current timer and four visible cards corroborate the transition. It cannot
dispatch or confirm actions until a fresh battle is recognized again.
During expected post-action hand animation, it waits without sending another move.
Ability taps additionally require a calibrated button and visible ready/alive state.
Capture transport failures also disarm inputs. Continuous play retries capture
until recovery or Stop; other modes stop after three failures. Recovery resumes previously active automatic play once
the normal readiness checks pass. It never enables paused or disabled automatic
play, overrides an intervening Stop/Pause or configuration change, or restores a
one-shot arming request. Continuous recovery preserves unconfirmed gestures for
reconciliation, without sending overlapping inputs. Outside continuous mode,
reconnect with `c` and reload the profile after repeated capture failures.
Experimental actions record synchronized before/after images and observations
under the session's `observations/` directory. Those observations are explicitly
marked as model predictions, not reviewed ground-truth labels.
Two distinct visible result frames are required to record a win or loss.
The result reader watches for up to 60 seconds after battle recognition ends so
crown animations do not exhaust the result check before the OK button appears.
Unknown layouts stay unknown. The result and input-stop reason are saved in the
session and `workspace/exports/latest-live-result.json`. A result after a control
interruption is not evidence of reliable autonomous play, and no win rate is inferred.

## Training Workflows

### All-Deck Replay Policy

Inspect source eligibility and terms first:

```powershell
python -m royale sources
python -m royale.multideck --help
```

The bulk pipeline uses pinned replay sources, some with unresolved underlying
content rights. Proceed only after reviewing those terms and making your own
research-use decision; `--acknowledge-research` is not a license grant.

```powershell
# Optional bulk download, only after the operator's rights review:
python -m royale.multideck download --acknowledge-research
python -m royale.multideck prepare

# Replace DATASET_ID with the prepared dataset ID:
python -m royale train --dataset DATASET_ID --algorithm bc --device cuda:0 --steps 10000

# Replace RUN_ID with the completed run ID:
python -m royale evaluate all/RUN_ID/best.pt --split validation
python -m royale evaluate all/RUN_ID/best.pt --split test
```

Use `--device cpu` on the training command for CPU-only work. The terminal's
`prepare` and the top-level `prepare` command target the broad corpus, not just
the smaller legacy `download --source cochon` subset. Keep validation for model
selection and reserve the test split for final evaluation.

All-deck datasets and runs are stored in `workspace/multideck/`. Fine-tuning,
quality weighting, winner-only selection and spatial-placement experiments have
separate controls documented in [All-Deck Training](ALL_DECK_TRAINING.md),
[Ultimate Champion Training](ULTIMATE_CHAMPION_TRAINING.md) and
[Position Training](POSITION_TRAINING.md). The older Hog-only baseline remains
separate; it is not the default all-deck trainer.

### Simulator Research

This short CPU smoke run does not require replay downloads, an emulator or
reviewed demonstrations:

```powershell
python -m royale --json train-competitive --iterations 1 --games-per-iteration 1 --evaluation-games 2 --duration 10 --overtime 0 --hidden 64 --device cpu
```

For a longer default-v4 experiment:

```powershell
python -m royale --json train-competitive --iterations 20 --device cuda:0
```

The `train-competitive` command defaults to CPU unless a device is supplied.
Without demonstrations, it uses simulator RL and a synthetic tactical-imitation
warmup. Reviewed board demonstrations must be imported separately; replay event
logs are not board-state ground truth. See
[Competitive Development](COMPETITIVE_DEVELOPMENT.md) for the data contracts,
holdout rules and optional PPO/A2C controls.

The `sim-train` terminal command is a different workflow: scripted imitation
and outcome regression, producing simulation-only `workspace/board-runs/`
checkpoints. Competitive training writes `workspace/competitive-runs/`.
Neither route automatically replaces the live replay policy.

The position/any-deck PowerShell training launchers pin historical datasets or
initial checkpoints. They require those local assets and should not be treated
as fresh-clone quick starts.

## Evidence And Limitations

The following are **historical development results**, not results reproduced
automatically by installing this repository. Root-level research reports are
versioned; their referenced raw recordings, datasets and checkpoints remain
local. Links into `workspace/` in older reports therefore require those original
artifacts and will not resolve in a source-only GitHub checkout.

- [Live Validation](LIVE_VALIDATION.md) documents three starter-deck Training
  Camp wins across revisions, alongside losses and interrupted trials. Its
  latest documented win, `session-20261208-030010-a40d87`, had 24 dispatched
  gestures and 23 confirmations; the last gesture remained unconfirmed.
  Those trials used an earlier replay checkpoint, not the current champion
  checkpoint, and do not establish a reliable win rate.
- [Autoplay And Tactical Tests](AUTOPLAY_TACTICAL_RESULTS.md) records a later
  20-session audit with 439 dispatched and 430 confirmed actions, but **no
  evidence-verified outcomes**. No observed win fraction can be inferred.
- All-deck corpus: 458,881 accepted battles, 115,521 deck combinations,
  129,660,689 prepared decisions. Source provenance/permissions remain attached.
- All-deck CUDA training: 20,000 BC steps and 10,000 conservative offline-RL steps.
- Additional Giant-transfer training: 4,000 BC and 2,000 offline-RL steps on 5,342
  battles, retaining the broad corpus's original battle splits. Validation selected
  `all-bc-20261207-233656-3bf2c1/best.pt`; related-deck held-out card accuracy is
  30.0%, with 4.86-tile placement error when the card is correct.
- The transfer test split has no exact starter-deck battles. These metrics do not
  establish exact-deck strength or a live win rate.
- The older Hog-only data/checkpoints remain separate. Use `train-legacy` in the
  terminal or `python -m royale train --scope hog` only to reproduce that baseline.
- The policy is an event-history baseline, not a battlefield-aware competitive player.
- The starter profile enables explicitly engineered board assistance: observed
  threats prioritize counters, visible swarms enable spells, and a Giant push gets
  support. The trained replay policy supplies a prior among legal tactical choices.
  This is a hybrid controller, not a newly trained neural board policy. General
  decks now receive catalog-based tactical assistance as well; starter-specific
  live results do not establish its strength on those decks.
- The monitor reads visible hand, elixir, timer, tower HP and unit estimates.
  Unobserved values, including opponent elixir, remain unknown.
- Real calibrated perception, authorized deployment and completed matches have not
  been certified. Training accuracy is not win rate.

All-deck artifacts are under `workspace/multideck/`. Bulk data comes from the separate
`python -m royale.multideck download` pipeline; sources with unresolved content
permissions require an explicit research acknowledgement and are never described
as rights-cleared production data. Source eligibility is listed with `sources`.

## Development And Tests

Install the `test` extra, then run:

```powershell
python -B -m pytest -ra
```

Tests use temporary workspaces and synthetic fixtures. Coverage includes replay
normalization and split isolation, model training/checkpoint compatibility,
perception behavior, legal actions, ranged deployment, Start/Stop lifecycle,
instance-specific permission, action confirmation, outcome evidence and terminal
layout. CUDA-specific checks are conditional on available hardware; PowerShell
and Windows console tests are platform-specific.

For focused input-lifecycle checks:

```powershell
python -B -m pytest tests/test_start_stop_autoplay.py tests/test_action_confirmation.py tests/test_ranged_safety.py
```

Passing tests is software regression evidence, not a live perception
certification or competitive benchmark. Historical test counts in research
notes belong to the revisions at which they were recorded.

When contributing, keep synthetic and real evidence clearly separated, preserve
existing dataset/checkpoint lineage, and add regression coverage for changes to
input gates. New models should remain opt-in until their evaluation is reviewed.
Do not silently promote a simulator score into a claim about live performance.

## Repository Hygiene

`.gitignore` excludes:

- The entire local `workspace/`, including downloaded data, trained weights,
  calibration, operator declarations, sessions, logs and exported captures.
- Python environments, bytecode, packaging output and test/tool caches.
- Runtime logs, temporary files, interrupted downloads and `.screenshots/`.
- Model/data binaries exported outside `workspace/`.
- Environment files, common private-key files and machine-specific editor state.

Research notes and selected root-level JSON benchmark reports are intentionally
retained as project history, not treated as disposable logs. The original design
brief remains under `context/`.

For local cleanup, close the monitor and workers before deleting files they
may be writing. Python cache directories, abandoned temporary screenshots and
finished workers' `worker.log` files are disposable. The global
`workspace/events.jsonl` is the monitor's event feed and is recreated as needed;
do not remove it while the monitor is using it.

Do not indiscriminately delete `*.jsonl`: replay event files are training data,
and per-session `events.jsonl` files support action-confirmation audits and
scorecards. Likewise, checkpoints, calibration templates, source manifests,
recorded observations and outcome images are research assets, not caches.
Back them up separately; a Git clone does not restore ignored files.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No model/profile after cloning | Expected for a source-only checkout. Train or restore compatible local assets and pass your own IDs. |
| Champion launcher cannot find `best.pt` | Its default is a historical local run. Use a direct monitor command with your own `all/RUN_ID/best.pt`. |
| MuMu manager not found | Set `ROYALE_MUMU_HOME` or `ROYALE_MUMU_MANAGER`, then run `python -m royale instances`. |
| Multiple running MuMu instances | Select `--instance INDEX`; the tool does not guess between guests. |
| CUDA unavailable | Run `diagnose`; verify the driver and PyTorch wheel, or select `--device cpu` for supported commands. |
| Start needs saved permission | Use a truthful `start PERMISSION` declaration for the connected instance, only where automation is permitted. Do not copy private permission files. |
| `AUTO WAIT` | Autoplay is active and waiting for valid battle input. On a recognized result screen it taps Play Again once; absent or unreadable buttons require manual navigation. |
| `PAUSED` | Recognition cannot resume input. Review the state before explicitly pressing Space or Start. |
| Deck mismatch or uncertain reading | Confirm all eight configured cards with `d`; use `deck sync` only after all eight identities are observed. |
| Old sandbox checkpoint rejected | Check simulator/rules version. Use its original runtime or retrain; do not bypass compatibility checks. |
| Terminal preview is coarse | It is rendered in terminal cells. Reduce font size or use the optional native preview. |
| Bulk preparation reports missing sources | Download the required bulk sources after rights review; the small legacy download is not the complete all-deck corpus. |

For uncertain runtime behavior, press `Esc`, inspect telemetry and use
`--dry-run`. Do not weaken freshness, legality or confirmation gates to make an
unreadable battle produce input.

## Further Reading

| Topic | Documents |
| --- | --- |
| Active policy and placement | [Champion Rollback](CHAMPION_ROLLBACK.md), [Ranged Positioning Fix](RANGED_POSITIONING_FIX.md) |
| Controls, tactical experiments and audits | [Autoplay And Tactical Tests](AUTOPLAY_TACTICAL_RESULTS.md) |
| Live observations and capture performance | [Live Validation](LIVE_VALIDATION.md), [Capture Performance](CAPTURE_PERFORMANCE.md) |
| Broad replay training and quality | [All-Deck Training](ALL_DECK_TRAINING.md), [All-Deck Results](ALL_DECK_RESULTS.md), [Quality Results](ALL_DECK_QUALITY_RESULTS.md) |
| Winner-only training | [Ultimate Champion Training](ULTIMATE_CHAMPION_TRAINING.md), [Training Upgrades](ULTIMATE_CHAMPION_UPGRADES.md) |
| Board-policy research | [Competitive Development](COMPETITIVE_DEVELOPMENT.md), [AI Improvements](AI_IMPROVEMENTS.md), [Model Upgrades](MODEL_UPGRADES.md) |
| Position and any-deck experiments | [Position Training](POSITION_TRAINING.md), [Any-Deck Board Policy](ANYDECK_BOARD.md) |
| Alternative state-access investigation | [Non-CV Investigation](NON_CV_INVESTIGATION.md) |

Older reports describe their own experiments and historical defaults. Use this
README, the current launch scripts and your actual local settings to determine
what is selected now.

## License And Attribution

The project is distributed under the [Apache License 2.0](LICENSE).

Third-party datasets, model weights, game artwork and other upstream assets have
their own licenses and usage conditions; this project's license does not grant
rights to them. The pinned visual models are credited in
[Calibration](#calibration), and the installer preserves their upstream license
and hashes locally.

Clash Royale and MuMu are third-party products. This is an independent research
project, not an official Supercell or MuMu product, and it does not provide an
exemption from their terms or account restrictions.
