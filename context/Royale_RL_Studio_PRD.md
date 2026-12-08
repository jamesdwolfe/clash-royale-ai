# Royale Oracle — Product Requirements Document

| Field            | Value                                                                           |
| ---------------- | ------------------------------------------------------------------------------- |
| Product          | Royale Oracle                                                                   |
| Document version | 1.0                                                                             |
| Baseline         | V3 source-trained prototype                                                     |
| Target release   | V4+ end-to-end research agent                                                   |
| Date             | 2026-12-07                                                                      |
| Status           | Proposed engineering requirements; not a release certification                  |
| Target platform  | Windows 11 x64, NVIDIA RTX, MuMu Player Android emulator                        |
| Primary user     | Individual AI researcher / developer                                            |
| Product form     | Local desktop application with GPU training workers and live gameplay dashboard |

> **Core objective:** Build an independently trained Clash Royale-style AI that learns from real replay source data, improves through offline and reinforcement learning, observes a MuMu emulator in real time, chooses its own actions, and executes them in an authorized gameplay environment. The software must expose the entire workflow through a single operator interface. It must not depend on Zilch AI's weights, decisions, service, or proprietary code.
>
> **Use boundary:** The official game prohibits unauthorized bots and automation. Emulator input execution is intended for environments where automation is expressly permitted. The system must not implement anti-cheat evasion, account manipulation, client modification, or access to private game internals. This is a research product, not a promise of competitive performance or permission to automate the official service.

## 1. Executive summary

Royaleoracle is a local-first reinforcement learning laboratory for real-time, partially observable card strategy games. Its intended experience is inspired by demonstrations of Zilch AI: a live match view alongside the AI's perception, action choices, model state, training metrics, and operator controls.

The defining requirement is **source-data-first training**, rather than learning exclusively from a toy simulator. Public replay events are ingested and reconstructed into decision trajectories. An independent neural network is initialized from random weights, trained on those trajectories, refined with conservative offline RL, and optionally improved using high-fidelity simulation and authorized environment experience. A computer vision pipeline converts emulator screenshots into the same observation schema used by the policy during training. A local Android Debug Bridge (ADB) adapter executes permitted gestures and verifies the resulting state.

The existing V3 prototype is a starting point: it contains dataset download and preparation, a small behavior-cloning and offline-RL model, template-based card recognition, a calibrated tile mapper, and a MuMu ADB controller. It does not yet have the observation fidelity, robust closed-loop control, or evaluation evidence required for a strong independent player. This PRD defines the work necessary to close that gap.

## 2. Product goals and non-goals

### 2.1 Goals

- Train a new model from public or otherwise licensed real gameplay records without importing a pretrained gameplay policy.
- Build a reproducible data pipeline that records provenance, source version, game patch, filtering decisions, feature definitions, and train/validation/test splits.
- Provide a shared observation and action contract across replay reconstruction, simulation, and emulator inference.
- Recognize the current battle state from visible emulator frames, including cards, elixir, troops, towers, and timing.
- Select card, legal deployment tile, and timing autonomously, including the decision to wait.
- Execute and confirm gameplay actions through local MuMu ADB in authorized test matches.
- Provide one interface for data ingestion, training, evaluation, live observation, action control, logging, and checkpoint management.
- Measure quality against reproducible baselines; prioritize genuine match performance over misleading action-classification accuracy.
- Support Windows NVIDIA RTX acceleration with CPU fallback for smoke tests and a configurable VRAM budget.

### 2.2 Non-goals

- Cloning Zilch AI's implementation, collecting its private training data, or matching its exact visual design without a reference.
- Claiming a fully faithful implementation of undisclosed game mechanics or a guaranteed win rate, rank, or trophy count.
- Using undocumented client-memory reads, packet interception, anti-detection, client modification, or account credential handling.
- Automating matchmaking or official ladder progression without explicit permission from the service operator.
- Making the approximate V1/V2 practice simulator the sole training source for the production model.
- Supporting every deck, evolution, champion, arena, game mode, platform, or patch in the first release.
- Performing unsafe live exploration or modifying a deployed model's weights during a match.

## 3. Users and core workflows

### 3.1 Primary persona

A Windows desktop user with an NVIDIA RTX GPU and MuMu installed who wants to train and inspect a personal AI model without writing every ML and automation component from scratch. The user can supply local source files, configure a deck, and calibrate a screenshot but should not need to manually edit model code for routine operations.

### 3.2 Main workflow

1. Install and launch the Studio; verify Python, CUDA, disk space, MuMu and ADB.
2. Select a replay source, pin its revision, inspect licensing, and download or import the data.
3. Choose a supported deck and game patch; validate and reconstruct the available trajectories.
4. Review data quality, split counts, missing fields, and coverage before training.
5. Train a randomly initialized policy with imitation learning, then refine it with offline RL.
6. Evaluate the checkpoint on a fixed held-out set; optionally run high-fidelity simulated self-play.
7. Connect to a single local MuMu instance, calibrate it, and load matching vision and policy checkpoints.
8. Observe an authorized match in dry-run mode; compare model decisions against visible game state.
9. Explicitly arm input execution, start the agent, watch its actions, and pause or stop at any point.
10. Save the session results, inspect mistakes, collect authorized training observations, and start a separate retraining job.

## 4. Scope, baseline and priorities

Priority legend: **P0** required for initial end-to-end release; **P1** required for a reliable higher-fidelity agent; **P2** optional expansion. Status describes the inspected V3 package, not completed future features.

| Capability                                       | V3 baseline                                                          | Target priority |
| ------------------------------------------------ | -------------------------------------------------------------------- | --------------- |
| Replay downloader and local import               | Downloader and Parquet ingestion implemented; real source unverified | P0              |
| Data version and patch manifest                  | Partial metadata                                                     | P0              |
| Replay trajectory preparation                    | Limited event-history encoding                                       | P0              |
| Full visible-state reconstruction                | Absent                                                               | P1              |
| Random-initialized behavior cloning              | Implemented; synthetic smoke test                                    | P0              |
| Conservative offline RL                          | CQL-style objective with expected-SARSA target                       | P0              |
| CUDA support                                     | Code path exists; RTX unverified                                     | P0              |
| Checkpoint resume and run registry               | Weights only; no optimizer resume                                    | P0              |
| Held-out evaluation                              | Sampled teacher-action agreement only                                | P0              |
| High-fidelity simulation / self-play             | Absent from V3; optional V2 adapter exists separately                | P1              |
| MuMu local connection and screenshot capture     | Implemented; live environment unverified                             | P0              |
| Hand, elixir and battle recognition              | Template/color heuristics                                            | P0              |
| Troop, tower and timer recognition               | Absent                                                               | P1              |
| Calibrated touch input                           | ADB swipe and basic confirmation                                     | P0              |
| Asynchronous fail-closed control                 | Partial; blocking capture can delay stop                             | P0              |
| Match outcome detection and session logging      | Not complete                                                         | P1              |
| Post-match replay ingestion / policy improvement | Absent                                                               | P1              |
| Multi-deck and patch coverage                    | Fixed-deck baseline                                                  | P2              |

P0 should be described as a **source-trained functional baseline**, not a Zilch-level agent. P1 is required before advertising battlefield-aware autonomous play. All priorities are proposed product decisions, not claims that those features already exist.

## 5. System architecture

```mermaid
flowchart TD
    D[Public or licensed replay source] --> I[Dataset ingestion and validation]
    I --> R[Replay trajectory and state reconstruction]
    R --> S[Versioned observation and action schema]
    S --> B[Behavior cloning from random initialization]
    B --> O[Conservative offline RL]
    O --> E[Held-out evaluation and model registry]
    S --> SIM[Optional high-fidelity simulation]
    O --> SIM
    SIM --> E
    E --> P[Approved policy checkpoint]
    M[Local MuMu emulator] --> F[Frame capture]
    F --> V[Vision and temporal tracking]
    V --> L[Live observation encoder]
    S -. schema contract .-> L
    L --> P
    P --> G[Legal-action mask and execution gates]
    G --> A[ADB input adapter]
    A --> M
    M --> C[Action confirmation and session recorder]
    C --> Q[Quarantined authorized experience]
    Q --> I
    UI[Desktop dashboard] --- I
    UI --- E
    UI --- G
    UI --- C
```

### 5.1 Component responsibilities

| Component             | Responsibility                                                 | Suggested technology                                         |
| --------------------- | -------------------------------------------------------------- | ------------------------------------------------------------ |
| Desktop UI            | Workflow, emulator view, training metrics, status and controls | Python Tkinter initially; PySide6 for richer UI if needed    |
| Job manager           | Launch, monitor and cancel data/training workers               | Python subprocess or multiprocessing                         |
| Data ingest           | Source retrieval, validation and manifest                      | Hugging Face Hub, PyArrow, JSON                              |
| Feature store         | Chunked training trajectories and schema registry              | Parquet / NumPy shards; memory mapping                       |
| Replay reconstruction | Build perspective-correct observations and action labels       | Python; optional crforge adapter                             |
| Vision                | Detect visible cards, units, HUD and track identities          | OpenCV, PyTorch; detector architecture selected by benchmark |
| Learning              | Behavior cloning, offline RL, evaluation, optional PPO         | PyTorch with CUDA                                            |
| Inference             | Temporal encoding, action scoring, masks and uncertainty       | PyTorch, optional ONNX after parity testing                  |
| Emulator adapter      | Local device selection, capture and authorized gestures        | ADB through an isolated worker                               |
| Session store         | Frames, predictions, actions, outcomes and errors              | JSONL, SQLite and image files                                |

The UI must remain responsive while workers train or communicate with the emulator. All worker messages include timestamps, job/session IDs, severity and structured event payloads. The inference worker uses a frozen checkpoint independently of the training worker.

## 6. Functional requirements

### 6.1 Environment setup and onboarding

| ID     | Priority | Requirement / acceptance criterion                                                                                                                                                                            |
| ------ | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ENV-01 | P0       | Windows setup creates a virtual environment, installs pinned compatible packages, and provides a launch script. A clean Windows installation is verified.                                                     |
| ENV-02 | P0       | Diagnostics show Python, PyTorch, CUDA availability, GPU model, available VRAM, disk space and ADB status. A missing CUDA runtime is reported clearly; GPU failure is not silently presented as GPU training. |
| ENV-03 | P0       | Local configuration is validated on startup; corrupt or incompatible configuration produces an actionable error.                                                                                              |
| ENV-04 | P0       | The dashboard supports CPU smoke tests and explicit CUDA device selection.                                                                                                                                    |
| ENV-05 | P1       | Separate inference/training GPU allocation, resource monitoring and configurable concurrency avoid exhausting VRAM during live sessions.                                                                      |

### 6.2 Source data acquisition and preparation

Primary candidate: [VanguardX101/IL\_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay). The previously inspected project documentation reports 252,238 replays, 17,836,160 actions, and approximately 1.89 GB for the published dataset. These are source-reported corpus figures, not locally downloaded or independently audited counts. Not all matches contain the selected deck or sufficient reconstruction information.

| ID     | Priority | Requirement / acceptance criterion                                                                                                                                                                                |
| ------ | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DAT-01 | P0       | Download replay Parquet files from a user-selected pinned source revision or import local files. Show progress, bytes, path, failure and retry status.                                                            |
| DAT-02 | P0       | Record source URL, revision, license/usage review, file hashes, schema version, processing version and import time. Unreviewed sources cannot be promoted to production training data.                            |
| DAT-03 | P0       | Validate record structure, battle identity, deck keys, perspective, timestamps, coordinates, outcomes and duplicate IDs. Quarantine malformed or unsupported records with reason codes.                           |
| DAT-04 | P0       | Report scanned, accepted and excluded battles; action counts; card/deck frequencies; wait/action imbalance; missing data; patch coverage. Fail visibly if no eligible matches exist.                              |
| DAT-05 | P0       | Split by stable battle identifier before extracting decisions. All perspectives/windows from one battle remain in one split. Detect duplicates across source shards. Maintain a locked test set.                  |
| DAT-06 | P0       | Cache trajectories in versioned, chunked files; invalidate caches when the deck, source revision, feature schema or preprocessing changes. Stream large datasets rather than requiring the full corpus in RAM.    |
| DAT-07 | P1       | Reconstruct available troop state from replay events using a validated compatible simulation backend, with uncertainty and reconstruction coverage recorded. Never label invented state as observed ground truth. |
| DAT-08 | P1       | Track chronological and patch-based holdouts and reject unsupported evolution/card mechanics. Quantify simulator/replay divergence on manually verified examples.                                                 |
| DAT-09 | P1       | Import authorized session recordings only after state/action alignment, outcome validation and provenance checks. Keep experimental experience separate from trusted source data.                                 |

Initial development may use the V3 exact-deck filter and a 90/10 training/validation split. The target production evaluation uses 80/10/10 train/validation/test where sample size permits, plus a patch/time holdout. No test data is used for fitting, hyperparameter selection, or confidence-threshold tuning.

### 6.3 Replay and live observation contract

A replay event log is not a complete game-state log. Card placement events can establish who played what and when, but they may omit the initial hand, live unit positions, health, tower damage, and exact resource state. The product must distinguish observed values, reconstructed estimates, and unknowns. Simulator-only privileged information must not leak into the deployed actor.

Proposed structured observation, version `obs-v2`:

| Field                  | Representation                                                                                | Availability rule                                   |
| ---------------------- | --------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| Match time and phase   | Elapsed/remaining seconds, regulation/overtime                                                | Read visible HUD or validated replay reconstruction |
| Own hand and next card | Card IDs, availability, unknown masks                                                         | Vision or reliably reconstructed state              |
| Own deck               | Eight versioned card IDs                                                                      | Configuration / replay deck                         |
| Own elixir             | Estimate, confidence, legal affordability                                                     | Visible HUD or validated resource dynamics          |
| Enemy card history     | Visible card identities, timestamps                                                           | Past observed actions only                          |
| Enemy elixir / cycle   | Estimate with uncertainty                                                                     | Inference, never hidden live ground truth           |
| Units and buildings    | Bounded list or spatial tensor of class, team, tile, health estimate, tracking ID, confidence | Detector/tracker or verified reconstruction         |
| Towers                 | Visible health, position, destroyed flags                                                     | HUD/vision or validated reconstruction              |
| Arena and legality     | Tile coordinates, deployment region, mode                                                     | Shared map definition and calibrated transform      |
| Temporal context       | Recent actions/observations and validity masks                                                | Causal history only                                 |

| ID     | Priority | Requirement / acceptance criterion                                                                                                              |
| ------ | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| OBS-01 | P0       | Document shape, units, normalization, field validity, card ordering, coordinate origin, feature version and missing-value semantics.            |
| OBS-02 | P0       | Baseline V3 and upgraded observations use separate schema IDs and incompatible checkpoints are rejected.                                        |
| OBS-03 | P0       | Replay/live parity tests feed equivalent observations into the encoder and verify matching features and action indices.                         |
| OBS-04 | P1       | Add temporal model memory to handle occlusion, hidden opponent state, card cycling and changing unit positions. Reset memory on each new match. |
| OBS-05 | P1       | Benchmark reconstructed versus visible states; train with realistic missingness and confidence flags to reduce simulation-to-vision shift.      |

### 6.4 Action contract and legal-action masking

The baseline action space contains 4,609 IDs: `WAIT = 0`, followed by eight deck identities × 18 columns × 32 rows. A deployment is decoded as `1 + card_index * 576 + y * 18 + x`, with `x` in 0–17 and `y` in 0–31, own side at the bottom. Validate orientation against known replay and emulator examples before accepting this convention.

The policy selects a card identity rather than a hand slot; the execution layer resolves the current slot at action time. Later variants may factor the policy into wait/play, card, and conditional tile heads or extend actions for abilities. Such changes require new action schema IDs and explicit checkpoint migration.

| ID     | Priority | Requirement / acceptance criterion                                                                                                                                |
| ------ | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ACT-01 | P0       | Round-trip encode/decode every supported action and verify edge tiles and perspective transforms. WAIT is always available.                                       |
| ACT-02 | P0       | Reject absent cards, unaffordable cards, forbidden tiles, unsupported abilities and uncertain screen states. Apply a fresh live mask immediately before dispatch. |
| ACT-03 | P0       | Verify card identity/slot, coordinate transform and frame freshness at execution time; skip rather than guess if state changed.                                   |
| ACT-04 | P1       | Extend legality rules for destroyed towers, spells, troop types, buildings, special deployments and patch-specific constraints.                                   |
| ACT-05 | P1       | Ensure training and inference legality agree for the same known state; when replay legality is unknown, mark it unknown instead of fabricating masks.             |

### 6.5 Independent model training

#### Training stages

**Stage A — Behavior cloning.** Train a randomly initialized policy on source actions with categorical or factorized cross-entropy. Preserve real wait frequency for evaluation; use documented class weighting or balanced sampling during training to prevent a wait-only policy. Report card choice and deployment error separately from exact full-action agreement.

**Stage B — Offline RL.** Refine the policy with outcome-aware conservative value learning. V3 uses a combined behavior-cloning loss, temporal-difference loss with expected-SARSA targets, and a CQL-style log-sum-exp regularizer. The production implementation may retain this as a baseline or evaluate IQL/CQL alternatives. Offline RL must penalize unsupported action estimates and stay near reliable data support. Match outcome is delayed and does not establish that every individual action was optimal.

**Stage C — Optional high-fidelity RL.** Use a verified engine such as crforge for parallel rollouts, masked PPO, curriculum and historical self-play. Source pretraining is the default initialization; simulation supplements rather than replaces source training. Train against fixed scripted opponents, historical checkpoints and held-out strategies. Never mix incompatible engine schemas or import third-party gameplay weights as the independent model.

**Stage D — Authorized experience improvement.** Record observations, confirmed actions, next observations, and verified terminal outcomes from permitted test environments. Review and process the data after matches. Retrain separately, evaluate on fixed benchmarks, and promote only verified improved checkpoints. No automatic mid-match weight updates.

#### Suggested baseline configuration (tunable, not validated performance settings)

| Setting             | Initial value                                                                                          |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| Deck                | Base 2.6 Hog Cycle: Hog Rider, Musketeer, Cannon, Fireball, The Log, Skeletons, Ice Golem, Ice Spirit  |
| Decision interval   | 0.5 seconds initially; benchmark 0.25–1.0 seconds                                                      |
| Optimizer           | AdamW                                                                                                  |
| Learning rate       | 3e-4 baseline; tune on validation                                                                      |
| Batch size          | 128 baseline; configurable by VRAM                                                                     |
| Discount factor     | 0.997 per 0.5-second decision in V3                                                                    |
| Terminal reward     | +1 win, -1 loss, 0 draw                                                                                |
| Intermediate reward | None for baseline; validated tower damage/elixir features only if reliable                             |
| Training seed       | Configurable; at least three independent seeds for comparative experiments                             |
| Model               | V3 13-feature MLP baseline; target temporal encoder with entity/spatial features and actor/value heads |
| Device              | CUDA preferred; CPU diagnostic fallback                                                                |

| ID    | Priority | Requirement / acceptance criterion                                                                                                                                   |
| ----- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ML-01 | P0       | Train from random initialization using real eligible replay trajectories. Log exact source/feature version, seed and architecture.                                   |
| ML-02 | P0       | Support BC-only and BC + offline RL runs and compare both against wait-only, random-legal and frequency baselines.                                                   |
| ML-03 | P0       | Show loss components, sampled decisions, validation metrics, throughput, device, elapsed time and resource usage. Report nonfinite loss and abort safely.            |
| ML-04 | P0       | Save atomic checkpoints with weights, optimizer, training step, schema IDs, seed/RNG state, source manifest and hyperparameters. Resume without losing run metadata. |
| ML-05 | P0       | Keep best/latest checkpoints distinct; support evaluation and promotion to a frozen inference model. Reject mismatched decks or feature/action schemas.              |
| ML-06 | P1       | Add recurrent or attention-based temporal/entity architecture and ablation tests comparing it to the 13-feature baseline.                                            |
| ML-07 | P1       | Add optional simulator PPO/self-play, opponent pool, curriculum, reproducible rollout collection and independent evaluation.                                         |
| ML-08 | P1       | Support approved post-match experience ingestion and retraining with regression checks against fixed prior baselines.                                                |

### 6.6 Computer vision and state tracking

Source event records are not a labeled screenshot corpus. Vision requires its own permitted screenshots or recordings, annotation pipeline and validation. Train an independent gameplay policy from scratch; a generic pretrained visual backbone may optionally be used for perception if its license permits, with this choice documented and user-configurable.

| ID    | Priority | Requirement / acceptance criterion                                                                                                                                   |
| ----- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CV-01 | P0       | Calibrate four arena corners, four card slots, battle anchor and elixir region from a frozen MuMu frame. Save a profile tied to resolution/orientation.              |
| CV-02 | P0       | Recognize the four current card IDs, elixir and battle state; surface confidence and reject ambiguous templates.                                                     |
| CV-03 | P0       | Build a labeled frame test set covering gameplay, menus, overlays, different elixir values, card cycles, animation and resolution changes. Split by recording/match. |
| CV-04 | P1       | Add object detection for supported troops/buildings, team identification and tile projection; add HUD timer and tower-health recognition.                            |
| CV-05 | P1       | Track objects over time with confidence, handle occlusion and avoid duplicate detections. Distinguish missing data from destroyed/dead objects.                      |
| CV-06 | P1       | Display optional boxes, class labels, tile markers, state confidence and predicted action overlays directly over the emulator viewport.                              |
| CV-07 | P0       | Reject stale frames, unrecognized screens, mismatched dimensions and low-confidence critical fields. Do not send input when required perception is invalid.          |

### 6.7 MuMu emulator integration and execution

MuMu is the live gameplay transport, not merely a screenshot viewer. Use its local ADB interface for permitted touch gestures. Ports vary across instances and versions; `127.0.0.1:16384` is a configurable example, not a guaranteed value.

| ID     | Priority | Requirement / acceptance criterion                                                                                                                                                                           |
| ------ | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| EMU-01 | P0       | Discover/connect to an explicitly selected local ADB serial; show connection, authorization, resolution and capture status. Do not broadcast inputs to multiple devices.                                     |
| EMU-02 | P0       | Stream screenshots asynchronously with timestamp and frame ID; use a bounded newest-frame queue to avoid acting on old observations.                                                                         |
| EMU-03 | P0       | Convert calibrated arena tile centers and card slot centers into screen coordinates; preview projected targets and verify them in an authorized test environment.                                            |
| EMU-04 | P0       | Default to dry-run. Require explicit arming and a valid in-battle state before touch execution. Allow one in-flight deployment at a time.                                                                    |
| EMU-05 | P0       | Perform the configured card deployment gesture via local ADB; observe and log subsequent hand/elixir changes. Do not blindly retry unconfirmed actions.                                                      |
| EMU-06 | P0       | Stop dispatch immediately on pause/stop, stale frames, connection loss, menu/overlay, calibration mismatch, uncertainty or action timeout. Cancel queued commands; an already-dispatched gesture may finish. |
| EMU-07 | P0       | Agent never initiates official matchmaking or handles account login. User opens an authorized test match manually.                                                                                           |
| EMU-08 | P1       | Recognize terminal win/loss/draw outcomes and session boundaries; save a match report. Optional continuation is restricted to explicitly authorized test environments and requires operator opt-in.          |

Controller lifecycle:

```mermaid
stateDiagram-v2
    [*] --> Disconnected
    Disconnected --> Connected: Select local device
    Connected --> Calibrating: Configure screen profile
    Calibrating --> Ready: Validation passes
    Ready --> DryRun: Load compatible model
    DryRun --> Armed: Explicit operator authorization
    Armed --> Playing: Valid test battle
    Playing --> Playing: Observe / decide / execute / confirm
    Playing --> Paused: Operator pause
    Paused --> DryRun: Resume observation
    Playing --> Fault: Uncertain or disconnected
    Playing --> Finished: Terminal screen
    Armed --> Ready: Disarm
    Fault --> Ready: Revalidate and acknowledge
    Finished --> Ready: Save session
    Playing --> Ready: Stop and disarm
```

A dry run must never invoke a touch command or advance actual action history as though a hypothetical placement occurred. Proposed and confirmed histories are separate. A confirmed action is not inferred from a successful ADB exit code alone.

### 6.8 Evaluation and experiment tracking

| ID      | Priority | Requirement / acceptance criterion                                                                                                                                                                                   |
| ------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| EVAL-01 | P0       | Evaluate on deterministic validation and locked test data. Report wait/action precision and recall, card accuracy, conditional tile distance, exact action accuracy, illegal-action rate and confidence calibration. |
| EVAL-02 | P0       | Compare identical test data against baselines; prevent aggregate wait accuracy from being presented as win rate.                                                                                                     |
| EVAL-03 | P1       | Evaluate seeded simulated battles against fixed opponents with matched decks and conditions; report wins, draws, losses, sample sizes and confidence intervals.                                                      |
| EVAL-04 | P1       | Evaluate closed-loop authorized MuMu matches separately from simulation. Report recognition failures, confirmed deployments, match outcomes and intervention rate.                                                   |
| EVAL-05 | P0       | Export run manifest and metrics as JSON/CSV, with model hash, dataset split and environment version.                                                                                                                 |
| EVAL-06 | P1       | Compare BC, offline RL and optional self-play ablations; require improvement or documented tradeoff before promotion.                                                                                                |

## 7. Desktop interface requirements

The design is an original dark, compact research dashboard inspired by the requested workflow. The original Zilch demonstration could not be inspected, so pixel-perfect similarity is not a requirement. The default layout targets a 1920 × 1080 Windows desktop and remains usable at 1366 × 768 with scrolling or collapsible panels.

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ ROYALE RL STUDIO | Workspace | GPU/VRAM | Model | MuMu status | STOP         │
├─────────────────────┬─────────────────────────────┬──────────────────────────┤
│ DATA & TRAINING     │ LIVE MUMU VIEW              │ AGENT CONTROL            │
│ Source / revision   │                             │ Dry run / Arm / Start    │
│ Download / import   │     portrait game frame     │ Pause / Step / Stop      │
│ Prepare / inspect   │     optional vision boxes   │ Current hand + elixir    │
│ Deck / patch        │     suggested tile marker   │ Top action candidates    │
│ BC / Offline RL     │                             │ Action confidence        │
│ GPU / batch / seed  │                             │ Last confirmed action    │
│ Train / Resume      │                             │ Live state validity      │
│ Loss / throughput   │     calibration controls    │ Session statistics       │
├─────────────────────┴─────────────────────────────┴──────────────────────────┤
│ Decision timeline | Training charts | Evaluation | Checkpoints | Event log   │
└──────────────────────────────────────────────────────────────────────────────┘
```

| Screen / panel | Required controls and information                                                                                                     |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Setup          | Dependency checks, device selection, workspace directory, diagnostic output                                                           |
| Dataset        | Source revision, local import, download progress, schema summary, accepted/excluded counts, deck and patch coverage                   |
| Training       | Algorithm, model, seed, batch, steps/epochs, learning rate, device, start/resume/cancel, loss and evaluation charts                   |
| Model registry | Checkpoint list, metadata, hash, schema compatibility, best/latest, evaluation, promotion, export                                     |
| Emulator       | Local device selector, live frame, capture latency, calibration tools, overlay toggles, state validity                                |
| Agent monitor  | Dry run, arm, start, pause, single-decision preview, stop, top action scores, selected card/tile, wait rationale and execution result |
| Evaluation     | Fixed benchmark selection, baseline comparison, confusion matrix, placement error, legal-action rate, match statistics                |
| Session review | Frame/action timeline, confirmation state, outcome, error reasons, annotations, export                                                |
| Settings       | Model/data paths, GPU budget, frame rates, confidence gates, logging/retention, calibration profiles                                  |

**Interaction requirements:** destructive actions require confirmation; stop/disarm remains reachable during training and inference; disabled buttons explain unmet prerequisites; every job has a cancellable status; model scores are labeled as scores, not calibrated probabilities unless verified. Display dry-run and armed states conspicuously and never implicitly arm after reconnecting or loading a new checkpoint. The dashboard must not fake live metrics or display unverified GPU/connection badges.

## 8. Data model and interfaces

### 8.1 Proposed repository structure

```text
royale-rl-studio/
  app/                 # desktop UI, state store, workers
  configs/             # deck, game patch, runtime, schema and vision profiles
  data_pipeline/       # source adapters, validation, deduplication, reconstruction
  schemas/             # observation/action definitions and compatibility checks
  models/              # policy and vision architectures
  training/            # BC, offline RL, optional PPO, checkpointing
  evaluation/          # fixed test sets, metrics, match runners
  vision/              # detector, tracker, HUD, calibration
  emulator/            # local ADB, capture, input, confirmation
  sessions/            # recorder, review and authorized experience export
  tests/               # unit, integration, fixtures, Windows acceptance tests
  scripts/             # setup, launch, diagnostics and CLI
  docs/                # PRD, design, setup, operations, model/data cards
  workspace/           # ignored local datasets, caches, models, logs, captures
```

Existing V3 files (`replay_rl.py`, `mumu.py`, `dashboard.py`, `config.example.json`, `smoke_test.py`) can be migrated incrementally. Preserve a baseline reproduction command while introducing new schema versions.

### 8.2 Persistent records

| Record             | Minimum fields                                                                                                                              |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| DatasetManifest    | Dataset ID, source URI, revision, usage/license status, file hashes, schema and processing versions, accepted/excluded counts, split hashes |
| Trajectory         | Battle ID, perspective, deck, patch, time index, observation, validity mask, action, reward, next observation, terminal flag, provenance    |
| TrainingRun        | Run ID, parent checkpoint, algorithm, hyperparameters, seed, device, dataset/split IDs, progress, metrics, status, timestamps               |
| Checkpoint         | Model ID, architecture, weights hash, optimizer state, schema IDs, compatible deck/patch, evaluation references                             |
| CalibrationProfile | Local device ID, resolution/orientation, arena corners, slot rectangles, HUD regions, thresholds, validation result                         |
| LiveObservation    | Session/frame IDs, capture timestamp, time, hand, elixir, entities, confidence/validity fields                                              |
| Decision           | Decision ID, model ID, frame ID, legal mask summary, candidate scores, selected action, execution gate result                               |
| Execution          | Decision ID, dispatch timestamp, mapped target, input status, confirmation status, post-action frame, error code                            |
| MatchSession       | Session ID, model/profile versions, start/end, authorized environment declaration, confirmed actions, outcome, interventions                |

### 8.3 Internal API contracts

These are logical interfaces, not a requirement to expose a public HTTP service.

```python
class ReplaySource:
    def fetch(self, revision, destination): ...
    def iter_battles(self): ...

class ObservationEncoder:
    def encode(self, state, history): ...

class Policy:
    def predict(self, observation, legal_mask, memory): ...

class EmulatorAdapter:
    def connect(self, local_serial): ...
    def capture(self): ...
    def execute(self, authorized_action): ...
    def disconnect(self): ...

class AgentController:
    def start_dry_run(self): ...
    def arm(self, operator_authorization): ...
    def step(self, observation): ...
    def pause(self): ...
    def stop(self): ...
```

All interfaces return explicit status/error information. Input execution must be accessible only through the controller's authorization and validity gates, not from arbitrary UI actions. Use monotonic clocks for latency and UTC timestamps for stored events.

## 9. Non-functional requirements and quality targets

The following are proposed engineering targets to be measured on a reference Windows RTX machine. They are not current benchmark results. Adjust targets transparently if the user's actual hardware or permitted environment cannot meet them.

| Metric                | Proposed target / measurement                                                                                                           |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| UI responsiveness     | Stop/disable dispatch state visible within 250 ms under normal load; no main-thread ADB or training calls                               |
| Capture rate          | At least 5 fresh frames/s during live inference; measure actual sustained rate                                                          |
| Inference latency     | p95 under 150 ms for perception + policy at configured resolution on reference RTX                                                      |
| End-to-end latency    | p95 under 500 ms from fresh observation to dispatch or deliberate wait; confirmation tracked separately                                 |
| Frame staleness       | No dispatch on frames older than 500 ms or outside calibrated profile                                                                   |
| Action legality       | Zero violations in exhaustive supported-action and mocked controller tests                                                              |
| Stop behavior         | No new dispatch after stop/disarm acknowledgment; no automatic rearm                                                                    |
| Hand recognition      | At least 99% exact four-card recognition on accepted held-out frames; report rejection/coverage separately                              |
| Elixir recognition    | At least 95% of evaluated frames within one elixir of human-labeled state; conservative affordability under uncertainty                 |
| Battle recognition    | No false armed input in held-out menu/overlay tests; report sample count and coverage                                                   |
| Placement mapping     | At least 95% of annotated calibration targets within half a tile on the supported profile                                               |
| Troop perception (P1) | Report per-class precision/recall, AP50, team accuracy and localization error; set class-specific thresholds after baseline measurement |
| Checkpoint integrity  | All saved models reload and reproduce reference predictions within defined numerical tolerance                                          |
| Reliability           | One-hour authorized dry-run soak without uncaught crash; report dropped frames and recovery events                                      |
| Evaluation            | Locked test metrics and at least three independent training seeds for comparative claims                                                |

Training speed is not guaranteed. Log decisions/s, GPU memory, CPU utilization, dataset I/O, wall time and effective sample count. Use chunked caches, configurable batch size and a disk-space preflight; allow the user to pause concurrent training when live inference latency deteriorates. Document any mixed-precision settings and verify numerical stability.

## 10. Safety, privacy and operational controls

- Require the operator to confirm that the connected gameplay environment permits automation before arming inputs. This confirmation does not override third-party terms.
- Default to local processing; do not collect account passwords, authentication tokens, player identifiers unnecessarily, or upload captured frames without an explicit export action.
- Restrict ADB endpoints to local devices. Do not expose a remote-control server or bind a management interface to the public network by default.
- Make STOP global and accessible. Fail closed on missing model, schema mismatch, unknown battle state, stale frames, uncertain hand, resolution changes or disconnects.
- Keep official-client protections intact. Do not add evasion, stealth, memory inspection, network interception or client modification features.
- Validate paths and imported files; use trusted checkpoints or safe weight-only loading where supported. Do not execute arbitrary scripts from datasets.
- Log state transitions and dispatch attempts, without storing credentials or unrelated screen content. Provide configurable capture retention, session deletion and export.
- Use human review and held-out evaluation before promoting newly trained models. Never silently replace a running policy.

## 11. Testing and release acceptance

### 11.1 Test strategy

| Layer       | Test coverage                                                                                                                                               |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data        | Real schema samples, malformed inputs, duplicate battles, deck filtering, coordinate/time normalization, outcome perspective, patch handling, split leakage |
| Model       | Seeded training, finite loss, weight updates, action-mask invariants, checkpoint resume, schema mismatch, CPU/CUDA parity within tolerance                  |
| Vision      | Labeled frames from separate recordings, false battle anchors, ambiguous cards, low elixir, occlusion, resolution changes, overlays                         |
| Emulator    | Mocked transport, timeouts, disconnects, local serial selection, frame ordering, mapping, dry-run no-input guarantee, in-flight stop behavior               |
| Integration | Source-to-cache-to-checkpoint-to-live observation pipeline, authorized test gestures, action confirmation, session logging                                  |
| UI          | Start/stop, cancel, resume, error states, unavailable GPU, insufficient data, incompatible checkpoint, reconnect/disarm, responsive controls                |
| Evaluation  | Identical fixed splits, baseline comparisons, model registry integrity, reproducible benchmark report                                                       |

### 11.2 Release gates

**Gate A — Source training validated (P0).** Download or import a pinned real source shard; verify its license/usage conditions and schema; manually verify representative action timestamps, coordinates and outcome orientation; prepare nonempty train/validation/test data with no battle leakage; train on Windows RTX; reload/resume the independent checkpoint; publish actual held-out metrics versus baselines.

**Gate B — MuMu control validated (P0).** On the target Windows/MuMu installation, verify live capture, calibration, card identification and dry-run behavior. In a permitted test environment, demonstrate confirmed deployments, wait behavior, fail-closed response to menus/disconnects/low confidence, and the stop control. Verify that the agent cannot issue queued actions after disarming. No actual official-service test is required or implied.

**Gate C — Battlefield-aware policy validated (P1).** Use a matched structured training/live observation contract, a separately evaluated troop/HUD vision system, validated replay reconstruction, and fixed benchmark opponents. Compare BC, offline RL and optional PPO; demonstrate measurable improvement or document why the candidate is not promoted.

**Gate D — Closed-loop research release (P1).** Demonstrate reproducible authorized test sessions, verified outcomes, intervention logs, reviewable experience export and a separately trained candidate that passes regression tests. Publish limitations and model/data cards.

A release is not called competitive or Zilch-equivalent merely because all smoke tests pass. Such claims would require a defined comparison benchmark and credible measured match results.

## 12. Milestones and implementation order

| Milestone                       | Deliverable                                                                                     | Exit condition                                                    |
| ------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| M0 — Reproduce V3               | Windows setup, source schema and baseline diagnostics                                           | Gate A inputs verified; synthetic and real fixtures distinguished |
| M1 — Reliable source trainer    | Versioned ingest, split integrity, BC/offline RL, checkpoint registry and evaluation            | Gate A passes                                                     |
| M2 — Reliable MuMu controller   | Async capture, calibration, dry-run, gated input, confirmation and stop                         | Gate B passes                                                     |
| M3 — Shared rich state          | Replay reconstruction, temporal state schema, labeled screenshot corpus, perception model       | Offline/live feature parity and perception targets reviewed       |
| M4 — Advanced independent model | Temporal policy, structured source pretraining, offline RL and optional high-fidelity self-play | Gate C passes                                                     |
| M5 — Full research dashboard    | Session review, verified outcomes, authorized experience collection, promotion workflow         | Gate D passes                                                     |
| M6 — Expansion                  | More decks, card variants, patches, arenas and improved training throughput                     | Regression suite and compatibility matrix updated                 |

M1 and M2 can proceed in parallel; M3 is the critical dependency for meaningful battlefield-aware performance. There is no committed duration or promise of a particular rank. Estimate effort after validating real dataset coverage and hardware throughput.

## 13. Risks and mitigations

| Risk                                 | Impact                                                        | Mitigation                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Replays lack full battlefield states | Policy cannot learn reactive defense from event history alone | Validate reconstruction, retain unknown masks, add permitted annotated frames and temporal context         |
| Few exact-deck matches               | Insufficient training diversity                               | Inspect coverage before training; expand supported deck selection or use explicit shared deck conditioning |
| Patch/variant mismatch               | Incorrect costs, mechanics or labels                          | Pin patch metadata; reject ambiguous variants; version card catalog and legality                           |
| Wait-heavy data                      | Inflated accuracy and inactive policy                         | Report action-specific metrics and wait-only baseline; tune sampling and threshold calibration             |
| Offline RL extrapolation             | High scores for unsupported actions                           | Conservative objectives, support constraints and fixed held-out tests                                      |
| Simulator divergence                 | Policies fail when deployed                                   | Compare against verified replay examples; separate simulated and authorized live benchmarks                |
| Vision domain shift                  | Incorrect card/unit state                                     | Held-out recordings, confidence rejection, temporal tracking and recalibration                             |
| ADB latency or disconnect            | Stale or unintended actions                                   | Bounded newest-frame queue, timeouts, no blind retries, explicit stop and disarm                           |
| GPU contention                       | Slow perception or failed training                            | Separate workers, VRAM budget, configurable concurrency and CPU fallback                                   |
| Source or service usage restrictions | Deployment or legal limitations                               | Review licenses and terms, use only authorized data and gameplay environments                              |
| Unavailable Zilch video reference    | Interface differs from desired visual reference               | Original dashboard specification; incorporate screenshots if provided later                                |

## 14. Success metrics

Primary product success is a reproducible end-to-end pipeline: **real source data → independently trained checkpoint → compatible live observation → valid decision → confirmed action in an authorized MuMu test match**.

Measure success at each stage instead of relying on one aggregate number:

- Data: accepted battles and decisions, deduplication rate, deck/patch coverage, valid reconstruction fraction, split integrity.
- Learning: BC and offline-RL losses, play/wait precision and recall, card accuracy, placement error, calibration and improvement over fixed baselines.
- Control: capture and inference latency, valid-state coverage, proposed/confirmed/rejected action counts, erroneous dispatch count, stop compliance.
- Gameplay: wins/draws/losses against named fixed benchmarks with sample size and confidence intervals; tower damage and intervention rate where reliably measured.
- Operator experience: successful clean install, time to first verified training run, checkpoint recovery, readable error messages and reproducible exported sessions.

No win-rate target is guaranteed. Establish measured baseline performance before setting comparative gameplay thresholds. A model that predicts expert actions well may still play poorly in closed-loop battles.

## 15. Known V3 limitations and current evidence

The supplied V3 package documents three passing synthetic smoke tests in a Linux CPU environment: replay-shaped preprocessing and offline weight updates/checkpoint reload; tile mapping/legal masking and mocked ADB swipe; synthetic card template and elixir detection. These are historical package results, not new tests performed while writing this PRD.

The real replay corpus was not downloaded or trained in that environment. Windows UI, NVIDIA CUDA, actual MuMu capture and touch, real data parsing, frame recognition, full match completion and gameplay strength were not validated. The current model uses 13 event-history features, lacks troop/tower perception and has no live outcome feedback. It saves model weights but does not resume optimizer state. It uses a blocking ADB capture path and basic hand-change confirmation, so the P0 controller requirements intentionally improve on its current behavior. The original demonstration was unavailable; dashboard design is a proposed original layout.

## 16. Open decisions and assumptions

| Decision              | Current working assumption                                                          |
| --------------------- | ----------------------------------------------------------------------------------- |
| Operating system      | Windows 11 x64 target; Windows 10 support to be tested if needed                    |
| GPU                   | NVIDIA RTX family; specific model and VRAM not yet provided                         |
| Emulator              | MuMu Player with local ADB enabled; exact version, port and resolution TBD          |
| Primary data          | IL\_Replay candidate, subject to pinned source verification and permitted usage     |
| Initial deck          | Base 2.6 Hog Cycle inherited from V3; change after coverage analysis if needed      |
| Training approach     | BC + conservative offline RL first; optional high-fidelity PPO/self-play afterward  |
| Policy initialization | Random weights, no imported Zilch or third-party gameplay policy                    |
| Vision approach       | Template/color baseline; learned detector and temporal tracker for P1               |
| Runtime UI            | Local desktop dashboard; no external server required                                |
| Test environment      | User-provided environment expressly permitting automation; availability unconfirmed |
| Competitive benchmark | Not yet chosen; fixed reproducible opponents required                               |
| Distribution          | Local source-code project initially; installer/package after Windows acceptance     |

## 17. References and implementation starting points

These are candidate references inherited from the V3 documentation, not newly audited dependencies. Verify their current schemas, licenses, versions and compatibility before integrating.

- Existing project: Royale RL Studio V3 package and `README.md`, `replay_rl.py`, `mumu.py`, `dashboard.py`, `config.example.json`, `TEST_RESULTS.txt`.
- Replay dataset: <https://huggingface.co/datasets/VanguardX101/IL_Replay>
- FirstLight CR / training documentation: <https://github.com/Jaasssoooonnnnn/FirstLight_CR> and <https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training.md>
- Source-replay training reference: <https://github.com/ethan-mcgee/clash-ai>
- Optional simulation engine: <https://github.com/voonhous/crforge>
- MuMu developer manual: <https://www.mumuplayer.com/help/win/developers-essentials-manual.html>
- Android Platform Tools: <https://developer.android.com/tools/releases/platform-tools>
- PyTorch installation: <https://pytorch.org/get-started/locally/>
- Supercell terms: <https://supercell.com/en/terms-of-service/>

***

**Definition of done:** A developer can install the Studio on Windows, acquire and validate permitted real replay data, train an independent GPU-accelerated model from scratch, reproduce its evaluation, connect and calibrate a local MuMu instance, inspect the agent's real-time perception and decisions, safely execute confirmed actions in an authorized match, stop it reliably, and export traceable results. The product documents what it knows, what it estimates, and what it cannot yet do.
