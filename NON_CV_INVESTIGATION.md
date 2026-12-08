# Non-CV State Sources For Clash Royale

Tested: 2026-12-08 UTC. Evidence: [NON_CV_PROBE_RESULTS.json](NON_CV_PROBE_RESULTS.json).

## Bottom Line

There are alternatives to computer vision, but **no working replacement for live
unit positions and health was established on this installed client**.

The strongest full-replacement design is a structured feed from the game engine
in an environment where instrumentation is permitted. Network decoding is a
possible research route, not a ready-made state API: it may provide commands
rather than continuous unit state, requiring an exact compatible simulation.
The contents of this client's game traffic were not decoded in these experiments.

For the unchanged official client, retain CV until another source passes
controlled battle validation. Do not substitute packet counts, deployment
coordinates, or approximate simulator predictions for observed health.

## What Was Actually Tested

- MuMu instance 0, verified through MuMuManager, at `127.0.0.1:16384`.
- Android 12, x86_64; `com.supercell.clashroyale` version `17.456.261206`.
- Game process 3383, application UID 10046. ADB shell UID 2000, not root.
- The saved survey ran from `06:23:42.959` to `06:23:50.607` UTC, following initial
  exploratory probes.
- Three accessibility and application-socket samples were collected.
- A context screenshot showed the home screen. **No active-battle validation was
  performed.** The foreground activity was `com.supercell.titan.GameApp`.
- No taps, match starts, app restarts, proxy changes, certificates, root changes,
  process attachments, memory reads, or packet injection were performed.
- Temporary UI XML files were removed after reading. The helper script and
  context screenshot remain outside the project in the Windows temporary directory.
- Raw log messages were not saved; only tag counts and keyword-match counts were
  exported. The JSON contains local socket metadata, not account credentials.

| Experiment | Observed result | What it establishes |
| --- | --- | --- |
| Android accessibility / UIAutomator, three samples | Each returned four full-screen nodes: FrameLayout, LinearLayout, FrameLayout, View. Zero text and zero content descriptions. Mean dump time 1,969.65 ms. | No semantic game elements exposed on the sampled screen. Appium/UIAutomator cannot manufacture troop objects absent from this hierarchy. Battle accessibility remains untested. |
| Android render-surface listing | Clash Royale renders through a SurfaceView. | The window compositor exposes surfaces, not a list of game units or their HP. |
| Application-owned network sockets | UID 10046 had established TCP connections to remote ports 9339 and 443 in all three samples. No application UDP sockets appeared in those samples. | Confirms live connections belonging to Clash, not merely unrelated emulator traffic. Does not establish the application protocol or its contents. |
| Port 9339 socket counters | Between the first and last counter readings, `bytes_acked` increased from 14,358 to 14,414 and `bytes_received` from 525,357 to 525,380. | Traffic continued while on the home screen. Byte counts cannot be mapped to positions or HP from this evidence. These are TCP counters, not decoded game messages. |
| Bounded header-only packet capture | `tcpdump` exists, but opening the capture interface returned `Operation not permitted`. | Capture is unavailable at the current ADB privilege level. No packet payload, encryption scheme, message schema, or decryption feasibility was tested. |
| Standard app debug access | `run-as com.supercell.clashroyale id` returned `package not debuggable`; package flags lacked DEBUGGABLE. | No standard debug-app route. This does not prove MuMu cannot support root or other instrumentation; neither was attempted. |
| PID-filtered retained log samples | No matches for health, hitpoints, hit_points, hp, troop, entity, position, battle, or damage. The final bounded survey returned eight lines, including a log marker. | No usable state feed found in the sampled log tail. Not proof that all game logs or battle logs lack useful data. |
| App external files directory | `/sdcard/Android/data/com.supercell.clashroyale/files` contained only `.` and `..`. | No exported state/replay file in this directory at the time. Private app storage was not inspected. |
| Installed MuMuManager help | Provides instance management, ADB, shell, configuration, and control commands; no game-entity query advertised. | MuMu control interfaces are not themselves a Clash state API. This was not an exhaustive SDK audit. |

## Alternatives And Tradeoffs

| Approach | Position and health capability | Practical assessment |
| --- | --- | --- |
| Engine telemetry in an authorized debug/test build | Can export entity ID, team, world position, current/max HP, and simulation tick directly. | Best full replacement when the engine is under our control. No compatible feed is presently available from this installation. |
| Read-only native memory inspection or runtime instrumentation | Potentially reads the client's local entity state. | A plausible route for the actual client, but version-specific and potentially disruptive. Requires finding and validating layouts/functions, consistent snapshots, entity lifetimes, and coordinate transforms. Not tested; account/terms implications and permission boundaries must be reviewed before changing the environment. |
| Decoded game network stream | Potentially yields state updates or deployment/action events. | Transport capture, protocol decoding, and any payload protection are separate problems. If only events are transmitted, exact positions/HP additionally require matching initial state, rules, timing, and randomness. Packet capture alone does not replace CV. |
| Replay events plus deterministic reconstruction | Deployment positions and times can seed a simulation. | Useful offline. Not exact live state unless the event stream is complete and the simulator matches the actual client patch and mechanics. Our current sandbox is explicitly approximate. |
| Official battle-log / replay APIs | Public results, decks, and some tower-health result fields; replay data may support offline event analysis. | No live entity/HP source was validated. Final tower HP is not a time series of troop HP. No authenticated API requests were made. |
| Graphics / draw-call inspection | May expose sprite geometry and health-bar geometry. | Usually still requires interpreting visual primitives, associating objects, and handling batching. More invasive than screenshots and not automatically a semantic state feed. Not tested. |
| Accessibility, logcat, or exported files | Only fields the app explicitly exposes. | Low-cost probes produced no usable state source here. Do not invest in a large Appium layer on the assumption it can see individual troops. |
| Hybrid state estimation | Tracks/predicts units between occasional visual observations. | Practical way to reduce CV frequency, not eliminate it. Health remains estimated unless observed or supplied by a validated source. |

## Project-Specific Implications

The policy is not inherently tied to screenshots.
[The board encoder](file:///C:/Users/James/Desktop/cursor/cr-oracle/royale/board_state.py)
already consumes structured entities with `track_id`, `card`, `team`, `tile`,
`health_fraction`, `velocity`, and `confidence`. A validated non-CV source could
be adapted to this representation. Absolute HP/max HP should be retained in the
source record, with `health_fraction` derived for the existing policy.

[The local simulator](file:///C:/Users/James/Desktop/cursor/cr-oracle/royale/simulator.py)
already exposes its own exact positions and health through `Sandbox.observe()`,
without images. This is exact only for that sandbox, not for MuMu's Clash match.
Its hand-authored statistics, mechanics, and supported cards make it unsuitable
as an unvalidated exact reconstruction engine.

Metadata inspection of the local IL_Replay Parquet tables found explicit action
columns such as `replay_tick_20hz`, `time_seconds`, `card_key`, `grid_x`, `grid_y`,
and `event_json`. There were no explicit per-tick unit-position or unit-HP columns.
This inspection did not establish everything inside nested JSON payloads.
Deployment coordinates must not be mistaken for a troop's later position.

The existing project PRD excludes official-client memory inspection, interception,
and modification. Those were not added. A broader instrumentation investigation
would need an explicit scope decision and a permitted test environment.

## Recommended Next Experiment

For the unchanged client, the next low-impact check is a **controlled Training
Camp battle**, with autonomous input paused, while collecting accessibility and
PID-filtered logs at known deployment/damage moments. That would resolve the
home-screen limitation of this survey without changing client protections.
It is not yet evidence that either source will work.

For a complete CV replacement, prioritize a **permitted engine telemetry
prototype** over a generic HTTP proxy. Before integration, require:

1. Stable unit IDs, team, position, HP/max HP, tick, and source timestamps.
2. Correct spawn, movement, damage, death, and match-reset behavior in a controlled
   match, with an independent ground-truth comparison.
3. Measured latency below the project's current 500 ms action-freshness limit.
4. Unknown/stale readings remaining unknown; source failure must disarm input.
5. No hidden opponent hand/elixir leaking into the deployed policy.

For network research, the first milestone is simply a legally permitted,
app-scoped capture with readable message framing. The second is determining
whether messages contain state snapshots or only actions. Do not commit to
replacing CV before both questions have evidence.

No live perception backend was changed as part of this investigation.

## References

- [MuMu developer manual](https://www.mumuplayer.com/help/win/developers-essentials-manual.html):
  documents ADB, screenshots, input, and network-proxy configuration. Its existence
  does not demonstrate that Clash gameplay traffic is HTTP or proxy-decodable.
- [Official Clash Royale API portal](https://developer.clashroyale.com/).
- [Public API binding reference](https://pkg.go.dev/github.com/overwolfmobile/go-clash):
  `BattlePlayer` includes tower-hit-point fields; the reference also describes
  replay retrieval. This is third-party documentation, not a verified live feed.
- [Additional API reference](https://clashroyale.readthedocs.io/en/latest/api.html):
  official-API client methods, including player battle logs. Treat wrapper
  documentation as supporting context rather than proof of current endpoint access.
