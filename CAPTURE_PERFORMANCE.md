# Capture And Freshness Verification

Measured on December 8, 2026, against MuMu instance 0 at 900 x 1600.

## Changes

- Read raw screenshots through the local ADB server instead of starting an ADB
  process for each frame. Manager-verified MuMu targeting is unchanged.
- The legacy `: autoplay` command queues one bounded request on the capture worker.
  It waits for a fresh, recognized battle instead of checking an aging displayed
  frame at the instant of the click. Escape and faults cancel this one-shot request.
- Disable idle spinning in the vision model thread pools and convert only card
  crops to RGB for hand recognition.
- Preserve recent elixir evidence across an unreadable counter frame. That frame
  remains unknown and cannot permit input. A subsequent accepted reading must
  agree within two seconds; changed values require new confirmation.
- Distinguish unknown elixir from uncertain hand recognition in gate messages.
- Show measured capture and perception latency in the analysis pane.

## Measured Capture

Twenty-two post-warmup samples per backend on the same scene:

| Backend | Median | P95 | Maximum |
| --- | ---: | ---: | ---: |
| Previous subprocess raw | 211.94 ms | 223.84 ms | 224.19 ms |
| New socket raw | 176.14 ms | 188.78 ms | 193.81 ms |
| Socket PNG, not selected | 465.90 ms | 496.74 ms | 518.33 ms |

Raw socket capture reduced median latency by approximately 17%.
PNG was slower and is not the default.

## Native Terminal Check

A 25-second read-only run used the actual PowerShell terminal and inline preview:

- 230 post-warmup UI samples, covering 115 distinct captured frames.
- Displayed frame age: median 277 ms, P95 367 ms, maximum 382 ms.
- No sampled frame age exceeded 500 ms.
- Median capture time: 175 ms; P95: 189.55 ms.
- No gameplay inputs were enabled or sent.

This check was on a nonbattle/result screen. It is not a full-match reliability
test or evidence of improved win rate. Separately replaying the recorded fault
image recognized Fireball, Mini P.E.K.K.A, Arrows, Giant, and 4 elixir after temporal
confirmation; repeated images are not an independent perception accuracy test.

## Subsequent Live Trials

Live testing still encountered a socket capture timeout in session
`session-20261208-025614-097762` at `2026-12-08T02:56:42.347434+00:00`,
after four confirmed plays. Observation recovered at 02:56:43 UTC, but input
remained off. An explicit resume continued that same match, which ended in a
loss. The faster capture path is not fault-proof.

A later fresh match, `session-20261208-030010-a40d87`, won 1-0 with 23 confirmed
plays and no pre-result input interruption. Its sole recorded input stop
corresponds to a visually reviewed Match Over frame. These development trials
are not a capture-reliability or win-rate benchmark.

## Safety

The latest complete automated regression suite passed: **258 tests**.

The 500 ms gesture limit remains measured from capture request start. Timestamps
are not moved forward after processing. Unknown state blocks input. Socket
timeouts/disconnections disarm. Successful capture recovery restores previously
active automatic play through the normal readiness checks, unless a Stop, Pause,
or configuration change intervened. Paused or disabled automatic play and one-shot
arming requests remain off; exhausted retries and other faults require explicit
resume. This recovery behavior is covered by automated tests, not a new live trial.
Training cannot begin while an autoplay request is pending.
