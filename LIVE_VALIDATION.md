# Live Validation

Verified on 2026-12-08 UTC in MuMu instance 0, built-in Training Camp against
Trainer Jonas. The configured player is Doctrine, on the bottom side.

## Final Build

- Visible board: learned hand, elixir, timer, tower HP and team-aware unit estimates.
- Inputs: actual Android-guest gestures, confirmed by observed resource spending
  and two fresh hand-cycle frames. No physical phone or host-game-window input.
- Model: RTX 4080-trained replay policy
  `all/all-bc-20261207-233656-3bf2c1/best.pt`, with engineered starter-deck board tactics.
- Latest complete match: **1-0 win**, **24 dispatched and 23 confirmed plays**.
  The final Arrows gesture immediately before Match Over remained unconfirmed.
- Autoplay armed at five elapsed seconds and stayed enabled until Match Over.
- The result was automatically recorded from distinct frames 743 and 747, then
  visually checked. No gameplay input interruption preceded the end screen.
- Automated regression suite: **258 passed** in 14.82 seconds.

Latest session: `session-20261208-030010-a40d87`.
Completed at `2026-12-08T03:03:14.514753+00:00`.

[Winning result](workspace/sessions/session-20261208-030010-a40d87/observations/000747.jpg)
 | [Match Over stop frame](workspace/sessions/session-20261208-030010-a40d87/observations/000708.jpg)
 | [Session audit](workspace/sessions/session-20261208-030010-a40d87/session.json)

Verified result image SHA-256:
`0820832e4fd739274d3f41e693645e67b8beca27a2fa20521b311dbbed5d63df`.

The controller conservatively logged "Battle screen not recognized; disarmed"
when the battle HUD disappeared. The synchronized frame visibly shows Match Over
and 0:00; this was an end-of-match stop, not an earlier control interruption.

## Trial History

These are development trials across different revisions, not a win-rate benchmark.

| Session | Observed Outcome | Confirmed Plays | Control Evidence |
| --- | --- | ---: | --- |
| `014437-03f7e5` | Loss | 26 | Disarmed during sudden-death transition; not uninterrupted play. |
| `015138-4ee58b` | 1-0 win | 25 | No earlier fault; stopped at Match Over. One final gesture remained unconfirmed. Result reviewed manually because the old label-spacing check rejected it. |
| `015741-6f7b2f` | Loss | 4 | ADB capture timed out; preview recovered but input stayed off. The old recovery path cleared the displayed stop reason; the event log retains it. |
| `020031-419e19` | 1-0 win | 23 | Prior build; automatic result recording; no earlier input interruption. |
| `025220-5ebaaf` | Loss | 25 | Completed first trial of the latest testing sequence. |
| `025614-097762` | Interrupted; resumed below | 4 | Socket capture timed out at 02:56:42 UTC. Observation recovered; input stayed off. |
| `025736-0baa55` | Loss | 3 | Explicitly resumed the same interrupted match, not a separate fresh match. |
| `030010-a40d87` | 1-0 win | 23 | Fresh match after tactical patch; 24 dispatched; stopped at visible Match Over with no earlier interruption. |

The latest sequence covered three matches: two losses (one interrupted and
explicitly resumed) followed by the verified win. The tactical patch permits
Arrows against a visible Archer pair worth three elixir, instead of requiring
three fragile targets. Positive and negative regression tests cover this rule.
This was an engineered strategy change, not new model training; one subsequent
win does not establish that the patch caused the improvement.

The first win's [review](workspace/exports/verified-training-win.json) and
[screenshot](workspace/exports/verified-training-win.png) are preserved separately.
The final build now retains input faults in session metadata even after preview
recovery.

## Scope And Limits

Three starter-deck Training Camp wins are documented across revisions. This does not establish
competitive strength, dependable all-deck autoplay, or a reliable win rate.
The neural policy uses replay event history; its board tactics are engineered,
not a newly trained neural board-action model. Real perception has been exercised,
but has not passed the separate held-out certification benchmark.

The monitor remains open on the completed result with inputs safely off.
Close it before launching another instance. `.\start-live.ps1` requests one
Training Camp match with the selected checkpoint and inline PowerShell preview.
`Esc` stops input. Capture faults never automatically rearm.
