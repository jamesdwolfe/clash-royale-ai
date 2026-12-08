# Ranged Deployment Safety

## Recorded Failure

Two Musketeer deployments in session `session-20261208-183831-e4964f` were
inspected using the saved observations and screenshots:

- Frame 522: Musketeer at `[13, 19]`, toward the right-bridge group.
- Frame 633: Musketeer at `[11, 18]`, near the advancing Goblins.

The old rule checked only one chosen enemy, allowed a three-tile separation,
and used a short motion lead. All relevant tracks in those observations were
new, with `motion_samples: 1` and zero velocity. That zero was not evidence that
the troops would remain stationary while Musketeer deployed.

Other enemies were not included in the placement constraint, and support/cycle
proposals did not receive the same defensive spacing check.

## Changes

The Ultimate Champion checkpoint remains unchanged:
`all/all-bc-20261208-081758-800c88/best.pt`.
No board model, combined policy, new training or fabricated win predictor is used.

1. All observed enemy positions constrain ranged placements, including secondary
   threats and lower-confidence detections used conservatively.
2. The readiness horizon includes capture age, measured input delay, a default
   one-second deployment allowance and a 0.25-second response buffer.
3. Fresh or stationary tracks receive a possible-movement budget, not a zero-speed
   assumption. Reliable movement uses a swept path plus turning/position margins.
   Excessive motion, malformed positions and invalid timing fail closed.
4. Default minimum clearance is 4.25 tiles **after** subtracting the approach and
   uncertainty margins. Candidate selection adds another 0.25-tile buffer.
5. The full useful backline is searched, including lateral alternatives. The
   replay score cannot override rejected geometry.
6. Healthy compatible frontline troops/buildings receive a cover preference.
   Cover never relaxes the hard enemy-clearance requirement. Friendly ranged
   troops and airborne troops that cannot tank the attacker are not treated as
   reliable melee screens.
7. Recently lost enemy tracks reserve uncertain space for at most 0.75 seconds.
   They are explicitly not reported as confirmed living or visible units.
8. The check applies to defense, cycling and support. No valid useful ranged
   tile means another candidate or WAIT, not a forced Musketeer deployment.
9. An independent final check runs immediately before gesture dispatch using
   the latest observation and timing. Unsafe proposals are logged and rejected;
   no touch command is sent for them.

Existing legality, resource, freshness, authorization and confirmation checks
remain in force. Spell targeting is unchanged.

## Verification

- Final complete suite: **1,130 tests passed**.
- Tests reproduce both recorded bridge drops and verify they are rejected.
- Additional cases cover a second attacker, delay/uncertainty growth, movement
  paths, lost tracks, cover, impossible backlines, raw replay-mode proposals,
  and a threat appearing after planning but before dispatch.
- A randomized scalar-distance check independently verifies the declared
  fresh-enemy movement margin for accepted placements.
- Safe empty-board ranged deployment remains possible.

The offline audit in `RANGED_POSITIONING_CHECK.json` covers 32 saved pre-action
states. All new actions were legal and all proposed ranged deployments passed
the new guard. The recorded drops above become:

| Frame | Recorded Drop | New Proposal |
| --- | --- | --- |
| 522 | Musketeer `[13, 19]` | Musketeer `[14, 27]` |
| 633 | Musketeer `[11, 18]` | Musketeer `[12, 25]` |

The audit assumes 0.2 seconds of observation age and uses the recorded input
delay where available. It sends no gameplay inputs. Its images/observations are
historical perception outputs, not a reviewed ground-truth dataset.

## Limits

This is a conservative positioning guard, not a certified combat simulator.
Movement bounds, reach estimates and deployment allowances are heuristics.
Missed enemies, incorrect positions, special mechanics and sudden changes can
still invalidate predictions. It does not establish a higher live win rate.

Profile controls are `ranged_min_clearance` and `ranged_deploy_seconds`.
Increasing them is more cautious; changing them requires fresh validation.
The app remains champion-only and is relaunched in a visible input-off dry run.

At the time of this positioning audit, the terminal was opened but live reconnection could not be verified:
MuMu continued reporting instance 0 as stopped after its manager and installed
desktop shortcut were used to launch it. No new live match was run. The saved
code, profile, automated tests and offline evidence above do not depend on that
emulator startup issue.

Subsequent control update: the champion launcher now defaults to continuous
autoplay with saved instance-specific permission. Space starts/stops and Esc
stops; the separate A control and popup are removed. Use `-DryRun` for input-off
diagnostics. See [Autoplay and Tactical Tests](AUTOPLAY_TACTICAL_RESULTS.md);
the ranged placement guard itself is unchanged by that control update.
