# Ultimate Champion Rollback

The ranged-placement rules and examples in this original rollback report are
superseded by [Ranged Deployment Safety](RANGED_POSITIONING_FIX.md), which checks
all enemy approach regions and independently vetoes unsafe drops before input.
The single-model rollback itself remains active.

## Active Setup

Restored checkpoint: `all/all-bc-20261208-081758-800c88/best.pt`.
This is the completed Ultimate Champion winner-only continuation, selected at
step 790,000 by validation. It does not use the simulator-trained board model,
any-deck tactical-distillation weights, or combined neural reranking.

The earlier combined monitor was already closed when this rollback began.
No new training was started. Experimental checkpoints and reports are preserved;
they are removed from the active deployment path rather than deleted.

`workspace/policy-settings.json` now:

- Pins the champion checkpoint as the default.
- Hides board and combined policies from the model picker.
- Blocks their explicit loading through the live controller.

`start-champion.ps1` is the single-model launcher. It now defaults to continuous
autoplay with saved instance-scoped permission; use `-DryRun` for input-off
diagnostics. Start/Space enables autoplay and Stop/Esc disables it, with no separate
A control or permission popup. `start-research.ps1` and `start-live.ps1` delegate
to it with their existing autoplay/practice flags. The retired `start-combined.ps1`
also delegates to it, so an old shortcut cannot reactivate a combined model.

The configured deck, card levels, detector and screen calibration are unchanged.

## Positioning Changes

The existing replay-plus-engineered-tactics path is restored. The Ultimate
Champion network supplies the replay prior; **no second decision model** is
loaded. The profile enables `positioning_strategy: "threat_aware"`.

1. Defensive buildings use mirrored central positions for the approaching
   threat's lane rather than always using the same left-center tile.
2. Healthy nearby defensive buildings suppress redundant same-lane buildings.
   Their footprints are excluded from new troop/building placement.
3. Ranged defenders are placed on the own-side of an incoming threat, with a
   stand-off distance, instead of being dropped in front of a deep push.
4. Nearby friendly ranged troops incur a spacing penalty to reduce clustering.
5. Melee defenders intercept near the threatened lane. Central pulls must be
   reachable, are declined when too late, and are not used to kite ranged units.
6. Support stays behind a visible friendly tank. Too-distant support placements
   can be declined rather than treated as immediate help.
7. A short bounded lead uses measured visible motion when usable; missing or
   uncertain motion is not invented.
8. Ordinary stationary enemy defenses across the river do not trigger defensive
   spending. Siege threats remain recognized, but are not treated as movable
   targets for a central building pull.

Geometry is restricted to currently legal tiles. Replay preferences break close
spatial alternatives but cannot send a defender to the wrong lane. If no
reasonable legal tile remains, that proposal is declined.

The previous empty-board spending checks, spell-value thresholds, impact-time
spell targeting, affordability checks and gesture confirmation remain in place.
Already validated spell aim tiles are not moved by the troop-placement helper.

These are conservative heuristics, not a verified combat simulator or a claim
of improved live win rate. Legacy positioning remains the default for old
research fixtures; the live profile explicitly enables the revised rules.

## Verification

The final full suite passed **1,108 tests in 48.71 seconds**. All nine saved-frame
proposals were legal. On the recorded empty-board frame the restored path waits
instead of dropping Cannon; on the recorded deep-push frame Musketeer moves from
`[8, 20]` ahead of the threat to `[6, 30]` behind it.

Regression tests cover empty-board Cannon spending, mirrored buildings,
duplicate-building suppression, opposite-lane defense, late ranged defense,
friendly spacing, legal tiles, bounded motion, stationary defenses and siege,
unchanged spell aims, disabled experimental model selection, and actual
PowerShell launcher argument resolution.

`CHAMPION_POSITIONING_CHECK.json` records offline proposals on nine saved
pre-action frames from the failed combined session. These are perception
predictions, not reviewed board ground truth. Both single-model variants use
the same assumed 0.2-second observation age and the recorded input delay
(or 0.12 seconds when absent).

This is a comparison of proposals on saved states, not a replay of alternative
full battles. It cannot establish a win-rate difference. No game inputs are sent
by the verification.

## Launch

```powershell
.\start-champion.ps1
```

This opens the ordinary monitor with the champion policy and inputs off.
Explicit `-Autoplay` still requires the existing permission and runtime gates.
Esc pauses inputs. No permission, freshness, affordability or one-gesture guard
was weakened by the rollback.
