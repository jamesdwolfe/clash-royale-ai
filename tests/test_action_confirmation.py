import copy
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from royale.emulator import CONFIRMATION_RESYNC_AFTER, CONFIRMATION_TIMEOUT, Frame
from royale.console_service import ConsoleService
from test_autoplay import PERMISSION, ready


@pytest.fixture
def clock(monkeypatch):
    now = [1000.]
    monkeypatch.setattr("royale.emulator.time.monotonic", lambda: now[0])
    return now


def hand_evidence(hand):
    return [{"card": card, "accepted": card is not None, "similarity": .9, "margin": .3}
            for card in hand]


def dispatched(*, cheap=False, ability=False, continuous=False):
    c = ready()
    if cheap:
        c.profile = c.profile.with_deck(["skeletons" if card == "giant" else card
                                       for card in c.profile.deck])
        c.observation["hand"][2] = "skeletons"
        c.model.decision.update(card="skeletons", action="skeletons [7, 20]",
                                action_id=2 + sorted(c.profile.deck).index("skeletons") * 576 + 20 * 18 + 7)
    if ability:
        c.profile.ability_card, c.profile.ability_region = "knight", (100, 420, 40, 40)
        c.model.decision.update(action_id=1, action="ABILITY knight", card="knight", tile=None)
        c.observation["ability"] = {"known": True, "ready": True, "active_unit_observed": True,
                                    "card": "knight", "cost": 1}
    c.observation.update(hand_source="learned_embedding", hand_accepted=True,
                         hand_evidence=hand_evidence(c.observation["hand"]),
                         elixir_verified=True, battle_score=1.)
    c.arm(PERMISSION, experimental=True)
    if continuous:
        c.enable_autoplay(PERMISSION)
    c.record_frames = False
    c.step()
    assert c.pending and len(c.adapter.commands) == 1
    return c


def observe(c, clock, hand, elixir=8., **updates):
    clock[0] += .25
    c.frame = Frame(c.frame.id + 1, clock[0], c.frame.image)
    complete = None not in hand
    c.observation.update(frame_id=c.frame.id, captured=c.frame.captured, hand=list(hand),
                         hand_evidence=hand_evidence(hand), hand_accepted=complete,
                         elixir=elixir, elixir_verified=elixir is not None,
                         valid=complete and elixir is not None, **updates)
    c.confirm()


REPLACED = ["knight", "fireball", "musketeer", "archers"]
ANIMATION = ["knight", "fireball", None, "archers"]


@pytest.mark.parametrize("elixir", [8., 9.])
def test_one_elixir_spend_hidden_by_regeneration_confirms_exact_slot_cycle(clock, elixir):
    # Recorded Skeletons failures 050243-88f4b7 and 050259-e9b3c2 never showed
    # an integer value below the pre-action reading despite a complete card cycle.
    c = dispatched(cheap=True)
    observe(c, clock, ANIMATION, elixir=None)
    observe(c, clock, REPLACED, elixir=elixir)
    assert c.pending and c.confirmed == 0
    c.confirm()
    c.step()
    assert c.pending and len(c.adapter.commands) == 1
    observe(c, clock, REPLACED, elixir=elixir)
    assert c.confirmed == 1 and c.pending is None
    assert c.last_decision["confirmation"]["source"] == "one_elixir_slot_cycle"
    assert not c.last_decision["confirmation"]["resource_seen"]


@pytest.mark.parametrize("problem", ["no_animation", "partial", "unknown_elixir", "expensive", "template"])
def test_hidden_spend_exception_requires_complete_independent_evidence(clock, problem):
    c = dispatched(cheap=problem != "expensive")
    if problem == "template":
        c.observation.pop("hand_source")
    if problem != "no_animation":
        observe(c, clock, ANIMATION, elixir=None)
    hand = [None, *REPLACED[1:]] if problem == "partial" else REPLACED
    for _ in range(3):
        observe(c, clock, hand, elixir=None if problem == "unknown_elixir" else 8.)
    assert c.pending and c.confirmed == 0
    assert len(c.adapter.commands) == 1


def test_spending_and_slot_evidence_do_not_require_simultaneous_valid_hud(clock):
    c = dispatched()
    for _ in range(2):
        observe(c, clock, REPLACED, elixir=None)
    assert c.pending["evidence_frames"] == 2 and not c.pending["resource_seen"]
    observe(c, clock, REPLACED, elixir=3.)
    assert c.confirmed == 1 and c.pending is None


def test_unrelated_dimmed_card_does_not_hide_verified_deployment(clock):
    c = dispatched()
    for _ in range(2):
        observe(c, clock, [None, *REPLACED[1:]], elixir=3.)
    assert not c.observation["valid"]
    assert c.confirmed == 1 and c.pending is None
    c.step()
    assert len(c.adapter.commands) == 1  # Confirmation does not authorize invalid-state input.


@pytest.mark.parametrize("hand", [
    ["fireball", "knight", "musketeer", "archers"],  # A set-only check would accept swapped slots.
    ["knight", "minions", "musketeer", "archers"],
    ["knight", "fireball", "knight", "archers"],
    [None, None, "musketeer", "archers"],
    ["knight", "fireball", "goblins", "archers"],
])
def test_conflicting_duplicate_unknown_or_wrong_slot_changes_never_confirm(clock, hand):
    c = dispatched()
    for _ in range(3):
        observe(c, clock, hand, elixir=3.)
    assert c.pending and not c.confirmed


def test_different_replacement_cards_cannot_accumulate_agreement(clock):
    c = dispatched()
    observe(c, clock, REPLACED, elixir=3.)
    observe(c, clock, ["knight", "fireball", "minions", "archers"], elixir=3.)
    assert c.confirmed == 0 and c.pending["evidence_frames"] == 1
    observe(c, clock, REPLACED, elixir=3.)
    assert c.confirmed == 0 and c.pending["evidence_frames"] == 1
    observe(c, clock, REPLACED, elixir=3.)
    assert c.confirmed == 1


@pytest.mark.parametrize("bad_evidence", [
    {"accepted": False}, {"card": "giant"}, {"similarity": .64},
    {"margin": .09}, {"similarity": float("nan")}, {"margin": None},
])
def test_untrusted_replacement_readings_do_not_confirm(clock, bad_evidence):
    c = dispatched()
    evidence = hand_evidence(REPLACED)
    evidence[2].update(bad_evidence)
    for _ in range(2):
        clock[0] += .25
        c.frame = Frame(c.frame.id + 1, clock[0], c.frame.image)
        c.observation.update(frame_id=c.frame.id, hand=REPLACED[:], hand_evidence=copy.deepcopy(evidence),
                             elixir=3.)
        c.confirm()
    assert c.pending and c.confirmed == 0


def test_ability_cooldown_can_confirm_during_unrelated_hand_animation(clock):
    c = dispatched(ability=True)
    c.observation["ability"]["ready"] = False
    observe(c, clock, [None] * 4, elixir=7.)
    assert c.confirmed == 0
    observe(c, clock, [None] * 4, elixir=None)
    assert c.confirmed == 1


def test_paid_ability_cannot_use_one_elixir_card_cycle_exception(clock):
    c = dispatched(ability=True)
    c.observation["ability"]["ready"] = False
    for _ in range(3):
        observe(c, clock, REPLACED)
    assert c.pending and not c.confirmed


@pytest.mark.parametrize("mode", ["one_shot", "device", "resolution"])
def test_pending_deck_warning_without_matching_continuous_permission_still_faults(clock, mode):
    c = dispatched(continuous=mode != "one_shot")
    if mode == "device":
        c.adapter.serial = "127.0.0.1:16416"
    elif mode == "resolution":
        c.frame.image = c.frame.image[:300]
    reason = "Deck changed: skeletons. Press d to set the current eight cards; inputs remain off."
    observe(c, clock, ANIMATION, elixir=3., deck_mismatch=["skeletons"], reason=reason)
    assert c.state == "fault" and not c.armed and c.pending is None
    assert c.last_error == reason and "timed out" not in c.last_error
    assert c.last_decision["state"] == "unconfirmed"
    assert len(c.adapter.commands) == 1


def test_continuous_deck_warnings_preserve_pending_action_and_verified_spending(clock):
    c = dispatched(continuous=True)
    pending, session = c.pending, c.session_id
    reason = "Deck reading uncertain: skeletons"
    observe(c, clock, ANIMATION, elixir=3., deck_mismatch=["skeletons"], reason=reason)
    assert c.pending is pending and pending["recovering"] and pending["resource_seen"]
    assert c.status()["autoplay_active"] and not c.armed and not c.autoplay_paused
    assert c.last_error is None and not c.input_faults and not c.confirmed
    assert pending["decision"]["state"] == "awaiting_confirmation"

    clock[0] += CONFIRMATION_TIMEOUT + 1
    for _ in range(3):
        observe(c, clock, ANIMATION, elixir=8.)
        c._autoplay_when_ready()
        c.step()
        assert c.pending is pending and c.status()["autoplay_active"]
        assert not c.armed and len(c.adapter.commands) == 1
    for _ in range(2):
        observe(c, clock, REPLACED, elixir=8., deck_mismatch=[])
    assert c.confirmed == 1 and c.pending is None and c.session_id == session
    assert pending["decision"]["state"] == "confirmed"
    assert not c.input_faults and c.last_error is None

    c.model.decision = {"action_id": 2 + 4 * 576 + 20 * 18 + 7,
                        "action": "knight [7, 20]", "card": "knight", "tile": [7, 20]}
    c._autoplay_when_ready()
    c.step()
    assert c.armed and len(c.adapter.commands) == 2
    c.stop()


def test_continuous_action_can_confirm_despite_an_unrelated_deck_warning(clock):
    c = dispatched(continuous=True)
    for _ in range(2):
        observe(c, clock, [None, *REPLACED[1:]], elixir=3., deck_mismatch=["skeletons"])
        c._autoplay_when_ready()
        c.step()
    assert c.confirmed == 1 and c.pending is None
    assert c.status()["autoplay_active"] and not c.armed
    assert c.last_error is None and not c.input_faults
    assert len(c.adapter.commands) == 1
    observe(c, clock, REPLACED, elixir=3., deck_mismatch=[])
    c._autoplay_when_ready()
    assert c.armed and len(c.adapter.commands) == 1
    c.stop()


def test_stop_during_deck_warning_discards_pending_recovery_without_rearming(clock):
    c = dispatched(continuous=True)
    observe(c, clock, ANIMATION, elixir=3., deck_mismatch=["skeletons"])
    assert c.pending["recovering"] and c.status()["autoplay_active"]
    c.stop("STOP")
    for _ in range(3):
        observe(c, clock, REPLACED, elixir=3., deck_mismatch=[])
        c._autoplay_when_ready()
    assert c.pending is None and not c.confirmed and c.autoplay_paused
    assert not c.armed and not c.running and len(c.adapter.commands) == 1


@pytest.mark.parametrize("problem", ["duplicate_id", "duplicate_capture", "before_dispatch",
                                    "future", "stale", "misaligned", "menu"])
def test_invalid_frames_never_supply_second_confirmation(clock, problem):
    c = dispatched()
    observe(c, clock, REPLACED, elixir=3.)
    frame_id, captured = c.frame.id + 1, clock[0] + .25
    if problem == "duplicate_id":
        frame_id = c.frame.id
    elif problem == "duplicate_capture":
        captured = c.frame.captured
    elif problem == "before_dispatch":
        captured = c.pending["time"]
    elif problem == "future":
        captured += 1
    elif problem == "stale":
        captured -= 1
    clock[0] += .25
    c.frame = Frame(frame_id, captured, c.frame.image)
    c.observation["frame_id"] = frame_id - 1 if problem == "misaligned" else frame_id
    c.observation["battle"] = problem != "menu"
    c.confirm()
    assert c.pending and c.confirmed == 0
    assert len(c.adapter.commands) == 1


def test_fresh_frame_captured_before_deadline_counts_when_processing_finishes_after(clock):
    c = dispatched()
    observe(c, clock, REPLACED, elixir=3.)
    deadline = c.pending["time"] + CONFIRMATION_TIMEOUT
    clock[0] = deadline + .1
    c.frame = Frame(c.frame.id + 1, deadline - .1, c.frame.image)
    c.observation["frame_id"] = c.frame.id
    c.confirm()
    assert c.confirmed == 1 and c.armed and c.pending is None


def test_late_frame_does_not_extend_deadline_or_trigger_retry(clock):
    c = dispatched()
    observe(c, clock, REPLACED, elixir=3.)
    clock[0] = c.pending["time"] + CONFIRMATION_TIMEOUT
    observe(c, clock, REPLACED, elixir=3.)
    assert c.state == "fault" and c.pending is None and not c.confirmed
    assert "after the confirmation deadline" in c.last_error
    assert c.last_decision["state"] == "unconfirmed"
    c.step()
    assert len(c.adapter.commands) == 1


def test_confirmed_visual_evidence_waits_for_gesture_completion(clock):
    c = dispatched()
    c.gesture_process = object()
    for _ in range(2):
        observe(c, clock, REPLACED, elixir=3.)
    assert c.pending and c.confirmed == 0
    c.step()
    assert len(c.adapter.commands) == 1
    c.gesture_process = None
    c.confirm()
    assert c.confirmed == 1 and c.pending is None


def test_timeout_records_missing_evidence_and_never_retries(clock):
    c = dispatched()
    original_hand = c.pending["hand"][:]
    c.observation["hand"][0] = "minions"
    assert c.pending["hand"] == original_hand  # Dispatch evidence is an immutable snapshot.
    clock[0] += CONFIRMATION_TIMEOUT + 1
    c.confirm()
    assert c.state == "fault" and c.autoplay_paused
    assert "stable card-slot cycle" in c.last_error and "verified elixir spend" in c.last_error
    assert c.last_decision["confirmation"]["matching_frames"] == 0
    assert c.last_decision["state"] == "unconfirmed"
    c.step()
    assert len(c.adapter.commands) == 1


def test_continuous_timeout_recovers_on_late_evidence_without_start(clock):
    c = dispatched(continuous=True)
    session, decision = c.session_id, c.last_decision
    observe(c, clock, ANIMATION, elixir=3.)
    clock[0] += CONFIRMATION_TIMEOUT + 1
    c.confirm()
    assert c.pending["recovering"] and c.status()["autoplay_active"] and not c.armed
    assert c.status()["confirmation_recovering"] and c.last_error is None
    for _ in range(2):
        observe(c, clock, REPLACED, elixir=8.)
        c.step()
    assert c.confirmed == 1 and c.pending is None and c.session_id == session
    assert decision["state"] == "confirmed" and len(c.adapter.commands) == 1
    c.model.decision = {"action_id": 2 + 4 * 576 + 20 * 18 + 7,
                        "action": "knight [7, 20]", "card": "knight", "tile": [7, 20]}
    c._autoplay_when_ready()
    c.step()
    assert c.armed and len(c.adapter.commands) == 2


def test_unchanged_hand_replans_after_three_post_timeout_frames(clock):
    c = dispatched(continuous=True)
    decision, original = c.last_decision, c.pending["hand"][:]
    clock[0] += CONFIRMATION_TIMEOUT + .1
    for _ in range(2):
        observe(c, clock, original)
        c._autoplay_when_ready()
        c.step()
        assert c.pending and len(c.adapter.commands) == 1
    observe(c, clock, original)
    assert c.pending is None and decision["state"] == "not_applied" and c.confirmed == 0
    c._autoplay_when_ready()
    c.step()
    assert c.armed and len(c.adapter.commands) == 2
    assert c.last_decision["id"] != decision["id"]


def test_observed_spending_prevents_unchanged_hand_replanning(clock):
    c = dispatched(continuous=True)
    original = c.pending["hand"][:]
    observe(c, clock, ANIMATION, elixir=3.)
    clock[0] += CONFIRMATION_TIMEOUT + 1
    for _ in range(4):
        observe(c, clock, original)
        c._autoplay_when_ready()
        c.step()
    assert c.pending["recovering"] and c.status()["autoplay_active"]
    assert not c.armed and len(c.adapter.commands) == 1


@pytest.mark.parametrize("operation", ["stop", "pause", "dry-run"])
def test_explicit_stop_during_confirmation_recovery_cancels_auto_resume(clock, operation):
    c = dispatched(continuous=True)
    clock[0] += CONFIRMATION_TIMEOUT + 1
    c.confirm()
    assert c.pending["recovering"]
    ConsoleService(controller=c).execute(operation)
    for _ in range(3):
        observe(c, clock, REPLACED, elixir=3.)
        c._autoplay_when_ready()
        c.step()
    assert c.autoplay_paused and not c.armed and c.pending is None
    assert len(c.adapter.commands) == 1 and not c.confirmed


def test_reviewed_menu_ends_pending_recovery_but_next_battle_starts_automatically(clock):
    c = dispatched(continuous=True)
    session = c.session_id
    clock[0] += CONFIRMATION_TIMEOUT + 1
    c.confirm()
    observe(c, clock, ANIMATION, elixir=None, battle=False, screen="lobby")
    assert c.pending is None and c.status()["autoplay_active"] and not c.running
    observe(c, clock, ["knight", "fireball", "giant", "archers"], battle=True, screen="battle")
    c._autoplay_when_ready()
    assert c.armed and c.session_id != session
    c.step()
    assert len(c.adapter.commands) == 2


@pytest.mark.parametrize("playing", [False, True])
def test_continuous_capture_retries_survive_three_failures_without_new_start(clock, monkeypatch, playing):
    c = dispatched(continuous=True) if playing else ready()
    if not playing:
        c.enable_autoplay(PERMISSION)
    c.adapter.capture = Mock(side_effect=[*[TimeoutError("capture timed out") for _ in range(4)],
                                         c.frame.image.copy()])
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id})
    delays = []
    def wait(delay):
        delays.append(delay)
        clock[0] += delay
        if c.adapter.capture.call_count == 5:
            c.shutdown.set()
            return True
        return False
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == 5 and max(delays) <= 2
    assert c.status()["autoplay_active"] and len(c.adapter.commands) == 1
    if playing:
        assert not c.armed and c.pending["recovering"]
    else:
        assert c.armed and c.pending


@pytest.mark.parametrize("operation", ["auto", "autoplay", "autoplay-when-ready"])
def test_all_autoplay_commands_remember_continuous_intent(clock, operation):
    c = ready()
    service = ConsoleService(controller=c)
    service.execute(operation + " " + PERMISSION)
    c._autoplay_when_ready()
    c.step()
    clock[0] += CONFIRMATION_TIMEOUT + 1
    c.confirm()
    assert c.pending["recovering"] and c.status()["autoplay_active"]
    assert c.arm_request is None and len(c.adapter.commands) == 1


@pytest.mark.parametrize("failure", ["exit", "timeout", "transport"])
def test_gesture_transport_failure_retains_continuous_recovery(clock, failure):
    c = dispatched(continuous=True)
    process = Mock(returncode=1 if failure == "exit" else 0)
    if failure == "timeout":
        process.communicate.side_effect = [subprocess.TimeoutExpired("input", 2), (b"", b"")]
    elif failure == "transport":
        process.communicate.side_effect = OSError("transport disconnected")
    c.gesture_process = process
    c._finish_gesture(process, c.generation)
    assert c.pending["recovering"] and c.status()["autoplay_active"]
    assert not c.armed and c.gesture_process is None
    for _ in range(2):
        observe(c, clock, REPLACED, elixir=3.)
    c._autoplay_when_ready()
    assert c.armed and c.pending is None and c.confirmed == 1
    assert len(c.adapter.commands) == 1
    if failure == "timeout":
        process.kill.assert_called_once()


def test_missed_spend_resyncs_without_confirming_or_replaying_the_old_action(clock):
    c = dispatched(continuous=True)
    session, decision = c.session_id, c.last_decision
    memory = Mock(events=[])
    c.perception = SimpleNamespace(memory=memory)
    clock[0] = c.pending["time"] + CONFIRMATION_RESYNC_AFTER
    for _ in range(2):
        observe(c, clock, REPLACED, elixir=8.)
        c._autoplay_when_ready()
        c.step()
        assert c.pending and len(c.adapter.commands) == 1
    observe(c, clock, REPLACED, elixir=8.)
    assert c.pending is None and c.confirmed == 0 and c.session_id == session
    assert decision["state"] == "unconfirmed"
    assert not decision["confirmation"]["resource_seen"]
    assert decision["recovery"]["source"] == "fresh_current_state"
    assert not decision["recovery"]["action_confirmed"]
    assert len(set(decision["recovery"]["frame_ids"])) == 3
    memory.confirm_position.assert_not_called()
    assert not c.history.own and c.status()["autoplay_active"]
    c.model.decision = {"action_id": 2 + 4 * 576 + 20 * 18 + 7,
                        "action": "knight [7, 20]", "card": "knight", "tile": [7, 20]}
    c._autoplay_when_ready()
    c.step()
    assert c.armed and len(c.adapter.commands) == 2
    assert c.last_decision["id"] != decision["id"]
    assert c.pending["card_key"] == "knight"
    assert c.adapter.commands[-1][1] == c.profile.slot_center(0)


@pytest.mark.parametrize("ability", [False, True])
def test_incomplete_cycle_or_cooldown_can_resync_after_recovery_grace(clock, ability):
    c = dispatched(continuous=True, ability=ability)
    decision, original = c.last_decision, list(c.pending["hand"])
    if not ability:
        observe(c, clock, ANIMATION, elixir=3.)
        assert c.pending["resource_seen"]
    clock[0] = c.pending["time"] + CONFIRMATION_RESYNC_AFTER
    for _ in range(3):
        observe(c, clock, original, elixir=8.)
    assert c.pending is None and not c.confirmed
    assert decision["state"] == "unconfirmed" and c.status()["autoplay_active"]
    assert len(c.adapter.commands) == 1  # Resynchronization itself never sends input.


@pytest.mark.parametrize("interruption", ["hand", "elixir", "deck", "stale", "misaligned"])
def test_resync_needs_consecutive_fresh_readable_state(clock, interruption):
    c = dispatched(continuous=True)
    clock[0] = c.pending["time"] + CONFIRMATION_RESYNC_AFTER
    for _ in range(2):
        observe(c, clock, REPLACED)
    assert c.pending["resync"]["frames"] == 2
    if interruption == "hand":
        observe(c, clock, ANIMATION)
    elif interruption == "elixir":
        observe(c, clock, REPLACED, elixir=None)
    elif interruption == "deck":
        c.observation["deck_mismatch"] = ["goblins"]
        observe(c, clock, REPLACED)
        c.observation.pop("deck_mismatch")
    elif interruption == "stale":
        clock[0] += 1.
        c.confirm()
    else:
        c.observation["frame_id"] -= 1
        c.confirm()
    assert "resync" not in c.pending
    for _ in range(2):
        observe(c, clock, REPLACED)
        assert c.pending and len(c.adapter.commands) == 1
    observe(c, clock, REPLACED)
    assert c.pending is None and c.confirmed == 0


def test_resync_does_not_count_duplicate_frames_or_changing_resources(clock):
    c = dispatched(continuous=True)
    clock[0] = c.pending["time"] + CONFIRMATION_RESYNC_AFTER
    for _ in range(2):
        observe(c, clock, REPLACED)
    for _ in range(10):
        c.confirm()
    assert c.pending["resync"]["frames"] == 2
    observe(c, clock, REPLACED, elixir=9.)
    assert c.pending["resync"]["frames"] == 1
    observe(c, clock, REPLACED, elixir=9.)
    assert c.pending
    observe(c, clock, REPLACED, elixir=9.)
    assert c.pending is None and not c.confirmed


def test_resync_waits_for_transport_completion_and_never_overrides_stop(clock):
    c = dispatched(continuous=True)
    clock[0] = c.pending["time"] + CONFIRMATION_RESYNC_AFTER
    c.gesture_process = object()
    for _ in range(4):
        observe(c, clock, REPLACED)
    assert c.pending and "resync" not in c.pending
    c.gesture_process = None
    for _ in range(2):
        observe(c, clock, REPLACED)
    c.stop()
    for _ in range(4):
        observe(c, clock, REPLACED)
        c._autoplay_when_ready()
    assert c.autoplay_paused and not c.armed and not c.running
    assert c.pending is None and len(c.adapter.commands) == 1 and not c.confirmed


def test_resync_requires_a_stable_interval_not_just_three_fast_frames(clock):
    c = dispatched(continuous=True)
    clock[0] = c.pending["time"] + CONFIRMATION_RESYNC_AFTER
    for _ in range(3):
        clock[0] -= .20  # observe() adds .25, so these captures are only .05 apart.
        observe(c, clock, REPLACED)
    assert c.pending["resync"]["frames"] == 3
    clock[0] += .5
    observe(c, clock, REPLACED)
    assert c.pending is None and not c.confirmed
