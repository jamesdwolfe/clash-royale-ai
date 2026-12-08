"""Independent visual evidence for one dispatched action, never a retry policy."""
from __future__ import annotations

import math

from royale.cards import base_card


def _hand(observation):
    hand = observation.get("hand", [])
    if len(hand) != 4:
        return [None] * 4
    if observation.get("hand_source") != "learned_embedding":
        return list(hand) if observation.get("valid") else [None] * 4
    evidence = observation.get("hand_evidence", [])
    if len(evidence) != 4:
        return list(hand) if observation.get("hand_accepted") else [None] * 4
    accepted = []
    for card, reading in zip(hand, evidence):
        score, margin = reading.get("similarity", 0), reading.get("margin", 0)
        trusted = (card and reading.get("accepted")
                   and base_card(reading.get("card", "")) == base_card(card)
                   and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (score, margin))
                   and score >= .65 and margin >= .10)
        accepted.append(card if trusted else None)
    return accepted


def observe(pending, observation, deck):
    """Consume one fresh, aligned post-dispatch frame. Return the evidence source."""
    learned = observation.get("hand_source") == "learned_embedding"
    elixir = observation.get("elixir")
    resource_known = (bool(observation.get("elixir_verified") if learned
                           else observation.get("elixir_verified") or observation.get("valid"))
                      and isinstance(elixir, (int, float)) and math.isfinite(elixir)
                      and 0 <= elixir <= 10)
    if pending["cost"] == 0 or resource_known and elixir <= pending["elixir"] - 1:
        pending["resource_seen"] = True

    candidate, complete = None, False
    if pending["kind"] == "ability":
        ability = observation.get("ability") or {}
        if (ability.get("known") and ability.get("ready") is False
                and ability.get("active_unit_observed") and ability.get("card") == pending["card_key"]):
            candidate = ("ability", pending["card_key"])
    else:
        hand = _hand(observation)
        before, slot = pending["hand"], pending["slot"]
        unchanged = [i for i in range(4) if i != slot and hand[i] == before[i]]
        conflicting = any(hand[i] is not None and hand[i] != before[i]
                          for i in range(4) if i != slot)
        if conflicting:
            pending["slot_transition_seen"] = False
        elif hand[slot] is None and len(unchanged) == 3 and learned:
            pending["slot_transition_seen"] = True
        replacement = hand[slot]
        # A dimmed, unaffordable card elsewhere must not hide a verified slot cycle.
        # At least two untouched slots must still agree; any visible conflict vetoes it.
        if (not conflicting and len(unchanged) >= 2 and replacement in deck
                and replacement not in before):
            candidate = ("play", replacement)
            complete = len(unchanged) == 3

    if candidate is None or candidate != pending.get("evidence_candidate"):
        pending["evidence_frames"] = 0
        pending["complete_evidence_frames"] = 0
    pending["evidence_candidate"] = candidate
    if candidate is None:
        return None
    pending["evidence_frames"] += 1
    pending["complete_evidence_frames"] = (
        pending.get("complete_evidence_frames", 0) + 1 if complete else 0)
    required = max(pending["required_frames"], 2 if learned or not complete else 1)
    if pending["evidence_frames"] < required:
        return None
    if pending["resource_seen"]:
        return "free_action" if pending["cost"] == 0 else "observed_elixir_drop"
    # Integer OCR can completely miss a one-elixir spend at a regeneration tick.
    # Require the played slot's animation, two complete matching replacement hands,
    # and a verified resource reading. This exception never applies to ability taps.
    if (pending["kind"] == "play" and pending["cost"] == 1 and learned
            and pending.get("slot_transition_seen") and resource_known
            and pending["complete_evidence_frames"] >= 2):
        return "one_elixir_slot_cycle"
    return None


def evidence(pending):
    return {"source": pending.get("confirmation_source"),
            "resource_seen": pending["resource_seen"],
            "slot_transition_seen": pending.get("slot_transition_seen", False),
            "matching_frames": pending["evidence_frames"],
            "required_frames": pending["required_frames"],
            "last_frame_id": pending["last_checked_frame"],
            "last_frame_issue": pending.get("last_frame_issue")}


def missing(pending):
    parts = []
    if pending["evidence_frames"] < pending["required_frames"]:
        parts.append("stable ability cooldown" if pending["kind"] == "ability" else "stable card-slot cycle")
    if not pending["resource_seen"]:
        parts.append("verified elixir spend")
    if pending.get("last_frame_issue"):
        parts.append(pending["last_frame_issue"])
    return ", ".join(parts) or "complete visual evidence"
