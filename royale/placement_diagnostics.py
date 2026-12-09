"""Bounded placement traces; proposed, dispatched and confirmed targets stay distinct."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

SCHEMA = "placement-trace-v1"


def top_tiles(scores, allowed=None, count=5):
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    if allowed is not None:
        valid &= np.asarray(allowed, dtype=bool)
    indices = np.flatnonzero(valid)
    indices = indices[np.argsort(-scores[indices], kind="stable")[:count]]
    return [{"tile": [int(i % 18), int(i // 18)], "score": float(scores[i])} for i in indices]


def start_trace(deck, scores, mask):
    return {"schema": SCHEMA, "proposals": [], "cards": {
        card: {"model_top_legal_tiles": top_tiles(
            scores[2 + i * 576:2 + (i + 1) * 576], mask[2 + i * 576:2 + (i + 1) * 576]),
               "legal_tiles": int(mask[2 + i * 576:2 + (i + 1) * 576].sum())}
        for i, card in enumerate(sorted(deck))},
        "dispatched_tile": None, "landing_position_verified": False}


def finish_trace(trace, card, tile, reason):
    selected_tile = list(tile) if tile else None
    trace.update(selected_card=card, selected_tile=selected_tile, selection_reason=reason)
    for identity, entry in trace["cards"].items():
        proposals = [p for p in trace["proposals"] if p["card"] == identity]
        entry["proposal_count"] = len(proposals)
        entry["status"] = ("legally_unavailable" if not entry["legal_tiles"] else
                           "selected" if identity == card else
                           "no_tactical_proposal" if not proposals and trace.get("selector") != "replay"
                           else "not_selected")
        for alternative in entry["model_top_legal_tiles"]:
            if identity == card and alternative["tile"] == selected_tile:
                alternative["final_status"] = "selected"
                continue
            reasons = set()
            for proposal in proposals:
                if proposal.get("decline_reason"):
                    reasons.add(proposal["decline_reason"])
                for option in proposal.get("top_alternatives", []):
                    if option["tile"] == alternative["tile"]:
                        reasons.update(option["rejected_by"])
                if proposal.get("constraint") and proposal.get("selected_tile") != alternative["tile"]:
                    reasons.add(proposal["constraint"])
            alternative["final_status"] = "not_selected"
            alternative["baseline_reasons"] = sorted(reasons or {
                "lower_replay_rank" if trace.get("selector") == "replay" else
                "lower_tactical_candidate_rank" if proposals else "no_tactical_proposal"})


def summarize_sessions(directory):
    """Only count actual dispatch records, deduplicated by session and decision ID."""
    seen, cards, rejection = set(), {}, Counter()
    files = sorted(Path(directory).glob("*/events.jsonl"))
    traced = total = damaged = 0
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    damaged += 1
                    continue
                if not isinstance(record, dict) or not isinstance(record.get("decision", {}), dict):
                    damaged += 1
                    continue
                decision = record.get("decision") or {}
                if decision.get("state") != "dispatched_unconfirmed" or not decision.get("card"):
                    continue
                key = (path.parent.name, decision.get("id"))
                if key in seen or key[1] is None or decision.get("tile") is None:
                    continue
                seen.add(key)
                total += 1
                trace = decision.get("placement_trace") or {}
                traced += bool(trace)
                card = decision["card"]
                entry = cards.setdefault(card, {"dispatches": 0, "tiles": Counter(),
                                                 "model_top1_disagreements": 0,
                                                 "comparable_dispatches": 0})
                entry["dispatches"] += 1
                entry["tiles"][str(decision["tile"])] += 1
                top = trace.get("cards", {}).get(card, {}).get("model_top_legal_tiles", [])
                if top:
                    entry["comparable_dispatches"] += 1
                    entry["model_top1_disagreements"] += top[0]["tile"] != decision["tile"]
                for proposal in trace.get("proposals", []):
                    rejection.update(proposal.get("rejection_counts", {}))
    return {"schema": SCHEMA, "sessions_scanned": len(files), "dispatches": total,
            "traced_dispatches": traced, "by_card": cards, "rejected_tile_counts": dict(rejection),
            "malformed_lines": damaged, "policy_scope": "All sessions; mixed models and controller versions.",
            "scope": "Dispatched targets, not verified landing positions or tactical success."}
