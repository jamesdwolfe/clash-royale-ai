"""Convert public replay formats without inventing hidden battle state."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import tarfile
from urllib.parse import parse_qs, urlparse

import pyarrow.parquet as pq

from royale.replay_sources import SNAPSHOT, source_directory

try:
    from orjson import loads
except ImportError:
    loads = json.loads

SIDES = ("team", "opponent")
QUALITY_TIERS = {0: "unknown", 1: "Grand Champion", 2: "Royal Champion",
                 3: "Ultimate Champion", 4: "Grand Challenge 10-12 wins"}
LEAGUES = {name: tier for tier, name in QUALITY_TIERS.items() if tier in (1, 2, 3)}


def replay_tier(row, payload):
    """Collection league is a battle-level proxy, not either player's numeric rating."""
    collection = payload.get("collection_battle") or {}
    league = row.get("ranked_league")
    if (row.get("game_mode") == "Ranked" and league in LEAGUES
            and collection.get("league") == league):
        return LEAGUES[league]
    wins = row.get("challenge_wins_after")
    if (row.get("game_mode") == "Grand Challenge" and type(wins) is int and 10 <= wins <= 12
            and collection.get("challenge_type") == "grand"
            and collection.get("challenge_wins_after") == wins):
        return 4
    return 0


@lru_cache(maxsize=4096)
def base_card(name):
    return re.sub(r"-(?:ev\d+|hero)$", "", name)


def card_slot(card, deck):
    matches = [i for i, key in enumerate(deck) if base_card(key) == base_card(card)]
    if len(matches) != 1:
        raise ValueError("ambiguous_or_off_deck_card")
    return matches[0]


def native_coordinates(x, y, inverted):
    if inverted not in (0, 1):
        raise ValueError("unknown_coordinate_orientation")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
        raise ValueError("missing_coordinates")
    # data-i=1 is a 180-degree display inversion, not an actor-side flag.
    x, y = (18000 - x, y) if inverted else (x, 32000 - y)
    if not (0 <= x < 18000 and 0 <= y < 32000):
        raise ValueError("coordinates_outside_arena")
    return int(x), int(y)


def outcome(result, crowns):
    if result in ("victory", "win"):
        return 1
    if result in ("defeat", "loss"):
        return -1
    if result in ("draw", "tie"):
        return 0
    # Equal crowns do not establish a draw: a tower-HP tiebreak is possible.
    return (1 if crowns[0] > crowns[1] else -1) if crowns[0] != crowns[1] else None


def validate(b):
    if len(b["decks"]) != 2 or len(b["levels"]) != 2:
        raise ValueError("not_one_vs_one")
    for deck in b["decks"]:
        if len(deck) != 8 or len({base_card(c) for c in deck}) != 8:
            raise ValueError("not_a_unique_eight_card_deck")
        if any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", c) for c in deck):
            raise ValueError("invalid_card_key")
    if any(len(levels) != 8 or any(type(v) is not int or not 0 <= v <= 20 for v in levels)
           for levels in b["levels"]):
        raise ValueError("invalid_or_unsupported_card_level")
    if not all(type(c) is int and 0 <= c <= 3 for c in b["crowns"]):
        raise ValueError("invalid_crowns")
    if not 2 <= len(b["events"]) <= 2000:
        raise ValueError("invalid_event_count")
    b["events"].sort(key=lambda e: (e["tick"], e["order"]))
    slots = [{base_card(card): i for i, card in enumerate(deck)} for deck in b["decks"]]
    times = set()
    for e in b["events"]:
        if type(e["tick"]) is not int or not 0 <= e["tick"] <= 12000:
            raise ValueError("invalid_event_time")
        if e["side"] not in (0, 1):
            raise ValueError("invalid_side")
        key = (e["side"], e["tick"])
        if key in times:
            raise ValueError("simultaneous_own_actions")
        times.add(key)
        if e["kind"] == 2:
            try:
                e["slot"] = slots[e["side"]][base_card(e["card"])]
            except KeyError:
                raise ValueError("ambiguous_or_off_deck_card") from None
        elif e["kind"] != 1:
            raise ValueError("unsupported_event_kind")
    if any(not any(e["side"] == s and e["kind"] == 2 for e in b["events"]) for s in (0, 1)):
        raise ValueError("missing_side_actions")
    return b


def battle_fingerprint(b):
    """Ignore release-local IDs, forms, coordinates and ordering of simultaneous opposing actions.

    Sources disagree on these fields. Matching full 20-Hz action sequences with both base decks
    is intentionally conservative: a duplicate cannot leak across splits due to a parser variant.
    """
    versions = []
    for reverse in (0, 1):
        decks = [sorted(base_card(c) for c in b["decks"][s ^ reverse]) for s in (0, 1)]
        events = sorted((e["tick"], e["side"] ^ reverse, e["kind"],
                         base_card(e["card"]) if e["kind"] == 2 else "") for e in b["events"])
        versions.append(json.dumps([decks, events], separators=(",", ":")))
    return hashlib.sha256(min(versions).encode()).hexdigest()


def il_battle(row, source):
    payload = loads(row["payload_json"])
    if payload.get("schema_version") not in ("royaleapi-battle-actions.v1", "royaleapi-battle-replay.v1"):
        raise ValueError("unknown_payload_schema")
    players = []
    for side in SIDES:
        members = payload["battle"][side]["players"]
        if len(members) != 1:
            raise ValueError("not_one_vs_one")
        players.append(members[0])
    cards = [sorted(p["deck"], key=lambda c: c["card_key"]) for p in players]
    decks = [[c["card_key"] for c in d] for d in cards]
    levels = [[int(c.get("level") or 0) for c in d] for d in cards]
    crowns = [payload["battle"][s]["crowns"] for s in SIDES]
    if crowns != [row["team_crowns"], row["opponent_crowns"]]:
        raise ValueError("outcome_metadata_disagrees")
    result = payload["battle"].get("result", row.get("result"))
    if row.get("result") and result != row["result"]:
        raise ValueError("outcome_metadata_disagrees")
    events = []
    if len(payload["events"]) != row["event_count"]:
        raise ValueError("event_count_disagrees")
    for order, e in enumerate(payload["events"]):
        tick = e["replay_tick_20hz"]
        if not math.isclose(float(e["time_seconds"]) * 20, tick, abs_tol=.001):
            raise ValueError("event_clock_disagrees")
        kind = {"play_card": 2, "activate_ability": 1}.get(e["kind"])
        side = SIDES.index(e["side"])
        x = y = -1
        card = "<ability>"
        if kind == 2:
            fields = e["source_fields"]
            x, y = native_coordinates(fields["data_x"], fields["data_y"], fields["data_i"])
            native = e["coordinates"]["native_world_units"]
            if abs(x - native["x"]) > 1 or abs(y - native["y"]) > 1:
                raise ValueError("coordinate_conversion_disagrees")
            card = e["card_key"]
            # Use an explicit timeline label for Mirror only when the source records one.
            timeline = fields.get("timeline_card_key")
            if timeline and timeline != "_invalid" and base_card(timeline) == "mirror":
                card = timeline
        events.append({"tick": tick, "side": side, "kind": kind, "card": card,
                       "x": x, "y": y, "order": e.get("source_index", order)})
    return validate({"id": row["replay_tag"], "source": source, "decks": decks, "levels": levels,
                     "crowns": crowns, "outcome": outcome(result, crowns), "events": events,
                     "forms_known": True,
                     "quality_tier": replay_tier(row, payload) if source == "il-1115" else 0})


class ReplayHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.decks = [set(), set()]
        self.timeline = []
        self.markers = []
        self.crowns = set()
        self.battle_id = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("data-tag"):
            self.battle_id = a["data-tag"]
        if tag == "a" and "href" in a:
            q = parse_qs(urlparse(a["href"]).query)
            if "team_crowns" in q and "opponent_crowns" in q:
                self.crowns.add((int(q["team_crowns"][0]), int(q["opponent_crowns"][0])))
        if tag == "img" and "data-card" in a and a.get("data-s") in ("blue", "red"):
            side = 0 if a["data-s"] == "blue" else 1
            if "data-t" in a:
                self.timeline.append((int(a["data-t"]), side, a["data-card"],
                                      int(a.get("data-ability", "0"))))
            elif a["data-card"] != "_invalid":
                self.decks[side].add(a["data-card"])
        if tag == "div" and "data-t" in a and "data-c" in a and a.get("data-s") in ("t", "o"):
            self.markers.append(a)


def cochon_battle(raw, fallback_id):
    payload = raw.get("payload", {})
    if not isinstance(payload, dict) or not payload.get("html") or payload.get("success") is False:
        raise ValueError("missing_replay_html")
    parser = ReplayHTML()
    parser.feed(payload["html"])
    if len(parser.crowns) != 1:
        raise ValueError("missing_or_conflicting_outcome")
    crowns = list(next(iter(parser.crowns)))
    events = []
    expected = Counter((t, s, ability) for t, s, card, ability in parser.timeline)
    actual = Counter()
    for order, a in enumerate(parser.markers):
        side = 0 if a["data-s"] == "t" else 1
        tick = int(a["data-t"])
        ability = a["data-c"] == "_invalid"
        x = y = -1
        if not ability:
            x, y = native_coordinates(int(a["data-x"]), int(a["data-y"]), int(a["data-i"]))
        events.append({"tick": tick, "side": side, "kind": 1 if ability else 2,
                       "card": "<ability>" if ability else a["data-c"],
                       "x": x, "y": y, "order": order})
        actual[tick, side, int(ability)] += 1
    if expected != actual:
        raise ValueError("timeline_marker_count_disagrees")
    return validate({"id": parser.battle_id or fallback_id, "source": "cochon",
                     "decks": [sorted(d) for d in parser.decks], "levels": [[0] * 8, [0] * 8],
                     "crowns": crowns, "outcome": outcome(None, crowns), "events": events,
                     "forms_known": False})


def iter_source(source):
    """Yield (battle, error); malformed records never silently disappear."""
    directory = source_directory(source)
    if source != "cochon":
        for path in sorted((directory / "replays").glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    try:
                        yield il_battle(row, source), None
                    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
                        yield None, str(exc)
    else:
        # Read selected members only. Never extract archive paths or execute packaged content.
        with tarfile.open(directory / (SNAPSHOT + ".tar.gz"), "r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.startswith("data/raw/") or not member.name.endswith(".json"):
                    continue
                if member.size > 8 * 1024**2:
                    yield None, "oversized_replay_record"
                    continue
                try:
                    with archive.extractfile(member) as f:
                        yield cochon_battle(loads(f.read()), Path(member.name).stem), None
                except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
                    yield None, str(exc)
