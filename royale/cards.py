"""Deployable card identities and live rules, independent of sandbox approximations.

Roster/cost snapshot checked 2026-12-08 against:
https://www.elixirdeck.org/en/cards/
https://www.elixirdeck.org/en/cards/evolutions-and-heroes.html
Mirror evolution is also present in the bundled replay vocabulary and November
season notes. Tower troops, temporary event cards and visual placeholders are not
eight-card deck entries. This catalog is not a combat-statistics database.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

CATALOG_VERSION = "2026-12-08"
COST_GROUPS = {
    0: "mirror",  # Variable cost; never a free deployment.
    1: "electro-spirit fire-spirit heal-spirit ice-spirit skeletons",
    2: ("suspicious-bush wall-breakers bats berserker bomber goblins ice-golem spear-goblins "
        "barbarian-barrel giant-snowball goblin-curse rage the-log zap"),
    3: ("elixir-golem goblin-barrel miner archers bandit dart-goblin firecracker fisherman "
        "goblin-gang guards ice-wizard knight little-prince mega-minion minions princess "
        "royal-ghost skeleton-army skeleton-barrel arrows clone earthquake royal-delivery "
        "tornado vines cannon tombstone"),
    4: ("battle-ram goblin-drill hog-rider minion-giant mortar rune-giant baby-dragon battle-healer "
        "dark-prince electro-wizard flying-machine goblin-demolisher golden-knight hunter "
        "inferno-dragon lumberjack magic-archer mighty-miner mini-pekka mother-witch musketeer "
        "night-witch phoenix skeleton-dragons skeleton-king valkyrie zappies fireball freeze "
        "poison bomb-tower furnace goblin-cage goblin-hut tesla"),
    5: ("balloon giant goblinstein graveyard ram-rider royal-hogs archer-queen barbarians bowler "
        "cannon-cart electro-dragon executioner goblin-machine minion-horde monk prince rascals "
        "ronin witch wizard void inferno-tower"),
    6: ("goblin-giant royal-giant x-bow boss-bandit elite-barbarians giant-skeleton sparky "
        "spirit-empress lightning rocket barbarian-hut elixir-collector"),
    7: "electro-giant lava-hound mega-knight pekka royal-recruits",
    8: "golem",
    9: "three-musketeers",
}
EVOLUTIONS = frozenset((
    "archers baby-dragon barbarians bats battle-ram bomber cannon dart-goblin electro-dragon "
    "electro-giant elite-barbarians executioner firecracker furnace giant giant-snowball "
    "goblin-barrel goblin-cage goblin-drill goblin-giant hunter ice-spirit inferno-dragon "
    "knight lumberjack mega-knight minion-horde mirror mortar musketeer pekka princess "
    "royal-ghost royal-giant royal-hogs royal-recruits skeleton-army skeleton-barrel "
    "skeletons tesla valkyrie wall-breakers witch wizard zap"
).split())
HEROES = frozenset((
    "balloon barbarian-barrel berserker bowler dark-prince electro-wizard giant goblins "
    "ice-golem ice-wizard knight magic-archer mega-minion mini-pekka musketeer tombstone "
    "valkyrie wizard"
).split())
CHAMPIONS = frozenset((
    "archer-queen boss-bandit goblinstein golden-knight little-prince mighty-miner monk skeleton-king"
).split())
SPELLS = frozenset((
    "arrows barbarian-barrel clone earthquake fireball freeze giant-snowball goblin-barrel "
    "goblin-curse graveyard lightning mirror poison rage rocket royal-delivery the-log tornado vines void zap"
).split())
BUILDINGS = frozenset((
    "barbarian-hut bomb-tower cannon elixir-collector furnace goblin-cage goblin-drill goblin-hut "
    "inferno-tower mortar tesla tombstone x-bow"
).split())
AIR = frozenset((
    "baby-dragon balloon bats electro-dragon flying-machine inferno-dragon lava-hound mega-minion "
    "minion-giant minion-horde minions phoenix skeleton-barrel skeleton-dragons spirit-empress"
).split())
HITS_AIR = AIR - {"balloon", "lava-hound", "minion-giant", "skeleton-barrel"} | frozenset((
    "archer-queen archers dart-goblin electro-spirit electro-wizard executioner firecracker "
    "goblin-gang goblin-machine goblinstein hunter ice-spirit ice-wizard inferno-tower "
    "little-prince magic-archer mother-witch musketeer princess rascal-girls rascals spear-goblins "
    "tesla three-musketeers witch wizard zappies"
).split())
WIN_CONDITIONS = frozenset((
    "balloon battle-ram electro-giant elixir-golem giant goblin-barrel goblin-drill goblin-giant "
    "golem graveyard hog-rider lava-hound miner minion-giant mortar ram-rider royal-giant royal-hogs "
    "skeleton-barrel wall-breakers x-bow"
).split())
ALIASES = {"minipekka": "mini-pekka", "mini-p-e-k-k-a": "mini-pekka", "p-e-k-k-a": "pekka",
           "log": "the-log", "snowball": "giant-snowball", "elite-barbs": "elite-barbarians",
           "fire-spirits": "fire-spirit"}


def canonical_card(name):
    key = re.sub(r"[\s_]+", "-", str(name).strip().lower().replace(".", ""))
    suffix = re.search(r"-(ev\d+|evo|evolution|hero)$", key)
    form = ""
    if suffix:
        form = "-" + ("ev1" if suffix[1] in ("evo", "evolution") else suffix[1])
        key = key[:suffix.start()]
    return ALIASES.get(key, key) + form


def base_card(name):
    return re.sub(r"-(?:ev\d+|hero)$", "", canonical_card(name))


@dataclass(frozen=True)
class CardInfo:
    cost: int
    kind: str
    deployment: str
    air: bool
    hits_air: bool
    win_condition: bool
    form: str = "base"


def _info(name, cost):
    kind = "spell" if name in SPELLS else "building" if name in BUILDINGS else "troop"
    deployment = ("dynamic" if name == "mirror" else "home"
                  if name in ("the-log", "barbarian-barrel", "royal-delivery") else "anywhere"
                  if kind == "spell" or name in ("miner", "goblin-drill") else "home")
    return CardInfo(cost, kind, deployment, name in AIR, name in HITS_AIR, name in WIN_CONDITIONS)


BASE_CARDS = {name: _info(name, cost) for cost, names in COST_GROUPS.items() for name in names.split()}
CARDS = dict(BASE_CARDS)
for _form, _names in (("ev1", EVOLUTIONS), ("hero", HEROES)):
    for _name in _names:
        _base = BASE_CARDS[_name]
        CARDS[f"{_name}-{_form}"] = CardInfo(
            _base.cost, _base.kind, _base.deployment, _base.air, _base.hits_air, _base.win_condition, _form)


def validate_deck(deck):
    deck = [canonical_card(card) for card in deck]
    if len(deck) != 8 or len({base_card(c) for c in deck}) != 8:
        raise ValueError("Configure eight distinct cards; base, hero and evolution share one deck slot")
    missing = set(deck) - CARDS.keys()
    if missing:
        raise ValueError("Unknown card or unavailable form: " + ", ".join(sorted(missing)))
    return deck


def deck_identity(observed, deck):
    """Resolve art to the configured slot without guessing an out-of-deck identity."""
    matches = [c for c in deck if base_card(c) == base_card(observed)]
    return matches[0] if len(matches) == 1 else None


def deployment_rule(profile, card):
    override = profile.card_rules.get(card)
    if override is not None:
        return override
    spec = CARDS.get(card)
    if spec:
        return spec.deployment
    return "anywhere" if card in profile.spells else "home"


def play_details(observation, profile, card):
    """Mirror needs observed own history; Spirit Empress has two resource-dependent forms."""
    base = base_card(card)
    if base == "mirror":
        if profile.card_rules.get(card) == "unsupported":
            return None
        for event in reversed(observation.get("events") or []):
            if event.get("side") != "own" or event.get("kind") != "play":
                continue
            copied = event.get("card")
            if (copied not in profile.deck or base_card(copied) in CHAMPIONS | {"mirror"}
                    or copied.endswith("-hero")):
                return None
            if base_card(copied) == "spirit-empress" and event.get("cost") not in (3, 6):
                return None
            cost = (event["cost"] if base_card(copied) == "spirit-empress" else profile.costs[copied]) + 1
            rule = deployment_rule(profile, copied)
            return (cost, rule, copied) if cost <= 10 and rule in ("home", "anywhere") else None
        return None
    cost = profile.costs[card]
    if base == "spirit-empress":
        cost = 6 if observation.get("elixir", 0) >= 6 else 3
    return cost, deployment_rule(profile, card), card
