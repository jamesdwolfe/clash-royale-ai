from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import re
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from royale.cards import CARDS, base_card, canonical_card, validate_deck
from royale.contracts import DECK


@lru_cache(maxsize=64)
def _projection(corners, inverse=False):
    screen = np.array(corners, dtype=np.float32)
    tiles = np.array([[0, 0], [18, 0], [18, 32], [0, 32]], dtype=np.float32)
    return cv2.getPerspectiveTransform(screen, tiles) if inverse else cv2.getPerspectiveTransform(tiles, screen)


class Profile(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    serial: str
    width: int = Field(ge=240, le=4096)
    height: int = Field(ge=320, le=4096)
    arena: list[tuple[float, float]]
    slots: list[tuple[int, int, int, int]]
    card_regions: list[tuple[int, int, int, int]] = Field(default_factory=list)
    next_card_region: tuple[int, int, int, int] | None = None
    vision_backend: Literal["template", "learned"] = "template"
    policy_strategy: Literal["replay", "board_assisted"] = "replay"
    model_advice_weight: float = Field(default=0., ge=0, le=3, allow_inf_nan=False)
    model_advice_min_probability: float = Field(default=.4, ge=.25, le=1, allow_inf_nan=False)
    tower_finish_strategy: Literal["reviewed", "conservative"] = "reviewed"
    defense_strategy: Literal["capability", "allocated"] = "capability"
    tactical_strategy: Literal["basic", "matchups"] = "basic"
    tower_priority: bool = False
    positioning_strategy: Literal["legacy", "threat_aware"] = "legacy"
    placement_mode: Literal["baseline", "shadow", "learned", "hybrid"] = "baseline"
    placement_checkpoint: str | None = None
    placement_max_entropy: float = Field(default=.98, ge=0, le=1, allow_inf_nan=False)
    ranged_min_clearance: float = Field(default=4.25, ge=3.5, le=8, allow_inf_nan=False)
    ranged_deploy_seconds: float = Field(default=1., ge=.75, le=3, allow_inf_nan=False)
    planning_budget_ms: int = Field(default=0, ge=0, le=100)
    anchor: tuple[int, int, int, int]
    elixir: tuple[int, int, int, int]
    cards: list[str]
    deck: list[str] = Field(default_factory=lambda: list(DECK))
    costs: dict[str, int] = Field(default_factory=dict)
    levels: dict[str, int] = Field(default_factory=dict)
    spells: list[str] = Field(default_factory=list)
    spell_delays: dict[str, float] = Field(default_factory=dict)
    spell_tower_damage: dict[str, int] = Field(default_factory=dict)
    timer_region: tuple[int, int, int, int] | None = None
    elixir_number_region: tuple[int, int, int, int] | None = None
    tower_regions: dict[str, tuple[int, int, int, int]] = Field(default_factory=dict)
    tower_number_regions: dict[str, list[tuple[int, int, int, int]]] = Field(default_factory=dict)
    tower_max_hp: dict[str, int] = Field(default_factory=dict)
    unit_exclusions: list[tuple[int, int, int, int]] = Field(default_factory=list)
    card_rules: dict[str, str] = Field(default_factory=dict)
    ability_card: str | None = None
    ability_cost: int = Field(default=1, ge=0, le=10)
    ability_region: tuple[int, int, int, int] | None = None
    detector_manifest: str | None = None
    regulation_seconds: int = Field(default=180, ge=60, le=600)
    overtime_seconds: int = Field(default=120, ge=30, le=300)
    notes: str = ""
    geometry_reviewed: bool = False

    @model_validator(mode="before")
    @classmethod
    def card_catalog(cls, values):
        if not isinstance(values, dict):
            return values
        values = dict(values)
        deck = validate_deck(values.get("deck", DECK))
        values["deck"] = deck
        values["cards"] = [canonical_card(c) for c in values.get("cards", [])]
        costs = {canonical_card(c): v for c, v in values.get("costs", {}).items()}
        values["costs"] = {c: costs.get(c, CARDS[c].cost) for c in deck}
        values["spells"] = ([canonical_card(c) for c in values["spells"]] if "spells" in values
                            else [c for c in deck if CARDS[c].kind == "spell"])
        for key in ("levels", "card_rules"):
            if key in values:
                values[key] = {canonical_card(c): v for c, v in values[key].items()}
        if values.get("ability_card"):
            values["ability_card"] = canonical_card(values["ability_card"])
        return values

    @model_validator(mode="after")
    def geometry(self):
        if self.placement_mode != "baseline" and (
                self.policy_strategy != "board_assisted" or self.positioning_strategy != "threat_aware"
                or not self.placement_checkpoint):
            raise ValueError("Experimental placement requires board assistance, threat-aware safety and a checkpoint")
        if len(self.arena) != 4 or len(self.slots) != 4 or len(self.cards) != 4:
            raise ValueError("Select four arena corners, four slots and four visible card identities")
        if self.card_regions and len(self.card_regions) != 4:
            raise ValueError("Configure exactly four learned card-art regions")
        if (len(self.deck) != 8 or len(set(self.deck)) != 8
                or any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", c) for c in self.deck)):
            raise ValueError("Configure eight distinct canonical card IDs")
        if set(self.spells) - set(self.deck):
            raise ValueError("Spell identities must belong to the configured deck")
        if (set(self.spell_delays) - set(self.spells) or set(self.spell_tower_damage) - set(self.spells)
                or any(not np.isfinite(v) or not 0 <= v <= 5 for v in self.spell_delays.values())
                or any(type(v) is not int or not 0 < v <= 5000 for v in self.spell_tower_damage.values())):
            raise ValueError("Spell timing/damage must be reviewed values for configured spells")
        if any(type(self.costs.get(card)) is not int or not 0 <= self.costs[card] <= 10 for card in self.deck):
            raise ValueError("Supply an elixir cost for every configured card")
        if any(type(v) is not int or not 0 <= v <= 20 for v in self.levels.values()):
            raise ValueError("Invalid visible card level")
        if len(set(self.cards)) != 4 or any(c not in self.deck for c in self.cards):
            raise ValueError("Visible cards must be four distinct identities from the configured deck")
        for x, y in self.arena:
            if not np.isfinite([x, y]).all() or not 0 <= x < self.width or not 0 <= y < self.height:
                raise ValueError("Arena corner outside frame")
        contour = np.array(self.arena, dtype=np.float32)
        if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 1000:
            raise ValueError("Arena corners must form a convex TL, TR, BR, BL quadrilateral")
        if (self.arena[0][1] >= self.arena[3][1] or self.arena[1][1] >= self.arena[2][1]
                or self.arena[0][0] >= self.arena[1][0] or self.arena[3][0] >= self.arena[2][0]):
            raise ValueError("Arena orientation must be top-left, top-right, bottom-right, bottom-left")
        if any(v not in ("home", "anywhere", "unsupported") for v in self.card_rules.values()):
            raise ValueError("Card deployment rules must be home, anywhere or unsupported")
        if self.ability_card is not None and self.ability_card not in self.deck:
            raise ValueError("Ability card must belong to the configured deck")
        if any(v <= 0 or v > 50000 for v in self.tower_max_hp.values()):
            raise ValueError("Invalid tower maximum health")
        if (set(self.tower_number_regions) - set(self.tower_regions)
                or any(not 1 <= len(rects) <= 3 for rects in self.tower_number_regions.values())):
            raise ValueError("Configure up to three alternate number regions per calibrated tower")
        regions = [*self.slots, *self.card_regions, self.anchor, self.elixir, *self.tower_regions.values(),
                   *self.unit_exclusions]
        regions += [rect for rects in self.tower_number_regions.values() for rect in rects]
        regions += [r for r in (self.timer_region, self.elixir_number_region, self.ability_region,
                                self.next_card_region) if r]
        for x, y, w, h in regions:
            if w < 4 or h < 4 or x < 0 or y < 0 or x + w > self.width or y + h > self.height:
                raise ValueError("Calibration region outside frame")
        return self

    def target(self, x: int, y: int):
        matrix = _projection(tuple(self.arena))
        point = cv2.perspectiveTransform(np.array([[[x + .5, y + .5]]], dtype=np.float32), matrix)
        return tuple(round(float(v)) for v in point[0, 0])

    def slot_center(self, slot):
        x, y, w, h = self.slots[slot]
        return x + w // 2, y + h // 2

    def screen_to_tile(self, x, y):
        matrix = _projection(tuple(self.arena), True)
        point = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float32), matrix)[0, 0] - .5
        return float(point[0]), float(point[1])

    def with_deck(self, deck):
        """Preserve geometry, not stale card costs, spell lists or ability calibration."""
        deck = validate_deck(deck)
        previous_levels = {base_card(c): level for c, level in self.levels.items()}
        values = self.model_dump()
        values.update(deck=deck, cards=deck[:4], costs={c: CARDS[c].cost for c in deck},
                      spells=[c for c in deck if CARDS[c].kind == "spell"],
                      levels={c: previous_levels.get(base_card(c), 0) for c in deck},
                      card_rules={c: rule for c, rule in self.card_rules.items() if c in deck})
        for key in ("spell_delays", "spell_tower_damage"):
            values[key] = {c: v for c, v in values[key].items() if c in values["spells"]}
        if self.ability_card not in deck:
            values.update(ability_card=None, ability_region=None)
        return Profile(**values)


def crop(frame, rect):
    x, y, w, h = rect
    return frame[y:y + h, x:x + w]


def critical_ready(observation):
    if observation.get("hand_source") == "learned_embedding":
        return bool(observation.get("hand_accepted") and battle_ready(observation)
                    and observation.get("elixir_verified"))
    return observation.get("confidence", 0) >= .99


def battle_ready(observation):
    if not observation.get("battle"):
        return False
    score = observation.get("battle_score", 0)
    if score >= .99:
        return True
    evidence = observation.get("battle_corroboration") or {}
    remaining = evidence.get("remaining")
    numeric = (isinstance(remaining, (int, float)) and np.isfinite(remaining)
               and 0 <= remaining <= 600 and evidence.get("timer_score", 0) >= .98)
    if evidence.get("phase") == "overtime":
        complete_hud = evidence.get("known_cards", 0) == 4 and evidence.get("elixir_score", 0) >= .95
        continuing = evidence.get("recent_battle") and evidence.get("known_cards", 0) >= 2
        return bool(numeric and (complete_hud or continuing))
    return bool(score >= .95 and numeric)


def similarity(a, b):
    a = cv2.cvtColor(cv2.resize(a, (64, 64)), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(b, (64, 64)), cv2.COLOR_BGR2GRAY)
    if a.std() < 3 or b.std() < 3:
        return 0.0
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def load_anchors(directory):
    paths = [directory / "anchor.png", *sorted(directory.glob("anchor.sample-*.png"))]
    return [image for path in paths if path.exists()
            if (image := cv2.imread(str(path))) is not None]


def save_templates(frame, profile: Profile, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for card, rect in zip(profile.cards, profile.slots):
        if not cv2.imwrite(str(directory / f"{card}.png"), crop(frame, rect)):
            raise ValueError("Unable to write card template")
    if not cv2.imwrite(str(directory / "anchor.png"), crop(frame, profile.anchor)):
        raise ValueError("Unable to write battle anchor")


def perceive(frame, profile: Profile, directory: Path):
    invalid = {"valid": False, "battle": False, "hand": [None] * 4, "elixir": None,
               "confidence": 0., "reason": "Calibration resolution mismatch"}
    if frame.shape[:2] != (profile.height, profile.width):
        return invalid
    anchors = load_anchors(directory)
    if not anchors:
        return {**invalid, "reason": "Battle anchor missing"}
    battle_score = max(similarity(crop(frame, profile.anchor), anchor) for anchor in anchors)
    templates = {}
    for card in profile.deck:
        paths = [directory / f"{card}.png", *sorted(directory.glob(f"{card}.sample-*.png"))]
        images = [cv2.imread(str(path)) for path in paths if path.exists()]
        templates[card] = [image for image in images if image is not None]
    hand, scores = [], []
    for rect in profile.slots:
        ranked = sorted([(max(similarity(crop(frame, rect), image) for image in images), card)
                         for card, images in templates.items() if images], reverse=True)
        accepted = len(ranked) >= 2 and ranked[0][0] >= .99 and ranked[0][0] - ranked[1][0] >= .05
        hand.append(ranked[0][1] if accepted else None)
        scores.append(ranked[0][0] if accepted else 0.)
    hsv = cv2.cvtColor(crop(frame, profile.elixir), cv2.COLOR_BGR2HSV)
    purple = cv2.inRange(hsv, np.array([125, 90, 70]), np.array([175, 255, 255])) > 0
    occupied = (purple.mean(axis=0) > .5).astype(np.uint8)[None, :]
    # The visible bar has narrow separators between elixir units.
    occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0].astype(bool)
    # Accept a dense left-anchored prefix, tolerating the bar's separators.
    # Count only observed fill, then subtract one elixir; never fill a large missing region.
    filled_columns = np.flatnonzero(occupied)
    end = int(filled_columns[-1]) + 1 if len(filled_columns) else 0
    dense_prefix = occupied[:end].mean() >= .85 if end else True
    elixir = float(max(0., np.floor(10 * occupied.mean()) - 1)) if dense_prefix else None
    confidence = max(0., min(scores + [battle_score]))
    valid = battle_score >= .99 and confidence >= .99 and len(set(hand)) == 4 and None not in hand
    valid = valid and elixir is not None
    return {"valid": bool(valid), "battle": battle_score >= .99, "hand": hand, "elixir": elixir,
            "confidence": confidence, "battle_score": battle_score,
            "reason": "Accepted template baseline" if valid else "Uncertain hand, battle anchor or elixir",
            "elixir_semantics": "conservative color-derived lower bound, unvalidated on real frames",
            "entities": [], "timer": None, "tower_hp": None}
