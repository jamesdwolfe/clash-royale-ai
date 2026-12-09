"""Visible HUD, unit positions and temporal state; only tower health is measured."""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

from royale.board_state import ActionMemory, SCHEMA, Tracker
from royale.board_tracking import board_coverage
from royale.cards import CARDS, base_card
from royale.deck_detection import DeckDetection
from royale.opponent import OpponentBelief
from royale.vision import battle_ready, crop, load_anchors, perceive, similarity


class NumericOCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR(use_text_det=False, use_angle_cls=False)

    def read(self, image, clock=False):
        if not image.size:
            return None
        results, _ = self.engine(image)
        if not results or len(results) != 1:
            return None
        text, score = results[0][1].replace(" ", ""), float(results[0][2])
        if score < .65:
            return None
        pattern = r"([0-9]{1,2}):([0-5][0-9])" if clock else r"[0-9]{1,5}"
        match = re.fullmatch(pattern, text)
        if not match:
            return None
        value = int(match[1]) * 60 + int(match[2]) if clock else int(text)
        return {"value": value, "score": score, "text": text}


def _inside(point, rect):
    x, y, w, h = rect
    return x <= point[0] < x + w and y <= point[1] < y + h


def unit_markers(frame, profile):
    """Fallback team/position markers, without measuring bar fill or unit health."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    scale = profile.width / 900
    polygon = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(polygon, np.array(profile.arena, dtype=np.int32), 255)
    exclusions = list(profile.unit_exclusions)
    for rect in profile.tower_regions.values():
        x, y, w, h = rect
        exclusions.append((x - 45 * scale, y - 15 * scale, w + 85 * scale, h + 60 * scale))
    detections = []
    for team in ("own", "enemy"):
        if team == "own":
            mask = cv2.inRange(hsv, np.array([85, 90, 100]), np.array([115, 255, 255]))
        else:
            mask = cv2.inRange(hsv, np.array([160, 110, 85]), np.array([179, 255, 255]))
            mask |= cv2.inRange(hsv, np.array([0, 130, 85]), np.array([7, 255, 255]))
        mask &= polygon
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (30 * scale <= w <= 145 * scale and 18 * scale <= h <= 34 * scale
                    and 1.3 <= w / h <= 8):
                continue
            # A CR unit bar is attached to a taller level badge. Isolate the
            # horizontal bar and remove that badge rather than treating it as HP.
            row_fill = (mask[y:y + h, x:x + w] > 0).sum(axis=1)
            band = np.flatnonzero(row_fill >= .65 * w)
            if not len(band) or band[-1] - band[0] + 1 > h * .8:
                continue
            badge_width = round(.9 * h)
            x, y, w, h = x + badge_width, y + int(band[0]), w - badge_width, int(band[-1] - band[0] + 1)
            if w < 8 * scale:
                continue
            if any(_inside((x + w / 2, y + h / 2), r) for r in exclusions):
                continue
            if (mask[y:y + h, x:x + w] > 0).mean() < .6:
                continue
            cy = min(frame.shape[0] - 1, y + h // 2)
            left, right = x, x + w
            def bar_pixel(px):
                hue, saturation, value = (int(v) for v in hsv[cy, px])
                colored = 75 <= hue <= 135 if team == "own" else hue >= 140 or hue <= 12
                return (colored and saturation >= 35 and value >= 25) or (value < 80 and saturation < 100)
            for _ in range(round(100 * scale)):
                if right >= profile.width - 1 or not bar_pixel(right):
                    break
                right += 1
            full_width = right - left
            top = max((hsv[max(0, y - offset), left:right, 2] < 140).mean() for offset in (0, 1, 2, 3))
            bottom = max((hsv[min(profile.height - 1, y + h + offset), left:right, 2] < 140).mean()
                         for offset in (-3, -2, -1, 0, 1, 2, 3))
            if min(top, bottom) < .55:
                continue
            tile = profile.screen_to_tile(x + full_width / 2, y + h)
            if not 0 <= tile[0] <= 17 or not 0 <= tile[1] <= 31:
                continue
            detections.append({"team": team, "card": None, "tile": list(tile),
                               "bbox": [x, y, full_width, h],
                               "confidence": .65, "position_reference": "healthbar",
                               "position_uncertainty_tiles": 3., "source": "color_unit_marker"})
    return detections


class BoardPerception:
    def __init__(self, profile, directory, ocr=None):
        self.profile, self.directory = profile, Path(directory)
        self.ocr = ocr
        self.ocr_error = None
        self.tracker, self.memory = Tracker(), ActionMemory()
        self.deck_detection = DeckDetection()
        self.opponent = OpponentBelief(profile.costs)
        self.frame_id = -1
        self.last_ocr = -float("inf")
        self.clock = {"valid": False, "elapsed": None, "remaining": None}
        self.towers, self.previous_readings = {}, {}
        self.nonbattle = 0
        self.number_elixir = None
        self.elixir_reading = None
        self.detector = None
        self.learned = None
        self.previous_hand = None
        self.clock_phase, self.clock_remaining = "regulation", None
        self.clock_accepted_at = None
        self.last_battle_captured = None
        if profile.vision_backend == "learned":
            from royale.learned_vision import LearnedVision
            self.learned = LearnedVision()
            if (self.directory / "card-prototypes.json").exists():
                self.learned.add_prototypes(self.directory, profile.deck)
        self.anchors = load_anchors(self.directory)
        self.screen_reader = None
        if (self.directory / "practice-navigation.json").exists():
            from royale.practice import PracticeNavigator
            self.screen_reader = PracticeNavigator(self.directory, profile)
        if profile.detector_manifest:
            from royale.detector import ONNXDetector
            self.detector = ONNXDetector(self.directory, profile.detector_manifest)

    def reset(self):
        self.tracker.reset()
        self.memory.reset()
        self.deck_detection.reset()
        self.opponent.reset()
        self.clock = {"valid": False, "elapsed": None, "remaining": None}
        self.previous_readings.clear()
        self.towers.clear()
        self.number_elixir = None
        self.elixir_reading = None
        self.previous_hand = None
        self.last_ocr = -float("inf")
        self.clock_phase, self.clock_remaining = "regulation", None
        self.clock_accepted_at = None
        self.last_battle_captured = None

    def _reader(self):
        if self.ocr is None and self.ocr_error is None:
            try:
                self.ocr = NumericOCR()
            except Exception as exc:
                self.ocr_error = str(exc)
        return self.ocr

    def _hud(self, frame, timestamp):
        p = self.profile
        reader = None if self.learned else self._reader()
        self.clock = {"valid": False, "elapsed": None, "remaining": None}
        self.towers = {}
        self.number_elixir = None
        if reader is None and self.learned is None:
            return
        regions = dict(p.tower_regions)
        if p.timer_region:
            regions["clock"] = p.timer_region
        if p.elixir_number_region and not self.learned:
            regions["elixir"] = p.elixir_number_region
        for name, rect in regions.items():
            if self.learned:
                kind = "timer" if name == "clock" else "elixir" if name == "elixir" else "tower_hp"
                reading = self.learned.number(frame, rect, kind)
                if kind == "tower_hp" and name in p.tower_number_regions:
                    candidates = ([reading] if reading else []) + [
                        candidate for region in p.tower_number_regions[name]
                        if (candidate := self.learned.number(frame, region, kind))]
                    # Tower skins move the HP label. Conflicting accepted crops
                    # remain unknown rather than picking a plausible number.
                    reading = (max(candidates, key=lambda candidate: candidate["score"])
                               if len({candidate["value"] for candidate in candidates}) == 1 else None)
            else:
                reading = reader.read(crop(frame, rect), clock=name == "clock")
            old = self.previous_readings.pop(name, None)
            if reading is None:
                continue
            value = reading["value"]
            phase = reading.get("phase", "regulation")
            duration = p.overtime_seconds if phase == "overtime" else p.regulation_seconds
            if name == "clock":
                if phase not in ("regulation", "overtime"):
                    continue
                if phase == "regulation" and (self.clock_phase == "overtime"
                        or self.clock_remaining is not None and value > self.clock_remaining + 1):
                    continue
                if (phase == self.clock_phase and self.clock_remaining is not None
                        and self.clock_accepted_at is not None
                        and self.clock_remaining - value > timestamp - self.clock_accepted_at + 1.5):
                    continue
                reading["phase"] = phase
            maximum = duration if name == "clock" else 10 if name == "elixir" else p.tower_max_hp.get(name, 50000)
            if not 0 <= value <= maximum:
                continue
            reading["timestamp"] = timestamp
            self.previous_readings[name] = reading
            if old is None:
                continue
            dt = timestamp - old["timestamp"]
            if not 0 < dt <= 2:
                continue
            if name == "clock":
                # A timer jump may be a new match or overtime, never silently reinterpret it.
                consistent = old.get("phase", "regulation") == phase and 0 <= old["value"] - value <= dt + 1.5
                if consistent:
                    self.clock_phase, self.clock_remaining = phase, value
                    self.clock_accepted_at = timestamp
                    elapsed = duration - value + (p.regulation_seconds if phase == "overtime" else 0)
                    self.clock = {"valid": True, "elapsed": float(elapsed),
                                  "remaining": float(value), "phase": phase,
                                  "score": min(old["score"], reading["score"]), "source": "visible_ocr"}
            elif name == "elixir":
                if value == old["value"]:
                    self.number_elixir = float(value)
            elif value == old["value"]:
                self.towers[name] = {"hp": value, "max_hp": p.tower_max_hp.get(name),
                                     "valid": True, "destroyed": value == 0,
                                     "score": min(old["score"], reading["score"]), "source": "visible_ocr"}

    def _resource(self, frame, captured):
        self.number_elixir, self.elixir_reading = None, None
        previous = self.previous_readings.get("elixir")
        reading = self.learned.number(frame, self.profile.elixir_number_region, "elixir")
        if not reading or not 0 <= reading["value"] <= 10:
            # An obscured counter is unknown, but need not erase recent evidence.
            # A later accepted value must still agree within the two-second window.
            return
        reading["timestamp"] = captured
        self.previous_readings["elixir"] = self.elixir_reading = reading
        if previous and 0 < captured - previous["timestamp"] <= 2 and reading["value"] == previous["value"]:
            self.number_elixir = float(reading["value"])

    def battle_frame(self, frame, captured):
        if self.learned and frame.shape[:2] == (self.profile.height, self.profile.width):
            score = max((similarity(crop(frame, self.profile.anchor), anchor) for anchor in self.anchors),
                        default=0.)
            corroboration = None
            if score < .99:
                reading = self.learned.number(frame, self.profile.timer_region, "timer")
                if (reading and reading["score"] >= .98 and reading.get("phase") == "overtime"
                        and 0 <= reading["value"] <= self.profile.overtime_seconds):
                    hand, _ = self.learned.hand(frame, self.profile)
                    resource = self.learned.number(frame, self.profile.elixir_number_region, "elixir")
                    corroboration = {"phase": "overtime", "timer_score": reading["score"],
                                     "remaining": reading["value"],
                                     "known_cards": len({c for c in hand if c in self.profile.deck}),
                                     "elixir_score": resource["score"] if resource and 0 <= resource["value"] <= 10 else 0,
                                     "recent_battle": self.last_battle_captured is not None
                                     and 0 <= captured - self.last_battle_captured <= 2}
                elif (.95 <= score and reading and reading["score"] >= .98
                      and 0 <= reading["value"] <= self.profile.regulation_seconds):
                    corroboration = {"timer_score": reading["score"], "remaining": reading["value"]}
            observation = {"valid": False, "battle": True,
                           "battle_score": score, "battle_corroboration": corroboration,
                           "hand": [None] * 4, "elixir": None, "confidence": 0.,
                           "reason": "Waiting for stable learned visual state"}
            observation["battle"] = battle_ready(observation)
            # The regulation banner can animate before the overtime timer appears.
            # This is a bounded no-input transition, never a recognized battle.
            if (not observation["battle"] and self.clock_phase == "regulation"
                    and self.clock_remaining is not None and self.clock_remaining <= 3
                    and self.last_battle_captured is not None
                    and 0 <= captured - self.last_battle_captured <= 2
                    and reading and reading["score"] >= .95
                    and reading.get("phase", "regulation") == "regulation"
                    and 0 <= reading["value"] <= 3):
                hand, _ = self.learned.hand(frame, self.profile)
                resource = self.learned.number(frame, self.profile.elixir_number_region, "elixir")
                observation["battle_transition"] = bool(
                    len({c for c in hand if c in self.profile.deck}) == 4
                    and resource and resource["score"] >= .98 and 0 <= resource["value"] <= 10)
            return observation
        return perceive(frame, self.profile, self.directory)

    def process(self, frame, frame_id, captured):
        started = time.monotonic()
        if frame_id <= self.frame_id:
            raise ValueError("Out-of-order perception frame")
        self.frame_id = frame_id
        if self.learned:
            observation = self.battle_frame(frame, captured)
        else:
            observation = perceive(frame, self.profile, self.directory)
        observation.update(schema=SCHEMA, frame_id=frame_id, captured=captured, history_complete=False)
        stages = {"battle_gate_ms": (time.monotonic() - started) * 1000}
        observation["perception_stages"] = stages
        observation["screen"] = "battle" if observation["battle"] else "unknown"
        if not observation["battle"]:
            self.deck_detection.observe([], None, captured)
            if self.screen_reader and frame.shape[:2] == (self.profile.height, self.profile.width):
                from royale.practice import screen_notice
                state, _ = self.screen_reader.screen(frame)
                # Screen labels explain a blocked state; they never promote it to battle.
                observation["screen"] = state if state != "battle" else "unknown"
                observation["reason"] = screen_notice(observation["screen"])
            self.nonbattle += 1
            if self.nonbattle >= 3 and not observation.get("battle_transition"):
                self.reset()
            observation.update(entities=[], towers={}, clock={"valid": False, "elapsed": None, "remaining": None},
                               events=[], ability={"known": False, "ready": False}, board_ready=False)
            observation["board_coverage"] = board_coverage(observation)
            return observation
        self.nonbattle = 0
        self.last_battle_captured = captured
        hud_started = time.monotonic()
        if captured - self.last_ocr >= .35:
            self._hud(frame, captured)
            self.last_ocr = captured
        if self.learned:
            self._resource(frame, captured)
        stages["hud_recognition_ms"] = (time.monotonic() - hud_started) * 1000
        observation.update(clock=dict(self.clock), towers=dict(self.towers), tower_hp=dict(self.towers),
                           timer=self.clock.get("remaining"), elixir_estimate=self.number_elixir)
        if self.learned:
            hand_started = time.monotonic()
            hand, evidence = self.learned.hand(frame, self.profile)
            next_evidence = (self.learned.next_card(frame, self.profile)
                             if self.profile.next_card_region else None)
            stages["hand_recognition_ms"] = (time.monotonic() - hand_started) * 1000
            detected = self.deck_detection.observe(evidence, next_evidence, captured)
            observation.update(detected_deck=detected, next_card_evidence=next_evidence)
            hand_valid = None not in hand and len(set(hand)) == 4
            stable = hand_valid and hand == self.previous_hand
            self.previous_hand = hand if hand_valid else None
            observation.update(hand=hand, hand_evidence=evidence, hand_accepted=stable,
                               hand_source="learned_embedding", elixir=self.number_elixir,
                               elixir_reading=self.elixir_reading,
                               elixir_verified=self.number_elixir is not None,
                               confidence=min(e["similarity"] for e in evidence),
                               valid=bool(stable and self.number_elixir is not None),
                               elixir_semantics="temporally confirmed visible OCR",
                               reason="Accepted learned visual state" if stable and self.number_elixir is not None
                               else "Waiting for stable hand and elixir readings")
            mismatch = sorted({e["card"] for e in evidence if e.get("recognized")
                               and e.get("deck_card") is None and e.get("card") in CARDS})
            if mismatch:
                observation["deck_mismatch"] = mismatch
                progress = (" Conflicting card readings; set the deck manually." if detected["conflict"]
                            else " All eight detected; use :deck sync or press d to review."
                            if detected["complete"] else
                            f" {len(detected['cards'])}/8 detected. Press d to set the current deck.")
                observation["reason"] = ("Deck reading uncertain: " + ", ".join(mismatch) + "."
                                         + " Waiting for a matching hand." + progress)
        elif self.number_elixir is not None and observation["elixir"] is not None:
            observation["elixir"] = min(observation["elixir"], self.number_elixir)
        # The learned detector already supplies team and feet; no bar scan is needed.
        units_started = time.monotonic()
        bars = [] if self.learned else unit_markers(frame, self.profile)
        detections = (self.learned.units(frame, self.profile, bars) if self.learned else
                      self.detector.detect(frame, self.profile, bars) if self.detector else bars)
        stages["unit_detection_ms"] = (time.monotonic() - units_started) * 1000
        # Preserve the model input shape with an explicitly unknown unit-HP channel.
        detections = [{**entity, "health_fraction": None} for entity in detections]
        observation["entities"] = self.tracker.update(detections, captured)
        observation["recent_enemy_positions"] = self.tracker.recent_enemy_positions(captured)
        observation["entity_mode"] = ("learned_tile_detector" if self.learned else
                                      "onnx_detector" if self.detector else "unclassified_team_markers")
        observation["board_ready"] = bool((self.learned or self.detector)
                                         and observation["valid"] and self.clock["valid"])
        ability = {"known": False, "ready": False, "card": self.profile.ability_card}
        ability_template = self.directory / "ability-ready.png"
        if self.profile.ability_card and self.profile.ability_region and ability_template.exists():
            template = cv2.imread(str(ability_template))
            if template is not None:
                match = similarity(crop(frame, self.profile.ability_region), template)
                alive = any(base_card(e.get("card") or "") == base_card(self.profile.ability_card)
                            and e["team"] == "own"
                            for e in observation["entities"])
                ability = {"known": True, "ready": match >= .99 and alive,
                           "card": self.profile.ability_card, "score": max(0., match),
                           "cost": self.profile.ability_cost, "active_unit_observed": alive}
        observation["ability"] = ability
        self.memory.observe(observation, self.profile)
        observation["events"] = [dict(e) for e in self.memory.events]
        observation["opponent_belief"] = self.opponent.observe(observation)
        observation["events"] = sorted(
            observation["events"] + [dict(e) for e in self.opponent.events],
            key=lambda e: e.get("time") if e.get("time") is not None else -1)[-64:]
        observation["history_complete"] = bool(self.clock.get("valid") and self.memory.previous)
        observation["board_coverage"] = board_coverage(observation)
        observation["perception_ms"] = round((time.monotonic() - started) * 1000, 2)
        observation["ocr_error"] = self.ocr_error
        return observation


def overlay(frame, observation, profile):
    image = frame.copy()
    colors = {"own": (240, 190, 90), "enemy": (90, 90, 240), "unknown": (150, 150, 150)}
    for entity in observation.get("entities", []):
        x, y, w, h = [round(v) for v in entity["bbox"]]
        color = colors.get(entity["team"], colors["unknown"])
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        label = f"#{entity['track_id']} {entity.get('card') or '?'} {entity['team']}"
        cv2.putText(image, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1)
    return image
