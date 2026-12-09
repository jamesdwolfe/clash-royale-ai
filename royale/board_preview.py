"""Read-only live reconstruction. Forecasts never enter captured evidence or send inputs."""
from __future__ import annotations

import copy
import math
import time

import cv2
import numpy as np
from rich.text import Text

from royale.board_state import TOWERS
from royale.board_tracking import board_coverage
from royale.board_vision import overlay
from royale.spell_targeting import CARD_DRAG_SECONDS, spell_forecast

TOWER_TILES = {"own_left": (3, 25), "own_right": (14, 25), "own_king": (8.5, 29),
               "enemy_left": (3, 6), "enemy_right": (14, 6), "enemy_king": (8.5, 2)}
COLORS = {"own": (225, 195, 95), "enemy": (110, 115, 245), "unknown": (160, 160, 160)}
TEXT, MUTED, GOLD = (225, 231, 233), (150, 157, 162), (100, 218, 245)


def reconstruct(observation, profile, decision=None, *, horizon=1., now=None):
    """Serializable scene with tower HP, separating observation from prediction."""
    if not math.isfinite(horizon) or not 0 <= horizon <= 3:
        raise ValueError("Preview horizon must be between zero and three seconds")
    now = time.monotonic() if now is None else now
    captured = observation.get("captured")
    age = now - captured if isinstance(captured, (int, float)) and math.isfinite(captured) else None
    fresh = age is not None and 0 <= age <= .5 and bool(observation.get("battle"))
    decision = decision or {}
    aligned = (observation.get("frame_id") is not None
               and decision.get("frame_id") == observation["frame_id"])
    aim = copy.deepcopy(decision) if fresh and aligned else {}
    timing = {**observation, "live_spell_timing": True,
              "observation_age_seconds": max(0., age or 0.),
              "input_delay_seconds": observation.get("input_delay_seconds", CARD_DRAG_SECONDS)}
    forecast = None
    if aim.get("card") and aim.get("tile"):
        # Prefer the exact decision-time targeting horizon when the policy recorded it.
        forecast = copy.deepcopy(aim.get("spell_forecast"))
        if forecast is None:
            forecast = spell_forecast(timing, profile, aim["card"], aim["tile"])
    entities = []
    for entity in observation.get("entities", []):
        if not entity.get("visible"):
            continue
        item = copy.deepcopy(entity)
        item.update(projected_tile=None, impact_tile=None)
        velocity = np.asarray(entity.get("velocity", [0., 0.]), dtype=float)
        point = np.asarray(entity["tile"], dtype=float)
        if fresh and entity.get("motion_samples", 0) >= 2 and np.isfinite(velocity).all():
            def project(seconds):
                return np.clip(point + velocity * seconds, [0, 0], [17, 31]).tolist()
            item["projected_tile"] = project(horizon + max(0., age))
            if forecast:
                item["impact_tile"] = project(forecast["frame_to_impact_seconds"])
        entities.append(item)
    towers = []
    for name in TOWERS:
        reading = (observation.get("towers") or {}).get(name, {})
        valid = bool(reading.get("valid"))
        towers.append({"name": name, "team": name.split("_")[0], "tile": list(TOWER_TILES[name]),
                       "hp": reading.get("hp") if valid else None,
                       "max_hp": reading.get("max_hp") if valid else None,
                       "destroyed": bool(valid and reading.get("hp") == 0)})
    coverage = board_coverage(observation)
    warnings = list(coverage["warnings"])
    if not fresh:
        warnings.insert(0, "Stale/unavailable frame: forecasts and action marker hidden")
    elif decision and not aligned:
        warnings.insert(0, "Decision from another frame: action marker hidden")
    return {"schema": "board-preview-v1", "frame_id": observation.get("frame_id"),
            "fresh": fresh, "age_seconds": age, "horizon_seconds": horizon,
            "entities": entities, "towers": towers, "decision": aim, "spell_forecast": forecast,
            "policy_strategy": getattr(profile, "policy_strategy", "unknown"),
            "coverage": coverage, "warnings": warnings}


def render_board(scene, frame=None, observation=None, profile=None, *, frozen=False, page=0):
    """Pure OpenCV renderer, also usable in offline tests without a display."""
    canvas = np.full((1020, 1440, 3), (25, 29, 32), dtype=np.uint8)

    def text(value, x, y, color=TEXT, size=.48):
        cv2.putText(canvas, str(value), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

    text("BOARD INSPECTOR / READ ONLY", 20, 30, GOLD, .7)
    age = scene["age_seconds"]
    stamp = "?" if age is None else f"{age * 1000:.0f}ms"
    state = "FROZEN" if frozen else "LIVE" if scene["fresh"] else "STALE / NO BATTLE"
    text(f"{state}   frame {scene['frame_id']}   age {stamp}", 20, 57)
    text("Detector recall unmeasured; missing units are possible", 910, 57, GOLD, .43)
    text("F freeze/resume   [ / ] forecast -/+0.25s   N/P unit pages   Esc close", 20, 83, MUTED)
    text("CAPTURE + CV EVIDENCE", 20, 114, GOLD)
    text(f"RECONSTRUCTION / +{scene['horizon_seconds']:.2f}s MOTION ESTIMATE", 468, 114, GOLD)
    if frame is not None:
        image = frame.copy()
        if profile and observation and observation.get("frame_id") == scene["frame_id"]:
            image = overlay(image, observation, profile)
        scale = min(420 / image.shape[1], 742 / image.shape[0])
        w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
        canvas[130:130 + h, 20:20 + w] = cv2.resize(image, (w, h))
    else:
        text("No capture", 20, 150, MUTED)

    origin, cell = (468, 132), 23
    def point(tile):
        return (round(origin[0] + (tile[0] + .5) * cell),
                round(origin[1] + (tile[1] + .5) * cell))
    for x in range(19):
        cv2.line(canvas, (origin[0] + x * cell, origin[1]),
                 (origin[0] + x * cell, origin[1] + 32 * cell), (48, 54, 53), 1)
    for y in range(33):
        cv2.line(canvas, (origin[0], origin[1] + y * cell),
                 (origin[0] + 18 * cell, origin[1] + y * cell), (48, 54, 53), 1)
    cv2.line(canvas, point((-.5, 15.5)), point((17.5, 15.5)), (140, 100, 60), 5)
    for x in (3, 14):
        cv2.line(canvas, point((x - 1, 15.5)), point((x + 1, 15.5)), (125, 150, 165), 9)
    for tower in scene["towers"]:
        x, y = point(tower["tile"])
        color = MUTED if tower["destroyed"] else COLORS[tower["team"]]
        cv2.rectangle(canvas, (x - 21, y - 22), (x + 21, y + 22), color, 2)
        text("K" if tower["name"].endswith("king") else "T", x - 6, y + 4, color)
        text("?" if tower["hp"] is None else tower["hp"], x - 20, y + 38, color, .4)
    for entity in scene["entities"]:
        x, y = point(entity["tile"])
        color = COLORS.get(entity.get("team"), COLORS["unknown"])
        error = entity.get("position_uncertainty_tiles", 0.)
        if error:
            cv2.circle(canvas, (x, y), max(1, min(100, round(error * cell))), (72, 77, 81), 1)
        if entity["projected_tile"] is not None:
            end = point(entity["projected_tile"])
            cv2.arrowedLine(canvas, (x, y), end, color, 1, tipLength=.2)
            cv2.circle(canvas, end, 8, color, 1)
        cv2.circle(canvas, (x, y), 6, color, -1)
        text(f"#{entity.get('track_id', '?')}", x + 8, y - 4, color, .36)
    aim, forecast = scene["decision"], scene["spell_forecast"]
    if aim.get("tile"):
        center = point(aim["tile"])
        cv2.drawMarker(canvas, center, GOLD, cv2.MARKER_CROSS, 25, 2)
        if forecast:
            cv2.circle(canvas, center, round(forecast["radius_tiles"] * cell), GOLD, 2)
            for entity in scene["entities"]:
                if entity["impact_tile"] is not None:
                    cv2.drawMarker(canvas, point(entity["impact_tile"]), GOLD, cv2.MARKER_TILTED_CROSS, 9, 1)

    x = 910
    coverage = scene["coverage"]
    text("INPUT COVERAGE / NOT ACCURACY", x, 114, GOLD)
    for row, line in enumerate([
        f"Units {coverage['visible_units']} / position and motion",
        f"Tower HP {coverage['tower_hp_known']}/6",
        f"Board encoder: 32 slots / omitted {coverage['board_encoder_omitted']}",
        "Replay neural net: no unit tensors",
        ("Board tactics: units + tower HP + motion" if scene["policy_strategy"] == "board_assisted"
         else "Board tactics: disabled by profile"),
        "In-flight projectile CV: unavailable",
    ]):
        text(line, x, 145 + row * 23, MUTED if row >= 3 else TEXT)
    text("PROPOSED ACTION (NOT EXECUTION)", x, 300, GOLD)
    text(aim.get("action") or "No aligned, fresh decision", x, 326)
    if forecast:
        text(f"Impact +{forecast['frame_to_impact_seconds']:.2f}s / radius {forecast['radius_tiles']} tiles",
             x, 351)
        text(f"Estimated targets: {forecast['hit_track_ids']}", x, 376, MUTED)
    elif aim.get("tile"):
        text("Cross = proposed unit placement; combat not simulated", x, 351, MUTED, .43)
    entities = scene["entities"]
    pages = max(1, math.ceil(len(entities) / 14))
    page %= pages
    text(f"UNIT EVIDENCE / PAGE {page + 1}/{pages}  (N/P)", x, 411, GOLD)
    for row, entity in enumerate(entities[page * 14:(page + 1) * 14]):
        tx, ty = entity["tile"]
        identity = entity.get("unit") or entity.get("card") or "unknown"
        color = COLORS.get(entity.get("team"), COLORS["unknown"])
        text(f"#{entity.get('track_id', '?')} {entity.get('team', '?')} {identity}"[:62],
             x, 438 + row * 28, color, .42)
        text(f"    [{tx:.1f},{ty:.1f}] conf {entity.get('confidence', 0):.2f}",
             x, 451 + row * 28, MUTED, .36)
    text("Solid = observed  /  hollow = forecast  /  grey ring = position uncertainty", 20, 899, MUTED)
    text("Yellow cross/ring = proposed aim/blast", 20, 922, MUTED)
    text("Approximate motion only: no collision, retargeting, damage, or full combat rollout.", 20, 945, GOLD)
    warnings = scene["warnings"][:2]
    for row, warning in enumerate(warnings):
        text(warning, 20, 971 + row * 22, GOLD)
    return canvas


def board_text(scene, columns, rows):
    """Crisp terminal-cell arena, without a second capture, evidence list, or window."""
    if columns < 1 or rows < 1:
        return Text("")
    width = min(columns, max(1, int(rows * 36 / 32)))
    height = min(rows, max(1, round(width * 32 / 36)))
    colors = {"own": "#92bfc9", "enemy": "#e8908b", "unknown": "#929b9a"}
    backgrounds = []
    for row in range(height):
        line = []
        for col in range(width):
            x, y = int(col * 18 / width), int(row * 32 / height)
            ground = "#202e29" if (x + y) % 2 else "#23322d"
            if 15 <= y <= 16:
                ground = "#65573d" if 2 <= x <= 4 or 13 <= x <= 15 else "#284958"
            line.append(ground)
        backgrounds.append(line)
    cells = [[(" ", "#34443c") for _ in range(width)] for _ in range(height)]

    def point(tile):
        return (max(0, min(width - 1, round((tile[0] + .5) / 18 * (width - 1)))),
                max(0, min(height - 1, round((tile[1] + .5) / 32 * (height - 1)))))

    def label(x, y, value, color, background=None):
        if not 0 <= y < height:
            return
        value = str(value)[:width]
        left = max(0, min(width - len(value), x - len(value) // 2))
        for offset, char in enumerate(value):
            cells[y][left + offset] = (char, color)
            if background:
                backgrounds[y][left + offset] = background

    for entity in scene["entities"]:
        predicted = entity.get("projected_tile")
        if predicted is None:
            continue
        x, y = point(entity["tile"])
        end_x, end_y = point(predicted)
        steps = max(abs(end_x - x), abs(end_y - y))
        color = colors.get(entity.get("team"), colors["unknown"])
        for step in range(1, steps + 1):
            label(round(x + (end_x - x) * step / steps),
                  round(y + (end_y - y) * step / steps), ".", color)

    for tower in scene["towers"]:
        x, y = point(tower["tile"])
        color = "#667779" if tower["destroyed"] else colors[tower["team"]]
        symbol = "K" if tower["name"].endswith("king") else "T"
        label(x, y, f"[{symbol}]" if width >= 28 else symbol, color, "#344139")
        label(x, y + 1, "?" if tower["hp"] is None else tower["hp"], color)

    occupied = {}
    for entity in scene["entities"]:
        occupied.setdefault(point(entity["tile"]), []).append(entity)
    for (x, y), entities in occupied.items():
        entity = entities[0]
        teams = {e.get("team") for e in entities}
        color = colors.get(entity.get("team"), colors["unknown"]) if len(teams) == 1 else "#e5d7a9"
        identity = entity.get("unit") or entity.get("card") or "?"
        parts = identity.split("-")
        short = "".join(p[0] for p in parts[:2]) if len(parts) > 1 else identity[:2]
        label(x, y, str(len(entities)) if len(entities) > 1 else short.upper(), color, "#39443f")

    aim, forecast = scene["decision"], scene["spell_forecast"]
    if aim.get("tile"):
        if forecast:
            tx, ty = aim["tile"]
            radius = forecast["radius_tiles"]
            for angle in np.linspace(0, 2 * math.pi, 64, endpoint=False):
                tile = (tx + math.cos(angle) * radius, ty + math.sin(angle) * radius)
                if 0 <= tile[0] <= 17 and 0 <= tile[1] <= 31:
                    x, y = point(tile)
                    if cells[y][x][0] == " ":
                        label(x, y, ":", "#e5d7a9")
        label(*point(aim["tile"]), "X", "#e5d7a9")
    text = Text(no_wrap=True, overflow="crop")
    for y, row in enumerate(cells):
        for x, (char, color) in enumerate(row):
            text.append(char, style=f"{color} on {backgrounds[y][x]}")
        if y < height - 1:
            text.append("\n")
    return text
