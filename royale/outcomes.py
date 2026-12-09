"""Read a visible result screen. Missing evidence is not a loss, draw, or win."""
from __future__ import annotations

import re
import cv2
import numpy as np
from royale import store
from royale.vision import crop, similarity


def classify_play_again(lines, shape, *, verified_result_layout=False):
    """Locate an explicit rematch button, corroborated by an end-of-match label."""
    height, width = shape[:2]
    words = []
    for entry in lines or []:
        if len(entry) != 3:
            continue
        box, text, confidence = entry
        try:
            points = np.asarray(box, dtype=float)
            confidence = float(confidence)
        except (TypeError, ValueError):
            continue
        if (points.shape != (4, 2) or not np.isfinite(points).all()
                or not np.isfinite(confidence) or confidence < .65
                or (points < 0).any() or (points[:, 0] >= width).any()
                or (points[:, 1] >= height).any()):
            continue
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        if x2 <= x1 or y2 <= y1:
            continue
        words.append({"text": re.sub("[^a-z0-9]", "", str(text).lower()),
                      "box": [float(x1), float(y1), float(x2), float(y2)],
                      "score": confidence})
    labels = [word for word in words
              if word["text"] in ("winner", "victory", "defeat", "draw", "matchover", "battleover")
              and word["box"][3] < .8 * height]
    if not labels:
        return None
    buttons = [word for word in words if word["text"] == "playagain" and word["score"] >= .8]
    # The outlined two-line game font scores lower than ordinary text, and
    # OCR boxes include borders that can overlap between adjacent lines.
    for play in (word for word in words if word["text"] == "play"
                 or verified_result_layout and word["text"] == "pla" and word["score"] >= .7):
        for again in (word for word in words if word["text"] == "again"):
            px1, py1, px2, py2 = play["box"]
            ax1, ay1, ax2, ay2 = again["box"]
            stacked = (abs((px1 + px2 - ax1 - ax2) / 2) <= .05 * width
                       and ay1 > py1 and ay2 > py2
                       and -.25 * min(py2 - py1, ay2 - ay1) <= ay1 - py2 <= .035 * height)
            inline = (abs((py1 + py2 - ay1 - ay2) / 2) <= .015 * height
                      and 0 <= ax1 - px2 <= .04 * width
                      and min(play["score"], again["score"]) >= .8)
            if stacked or inline:
                buttons.append({"box": [min(px1, ax1), min(py1, ay1), max(px2, ax2), max(py2, ay2)],
                                "score": min(play["score"], again["score"])})
    buttons = [button for button in buttons
               if button["box"][1] >= .7 * height
               and .1 * width <= (button["box"][0] + button["box"][2]) / 2 <= .9 * width]
    if len(buttons) != 1:
        return None
    button = buttons[0]
    label = max(labels, key=lambda word: word["score"])
    x1, y1, x2, y2 = button["box"]
    return {"target": [round((x1 + x2) / 2), round((y1 + y2) / 2)],
            "score": min(button["score"], label["score"]),
            "source": "visible_play_again_ocr", "button_box": button["box"], "label_box": label["box"]}


class PlayAgainReader:
    def __init__(self):
        self.engine = None
        self.cached = None

    def read(self, image, *, verified_result_layout=False):
        if not image.size or image.std() < 3:
            self.cached = None
            return None
        if (self.cached and image.shape == self.cached["shape"]
                and self.cached.get("verified_result_layout", False) == verified_result_layout):
            matched = True
            for region, template in self.cached["patches"]:
                current = crop(image, region)
                delta = np.abs(current.astype(np.float32) - template.astype(np.float32)).mean() / 255
                if delta >= .035 or similarity(current, template) < .99:
                    matched = False
                    break
            if matched:
                return self.cached["reading"]
        self.cached = None
        if self.engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self.engine = RapidOCR(use_angle_cls=False)
        lines, _ = self.engine(image)
        reading = classify_play_again(lines, image.shape, verified_result_layout=verified_result_layout)
        if reading:
            # OCR can exceed the dispatch deadline. Later fresh frames recheck
            # both text patches instead of reusing a stale screen or coordinate.
            patches = []
            for name in ("button_box", "label_box"):
                x1, y1, x2, y2 = reading[name]
                x1, y1, x2, y2 = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
                region = (x1, y1, x2 - x1, y2 - y1)
                patches.append((region, crop(image, region).copy()))
            self.cached = {"shape": image.shape, "reading": reading, "patches": patches,
                           "verified_result_layout": verified_result_layout}
        return reading


def classify_result(lines, shape):
    height, width = shape[:2]
    words = {}
    for entry in lines or []:
        if len(entry) != 3:
            continue
        box, text, confidence = entry
        try:
            points = np.asarray(box, dtype=float)
            confidence = float(confidence)
        except (TypeError, ValueError):
            continue
        if (points.shape != (4, 2) or not np.isfinite(points).all()
                or not np.isfinite(confidence) or confidence < .9):
            continue
        x, y = points.mean(axis=0)
        if not 0 <= x < width or not 0 <= y < height:
            continue
        token = re.sub("[^a-z]", "", str(text).lower())
        if token in ("winner", "vs", "ok", "draw"):
            words.setdefault(token, []).append({"x": float(x), "y": float(y),
                                                "score": float(confidence), "box": points.tolist()})
    ok = [w for w in words.get("ok", []) if .2 * width < w["x"] < .8 * width and w["y"] > .8 * height]
    versus = [w for w in words.get("vs", []) if .2 * height < w["y"] < .7 * height]
    if len(ok) != 1 or len(versus) != 1:
        return None
    winners = words.get("winner", [])
    if not winners and len(words.get("draw", [])) == 1:
        label, outcome = words["draw"][0], "draw"
    elif len(winners) == 1 and (
            max(p[1] for p in winners[0]["box"]) < min(p[1] for p in versus[0]["box"])
            or min(p[1] for p in winners[0]["box"]) > max(p[1] for p in versus[0]["box"])):
        label = winners[0]
        outcome = "win" if label["y"] > versus[0]["y"] else "loss"
    else:
        return None
    return {"outcome": outcome, "source": "visible_result_ocr",
            "score": min(label["score"], ok[0]["score"], versus[0]["score"]),
            "evidence": {"label": label, "versus": versus[0], "ok": ok[0]},
            "semantics": "Player occupies the bottom side in the calibrated MuMu battle"}


class ResultReader:
    def __init__(self, directory=None):
        self.templates = {}
        self.manifest = store.read_json(directory / "result-templates.json", {}) if directory else {}
        if self.manifest:
            if self.manifest.get("label_kind") != "visually_reviewed_result_layout":
                raise ValueError("Result layout is not reviewed")
            for name in ("winner", "versus", "ok"):
                entry = self.manifest[name]
                path = store.contained(directory, entry["image"])
                if store.sha256(path) != entry["sha256"]:
                    raise ValueError("Result template integrity mismatch")
                image = cv2.imread(str(path))
                if image is None or cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std() < 3:
                    raise ValueError("Result template is unreadable")
                self.templates[name] = image
        self.engine = None
        self.rematch_reader = None

    def read(self, image):
        if self.templates:
            return self.read_templates(image)
        if self.engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self.engine = RapidOCR(use_angle_cls=False)
        lines, _ = self.engine(image)
        return classify_result(lines, image.shape)

    def read_templates(self, image):
        width, height = self.manifest["reference_size"]
        if image.shape[:2] != (height, width):
            return None
        button = crop(image, self.manifest["ok"]["region"])
        legacy_button = (button.shape == self.templates["ok"].shape
                         and similarity(button, self.templates["ok"]) >= .99)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        matches = {}
        for name in ("winner", "versus"):
            x, y, w, h = self.manifest[name]["search"]
            template = cv2.cvtColor(self.templates[name], cv2.COLOR_BGR2GRAY)
            region = gray[y:y + h, x:x + w]
            if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
                return None
            response = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(response)
            if not np.isfinite(score) or score < .93:
                return None
            matches[name] = {"score": score,
                             "x": x + point[0] + template.shape[1] / 2,
                             "y": y + point[1] + template.shape[0] / 2}
        minimum_separation = (self.templates["winner"].shape[0] + self.templates["versus"].shape[0]) / 2
        if abs(matches["winner"]["y"] - matches["versus"]["y"]) <= minimum_separation:
            return None
        terminal_button = None
        if not legacy_button:
            if self.rematch_reader is None:
                self.rematch_reader = PlayAgainReader()
            # Winner and VS are freshly matched reviewed templates. This allows
            # the current two-line button without trusting low-confidence outcome OCR.
            terminal_button = self.rematch_reader.read(image, verified_result_layout=True)
            if terminal_button is None:
                return None
            matches["terminal_button"] = terminal_button
        return {"outcome": "win" if matches["winner"]["y"] > matches["versus"]["y"] else "loss",
                "source": "reviewed_result_templates", "evidence": matches,
                "score": min(matches[name]["score"] for name in ("winner", "versus")),
                "terminal_button": "play_again" if terminal_button else "ok",
                "semantics": "Bottom player relative to the visible VS marker; correlation, not accuracy"}
