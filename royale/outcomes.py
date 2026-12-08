"""Read a visible result screen. Missing evidence is not a loss, draw, or win."""
from __future__ import annotations

import re
import cv2
import numpy as np
from royale import store
from royale.vision import crop, similarity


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
        if button.shape != self.templates["ok"].shape or similarity(button, self.templates["ok"]) < .99:
            return None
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
        return {"outcome": "win" if matches["winner"]["y"] > matches["versus"]["y"] else "loss",
                "source": "reviewed_result_templates", "evidence": matches,
                "score": min(v["score"] for v in matches.values()),
                "semantics": "Bottom player relative to the visible VS marker; correlation, not accuracy"}
