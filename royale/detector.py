"""Hash-pinned YOLOv8-style ONNX perception adapter, separate from gameplay policy weights."""
from __future__ import annotations

import re
import cv2
import numpy as np

from royale.store import contained, read_json, sha256


class ONNXDetector:
    def __init__(self, directory, manifest_name):
        manifest = read_json(contained(directory, manifest_name))
        if not manifest or manifest.get("format") != "yolov8-xywh-classes":
            raise ValueError("Detector requires a yolov8-xywh-classes manifest")
        if not manifest.get("license") or not manifest.get("provenance"):
            raise ValueError("Record detector provenance and license before loading")
        self.labels = manifest["labels"]
        if not self.labels or any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", c) for c in self.labels):
            raise ValueError("Invalid detector class catalog")
        self.size = int(manifest.get("input_size", 640))
        self.threshold = float(manifest.get("score_threshold", .5))
        if not 128 <= self.size <= 1280 or not .25 <= self.threshold <= 1:
            raise ValueError("Detector size/threshold outside supported bounds")
        path = contained(directory, manifest["weights"])
        if path.suffix != ".onnx" or sha256(path) != manifest["sha256"]:
            raise ValueError("Detector model integrity mismatch")
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.manifest = manifest

    def detect(self, frame, profile, bars):
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        pad_x, pad_y = (self.size - resized.shape[1]) // 2, (self.size - resized.shape[0]) // 2
        canvas[pad_y:pad_y + resized.shape[0], pad_x:pad_x + resized.shape[1]] = resized
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        rows = np.asarray(self.net.forward())
        if rows.ndim == 3 and rows.shape[0] == 1:
            rows = rows[0]
        if rows.ndim != 2:
            raise ValueError("Unexpected detector output shape")
        if rows.shape[0] == len(self.labels) + 4:
            rows = rows.T
        if rows.shape[1] != len(self.labels) + 4 or not np.isfinite(rows).all():
            raise ValueError("Detector output does not match its class catalog")
        boxes, scores, classes = [], [], []
        for row in rows:
            label = int(row[4:].argmax())
            score = float(row[4 + label])
            if score < self.threshold:
                continue
            cx, cy, w, h = row[:4]
            x = max(0, (float(cx) - float(w) / 2 - pad_x) / scale)
            y = max(0, (float(cy) - float(h) / 2 - pad_y) / scale)
            w, h = min(float(w) / scale, width - x), min(float(h) / scale, height - y)
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, w, h])
            scores.append(score)
            classes.append(label)
        kept = []
        for label in set(classes):
            ids = [i for i, c in enumerate(classes) if c == label]
            local = cv2.dnn.NMSBoxes([boxes[i] for i in ids], [scores[i] for i in ids], self.threshold, .45)
            kept.extend(ids[int(i)] for i in np.asarray(local).reshape(-1))
        result = []
        for i in sorted(kept, key=lambda i: -scores[i])[:32]:
            x, y, w, h = boxes[i]
            tile = profile.screen_to_tile(x + w / 2, y + h)
            if not 0 <= tile[0] <= 17 or not 0 <= tile[1] <= 31:
                continue
            nearby = [b for b in bars if abs(b["bbox"][0] + b["bbox"][2] / 2 - x - w / 2) < w
                      and y - 60 * profile.width / 900 <= b["bbox"][1] <= y + h / 2]
            nearby.sort(key=lambda b: abs(b["bbox"][0] + b["bbox"][2] / 2 - x - w / 2))
            bar = nearby[0] if nearby else {}
            result.append({"card": self.labels[classes[i]], "team": bar.get("team", "unknown"),
                           "tile": list(tile), "bbox": boxes[i], "confidence": scores[i],
                           "health_fraction": bar.get("health_fraction"),
                           "position_reference": "detector_bottom_center",
                           "position_uncertainty_tiles": 1., "source": "onnx_detector"})
        return result
