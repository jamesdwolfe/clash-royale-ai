"""Pinned visual models; observed confidence is never relabeled as certification."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import httpx
import numpy as np
import onnxruntime as ort

from royale import store
from royale.cards import base_card, canonical_card, deck_identity
from royale.vision import crop

REPOSITORY = "PBatch23888/clashroyale"
REVISION = "803deed741b2fa91f6a77a9a336555a0eda8e13c"
FILES = {
    "card_embedder.onnx": "54e92ad95c049ac807c8739e0d794aa370b4f34ec713188ee17e185c6b8bb9e4",
    "card_embeddings.npz": "76e024955f247d96bc788cbe7541b898715b6e55d631e48f4f70d7b887088cfc",
    "elixir_digits.onnx": "39b8ef9a1f0bd1ba1e2c8b4410990928c4e9bfcd85773ee6df1cc746b45b8f92",
    "timer_digits.onnx": "abef7808bbfe0b67b04a287f707b3a2e78e59f2983af2df9cc7c80b1c1cdcdaf",
    "tower_hp_digits.onnx": "74b5357ad631a8898f09a3fb011c4eabf84f099b13e2644d8f0a2c6f09cda760",
    "units_tiles.onnx": "65600908b448a72d94d470b234868105a3425059bbaddb365b7976d71f7d3c67",
}
# Channel order is part of the upstream model's public interchange schema.
UNITS = (
    "archer archer-queen balloon bandit barbarian barbarian-hut bat battle-healer "
    "battle-ram bomb-tower bomber bowler brawler cannon cannon-cart dark-prince "
    "dart-goblin electro-dragon electro-giant electro-spirit electro-wizard "
    "elite-barbarian elixir-collector elixir-golem-large elixir-golem-medium "
    "elixir-golem-small executioner fire-spirit firecracker fisherman flying-machine "
    "furnace giant giant-skeleton giant-snowball goblin goblin-cage goblin-drill "
    "goblin-hut golden-knight golem golemite guard heal-spirit hog hog-rider baby-dragon "
    "hunter ice-golem ice-spirit ice-wizard inferno-dragon inferno-tower knight "
    "lava-hound lava-pup little-prince lumberjack magic-archer mega-knight mega-minion "
    "mighty-miner miner minion mini-pekka monk mortar mother-witch musketeer night-witch "
    "pekka phoenix-egg phoenix-large phoenix-small prince princess ram-rider rascal-boy "
    "rascal-girl royal-ghost royal-giant royal-guardian royal-hog royal-recruit skeleton "
    "skeleton-dragon skeleton-king sparky spear-goblin tesla tombstone valkyrie "
    "wall-breaker witch wizard x-bow zappy berserker boss-bandit goblin-demolisher "
    "goblin-giant goblin-machine goblinstein goblinstein-doctor rune-giant skeleton-barrel "
    "spirit-empress spirit-empress-mounted suspicious-bush bomb"
).split()
FLYING = set(("balloon bat electro-dragon flying-machine baby-dragon inferno-dragon "
              "lava-hound lava-pup mega-minion minion phoenix-large phoenix-small "
              "skeleton-dragon skeleton-barrel spirit-empress-mounted").split())
UNIT_CARDS = {"archer": "archers", "minion": "minions", "barbarian": "barbarians",
              "bat": "bats", "skeleton": "skeletons", "spear-goblin": "spear-goblins",
              "goblin": "goblins", "elite-barbarian": "elite-barbarians",
              "royal-recruit": "royal-recruits", "royal-hog": "royal-hogs",
              "zappy": "zappies", "wall-breaker": "wall-breakers"}
LICENSE = """MIT License

Copyright (c) [2022] [Peter Batchelor]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def model_directory():
    return store.WORKSPACE / "vision-models" / REVISION


def install():
    directory = model_directory()
    directory.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for name, expected in FILES.items():
            target = directory / name
            if target.exists() and store.sha256(target) == expected:
                continue
            url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"
            partial = target.with_suffix(target.suffix + ".partial")
            digest, size = hashlib.sha256(), 0
            with client.stream("GET", url) as response, partial.open("wb") as output:
                response.raise_for_status()
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > 64 * 1024**2:
                        raise ValueError("Vision model exceeds expected size limit")
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Vision weight integrity mismatch: {name}")
            store.atomic_replace(partial, target)
            print(f"Verified {name}", flush=True)
    store.atomic_json(directory / "manifest.json", {
        "repository": REPOSITORY, "revision": REVISION, "files": FILES,
        "license": "MIT", "license_text": LICENSE, "installed_at": store.utc(),
        "unit_training": "upstream synthetic game frames; not locally certified",
        "provenance": f"https://huggingface.co/{REPOSITORY}/tree/{REVISION}",
        "unit_order": UNITS, "real_battle_validated": False,
    })
    return directory


def ctc_read(probabilities, alphabet, minimum=.8):
    p = np.asarray(probabilities)
    if (p.ndim != 2 or p.shape[1] != len(alphabet) + 1
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        return None
    ids = p.argmax(-1)
    text, scores, previous = [], [], 0
    for row, index in zip(p, ids):
        if index and index != previous:
            text.append(alphabet[index - 1])
            scores.append(float(row[index]))
        elif index and index == previous:
            scores[-1] = max(scores[-1], float(row[index]))
        previous = index
    if not text or min(scores) < minimum:
        return None
    return {"text": "".join(text), "score": min(scores)}


def decode_units(probabilities, offsets, profile, threshold=.5):
    p, o = np.asarray(probabilities), np.asarray(offsets)
    if (p.shape != (len(UNITS) * 2, 64, 36) or o.shape != (2, 64, 36)
            or not np.isfinite(p).all() or not np.isfinite(o).all()):
        raise ValueError("Unexpected tile-detector outputs")
    channels, rows, cols = np.nonzero(p >= threshold)
    scores = p[channels, rows, cols]
    kept, result = [], []
    for i in np.argsort(-scores):
        channel, row, col = int(channels[i]), int(rows[i]), int(cols[i])
        unit, team = UNITS[channel // 2], "enemy" if channel % 2 else "own"
        y, x = (np.array([row, col]) + o[:, row, col]) / 2 - .5
        if not -.5 <= x < 17.5 or not -.5 <= y < 31.5:
            continue
        group = (team, unit in FLYING)
        if any(g == group and np.hypot(x - px, y - py) < .6 for g, px, py in kept):
            continue
        # Towers are not troop observations. Ground troops cannot occupy their bases.
        if unit not in FLYING and unit not in ("bomb", "phoenix-egg"):
            bases = [(2, 5, 4, 7), (13, 5, 15, 7), (7, 1, 10, 4),
                     (2, 24, 4, 26), (13, 24, 15, 26), (7, 27, 10, 30)]
            if any(x0 - .5 <= x <= x1 + .5 and y0 - .5 <= y <= y1 + .5
                   for x0, y0, x1, y1 in bases):
                continue
        kept.append((group, x, y))
        px, py = profile.target(float(x), float(y))
        scale = profile.width / 900
        result.append({
            "card": UNIT_CARDS.get(unit, unit), "unit": unit, "team": team,
            "tile": [float(x), float(y)], "confidence": float(scores[i]),
            "bbox": [px - 18 * scale, py - 48 * scale, 36 * scale, 48 * scale],
            "bbox_semantics": "display marker, not predicted extent",
            "health_fraction": None, "position_reference": "learned_foot",
            "position_uncertainty_tiles": .6, "source": "pinned_tile_detector",
        })
        if len(result) >= 32:
            break
    return result


class LearnedVision:
    def __init__(self, directory=None, *, reference_catalog=True):
        self.directory = Path(directory or model_directory())
        self.sessions = {}
        for name, expected in FILES.items():
            path = self.directory / name
            if not path.exists() or store.sha256(path) != expected:
                raise ValueError("Install verified vision models: python -m royale.learned_vision install")
            if name.endswith(".onnx"):
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                # Six independent model pools must not spin while capture/UI work.
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                self.sessions[name[:-5]] = ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"])
        with np.load(self.directory / "card_embeddings.npz", allow_pickle=False) as data:
            self.names = [canonical_card(n) for n in data["names"]]
            vectors = data["vectors"].astype(np.float32)
        self.vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
        if reference_catalog:
            from royale.card_art import load
            load(self)

    def add_prototypes(self, directory, deck):
        manifest = store.read_json(directory / "card-prototypes.json", {})
        if manifest.get("label_kind") != "visually_reviewed_calibration":
            raise ValueError("Local card prototypes require reviewed calibration labels")
        images, names = [], []
        for entry in manifest.get("samples", []):
            card = canonical_card(entry["card"])
            if base_card(card) not in {base_card(n) for n in self.names} or not entry.get("source_sha256"):
                raise ValueError("Invalid local card prototype identity or provenance")
            path = store.contained(directory, entry["image"])
            if store.sha256(path) != entry["sha256"]:
                raise ValueError("Local card prototype integrity mismatch")
            image = cv2.imread(str(path))
            if image is None or not 16 <= min(image.shape[:2]) <= max(image.shape[:2]) <= 2048:
                raise ValueError("Invalid local card prototype image")
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            names.append(card)
        if images:
            vectors = self.run("card_embedder", images)[0]
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
            self.vectors = np.concatenate([self.vectors, vectors])
            self.names.extend(names)

    def run(self, name, crops):
        session = self.sessions[name]
        _, height, width, _ = session.get_inputs()[0].shape
        batch = np.stack([cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
                          for im in crops]).astype(np.uint8)
        return session.run(None, {session.get_inputs()[0].name: batch})

    def hand(self, frame, profile):
        regions = profile.card_regions or profile.slots
        return self._cards(frame, regions, profile.deck)

    def next_card(self, frame, profile):
        if not profile.next_card_region:
            return None
        return self._cards(frame, [profile.next_card_region], profile.deck)[1][0]

    def _cards(self, frame, regions, deck):
        vectors = self.run("card_embedder", [cv2.cvtColor(crop(frame, r), cv2.COLOR_BGR2RGB)
                                             for r in regions])[0]
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
        scores = vectors @ self.vectors.T
        # Base and evolved art are the same deck slot. Group before measuring the
        # runner-up margin so two appearances of one card do not reject each other.
        families = [base_card(n) for n in self.names]
        identities = sorted(set(families))
        grouped = np.stack([scores[:, [i for i, n in enumerate(families) if n == name]].max(1)
                            for name in identities], axis=1)
        hand, evidence = [], []
        for slot, row in enumerate(grouped):
            top = np.argsort(-row)[:2]
            card, score, margin = identities[top[0]], float(row[top[0]]), float(row[top[0]] - row[top[1]])
            identity = deck_identity(card, deck)
            recognized = score >= .65 and margin >= .10
            accepted = identity is not None and recognized
            hand.append(identity if accepted else None)
            evidence.append({"card": card, "observed_art": self.names[int(scores[slot].argmax())],
                             "deck_card": identity, "similarity": score, "margin": margin,
                             "recognized": recognized, "accepted": accepted})
        return hand, evidence

    def number(self, frame, region, kind):
        if not region:
            return None
        rgb = cv2.cvtColor(crop(frame, region), cv2.COLOR_BGR2RGB)
        alphabet = "0123456789:+" if kind == "timer" else "0123456789"
        reading = ctc_read(self.run(kind + "_digits", [rgb])[0][0], alphabet)
        if reading is None:
            return None
        text = reading["text"]
        if kind == "timer":
            import re
            match = re.fullmatch(r"(\+)?(\d{1,2}):([0-5]\d)", text)
            if not match:
                return None
            reading.update(value=int(match[2]) * 60 + int(match[3]),
                           phase="overtime" if match[1] else "regulation")
        elif text.isdigit():
            reading["value"] = int(text)
        else:
            return None
        return reading

    def units(self, frame, profile, bars):
        rgb = cv2.cvtColor(cv2.resize(frame, (368, 652)), cv2.COLOR_BGR2RGB)
        session = self.sessions["units_tiles"]
        _, height, width, _ = session.get_inputs()[0].shape
        if (height, width) != (480, 352):
            raise ValueError("Pinned detector input geometry changed")
        view = np.ascontiguousarray(rgb[33:513, 8:360][None])
        p, o = session.run(["tile_probs", "foot_offsets"], {"images": view})
        entities = decode_units(p[0], o[0], profile)
        used_bars = set()
        for entity in entities:
            px, py = profile.target(*entity["tile"])
            candidates = [(np.hypot(px - b["bbox"][0] - b["bbox"][2] / 2,
                                    py - b["bbox"][1]), i, b)
                          for i, b in enumerate(bars) if i not in used_bars
                          and b["team"] == entity["team"]
                          and abs(px - b["bbox"][0] - b["bbox"][2] / 2) < 60 * profile.width / 900
                          and 0 < py - b["bbox"][1] < 160 * profile.width / 900]
            if candidates:
                _, index, bar = min(candidates, key=lambda item: item[0])
                used_bars.add(index)
                entity["health_fraction"] = bar["health_fraction"]
        return entities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["install"])
    parser.add_argument("--all-cards", action="store_true",
                        help="Add missing public card-art references, including heroes and evolutions")
    args = parser.parse_args()
    directory = install()
    print(directory)
    if args.all_cards:
        from royale.card_art import install as install_card_art
        print(install_card_art(LearnedVision(directory, reference_catalog=False)))


if __name__ == "__main__":
    main()
